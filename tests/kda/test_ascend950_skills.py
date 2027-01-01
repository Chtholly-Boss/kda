# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Ascend 950 multi-SKU hardware & profiling skills and CPU-only tools."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SKILLS_ROOT = REPO_ROOT / "skills"


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


asc950_audit = _load_module(
    "asc950_audit", SKILLS_ROOT / "ascend950-hardware" / "tools" / "asc950_audit.py"
)
sasscmp_ascend = _load_module(
    "sasscmp_ascend", SKILLS_ROOT / "ascend950-hardware" / "tools" / "sasscmp_ascend.py"
)
query_capi = _load_module(
    "query_capi", SKILLS_ROOT / "ascend950-hardware" / "tools" / "query_capi.py"
)
analyze_msprof = _load_module(
    "analyze_msprof", SKILLS_ROOT / "ascend-kernel-profiling" / "scripts" / "analyze_msprof.py"
)


class TestAsc950SourceAudit:
    def test_flags_critical_traps(self):
        src = """
        // Comment mentioning asc_copy_ub2gm( should be ignored
        __global__ __mix__(1, 2) void bad_kernel() {
            constexpr int GRID_SHAPE = 32;
            asc_copy_ub2gm(dst, src, len);
            asc_copy_l0c2ub(ub, l0c, 1, 1, 1, 1, true);
            while (ReadGmByPassDCache(flag) == 0) {}
            FixpipeParamsArch3510 fp{};
            REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm);
            CrossCoreSetFlag<4, PIPE_MTE3>(15);
            asc_copy_l0c2ub(ub, l0c, DUAL_DST_DISABLE);
            asc_copy_gm2l1(l1, gm, 1);
            asc_copy_gm2ub(ub, gm, 1);
            MultiCopyConfig cfg{};
            asc_get_system_clock();
            dim3(1056);
            __simt_vf__ void vf(__ubuf__ float* ptr) {}
        }
        """
        sa = asc950_audit.audit_source_text("bad.asc", src)
        flag_prefixes = {f.split(":")[0] for f in sa.flags}
        assert "LEGACY_UB2GM_ZERO_BYTE_TRAP" in flag_prefixes
        assert "FIXPIPE_NZ2ND_WITHOUT_ND_PARA" in flag_prefixes
        assert "READ_GM_BYPASS_DCACHE_LOCKUP" in flag_prefixes
        assert "HARDCODED_32_CORES" in flag_prefixes
        assert "KFC_FLAG_COLLISION" in flag_prefixes
        assert "FIXPIPE_UNINIT_DEQSCALAR" in flag_prefixes
        assert "NDDMA_MISSING_DCI" in flag_prefixes
        assert "FIXPIPE_SINGLE_DST_HALVED_BW" in flag_prefixes
        assert "BIU_1C2V_READ_CONTENTION_RISK" in flag_prefixes
        assert "SIMT_WAVE_QUANTIZATION_CLIFF" in flag_prefixes
        assert "SIMT_RAW_UBUF_PARAM" in flag_prefixes
        assert "EXPENSIVE_SYS_CLOCK" in flag_prefixes
        assert "NO_L2_CACHE_HINT" in flag_prefixes
        # Comments must be stripped so legacy count is 1, not 2
        assert sa.legacy_ub2gm_calls == 1

    def test_clean_multi_sku_source_passes_strict(self, tmp_path: pathlib.Path):
        src = """
        // asc_copy_ub2gm( in comment only
        /* ReadGmByPassDCache in block comment */
        __global__ __mix__(1, 2) void good_kernel(int cube_core_num) {
            constexpr int GRID_SHAPE = 32; // ignored because cube_core_num queried
            asc_set_nd_para(1, 1, 1);
            asc_copy_l0c2ub(ub, l0c, DUAL_DST_SPLIT_N, true);
            asc_copy_ub2gm_align(gm, ub, 1, 64, 0, 0, asc_store_l2_cache_mode::NORMAL);
            asc_copy_gm2ub(ub, gm, NOTALLOC_KEEP);
            uint64_t t0 = asc_get_system_cycle();
            dim3(1024);
        }
        """
        p = tmp_path / "good.asc"
        p.write_text(src, encoding="utf-8")
        rc = asc950_audit.main(["--strict", str(p)])
        assert rc == 0

    def test_strict_returns_nonzero_on_legacy_ub2gm(self, tmp_path: pathlib.Path):
        p = tmp_path / "bad.asc"
        p.write_text("void f() { asc_copy_ub2gm(a, b, 64); }\n", encoding="utf-8")
        assert asc950_audit.main(["--strict", str(p)]) == 1

    def test_cann93_nz_para_and_broken_intrinsics(self):
        clean_src = """
        __global__ __mix__(1, 2) void ok(int cube_core_num) {
            asc_set_l0c_copy_nz_para(1u, 0u, 0u);
            asc_copy_l0c2ub(ub, l0c, 64, 32, 64, 32, 0, DUAL_DST_SPLIT_M,
                DISABLE, QuantMode_t::NoQuant, NONE, false, true, false, false);
        }
        """
        sa_ok = asc950_audit.audit_source_text("ok.asc", clean_src)
        assert not any("FIXPIPE_NZ2ND_WITHOUT_ND_PARA" in f for f in sa_ok.flags)

        bad_src = """
        void bad() {
            asc_copy(dst, src, 1, 2, 3, 4);
            asc_deintlv_even(a, b, c);
        }
        """
        sa_bad = asc950_audit.audit_source_text("bad_intrin.asc", bad_src)
        assert sum(1 for f in sa_bad.flags if f.startswith("UNSUPPORTED_DAV3510_INTRINSIC")) == 2


class TestAsc950AsmAudit:
    def test_icache_overflow_and_verified_mechanisms(self):
        # Construct an AIV kernel > 16 KiB, a SIMD VF > 8 KiB, an AIC kernel with verified ops,
        # and a SIMT entry using R25 (26 regs -> <=1024 threads/block).
        asm = "\n".join(
            [
                "test.o: file format elf64-hiipu",
                "0000000000000000 <kern_mix_aic>:",
                "   0: 00000001  MMAD_MX.FP4 L0C, L0A, L0B",
                "   4: 00000002  FIX_L0C_TO_UB UB, L0C",
                "   8: 00000003  MOV_UB_TO_L1 L1, UB",
                "   c: 00000004  SET_FLAG PIPE_M, PIPE_FIX, 0",
                "0000000000000100 <big_mix_aiv>:",
                "   100: 00000001  BAR.ALL",
                "   104: 00000002  BAR.ALL",
                "   108: 00000003  BAR.ALL",
                "   10c: 00000004  BAR.ALL",
                "   110: 00000005  DIV.s64 X0, X1, X2",
                "   114: 00000006  DIV.s64 X0, X1, X2",
                "  4300: 00000007  RET",
                "0000000000005000 <softmax_simd_vf>:",
                "  5000: 00000001  VADD V0, V1, V2",
                "  7200: 00000002  VRET",
                "0000000000008000 <kernel.vector_simt_entry>:",
                "  8000: 00000001  ADD R25, R1, R2",
                "  8004: 00000002  RET",
            ]
        )
        res = {r.name: r for r in asc950_audit.audit_asm_text(asm)}
        aic = res["kern_mix_aic"]
        assert aic.role == "AIC"
        assert aic.mmad_mx == 1 and aic.fix_l0c2ub == 1 and aic.mov_ub2l1 == 1
        assert len(aic.verified_mechanisms) == 3
        assert not aic.flags

        aiv = res["big_mix_aiv"]
        assert aiv.role == "AIV"
        assert any("ICACHE_OVERFLOW(AIV)" in f for f in aiv.flags)
        assert any("COARSE_BAR_ALL" in f for f in aiv.flags)
        assert any("SCALAR_DIV_OPS" in f for f in aiv.flags)

        vf = res["softmax_simd_vf"]
        assert vf.role == "SIMD_VF"
        assert vf.icache_limit == 8 * 1024
        assert any("ICACHE_OVERFLOW(SIMD_VF)" in f for f in vf.flags)

        simt = res["kernel.vector_simt_entry"]
        assert simt.role == "SIMT"
        assert simt.simt_max_reg == 25
        assert simt.simt_max_threads == 1024
        assert any("SIMT_RF_TIER_LIMIT" in f for f in simt.flags)

    def test_detects_implicit_vf_fusion_notice(self):
        asm = "\n".join(
            [
                "0000000000000000 <vf_step1._vf_step2.vector.thread>:",
                "   0: 00000001  VADD V0, V1, V2",
                "   4: 00000002  VRET",
            ]
        )
        res = asc950_audit.audit_asm_text(asm)
        assert len(res) == 1
        assert any(f.startswith("VF_FUSION_NOTICE:") for f in res[0].flags)


class TestSassCmpAscend:
    def test_classifications(self):
        base = [("MOV", "X0, X1"), ("ADD", "X2, X0, 4")]
        assert sasscmp_ascend.classify_change(base, list(base))[0] == "IDENTICAL"
        assert (
            sasscmp_ascend.classify_change(base, [("MOV", "X3, X4"), ("ADD", "X5, X3, 4")])[0]
            == "RENAME"
        )
        assert (
            sasscmp_ascend.classify_change(base, [("MOV", "X0, X1"), ("ADD", "X2, X0, 8")])[0]
            == "OPSEQ"
        )
        assert (
            sasscmp_ascend.classify_change(base, [("ADD", "X2, X0, 4"), ("MOV", "X0, X1")])[0]
            == "OPMULTI"
        )
        kind, detail = sasscmp_ascend.classify_change(
            base, [("MOV", "X0, X1"), ("MUL", "X2, X0, 4")]
        )
        assert kind == "OPS"
        assert "+MUL:1" in detail and "-ADD:1" in detail


class TestAnalyzeMsprof:
    def test_bound_classification_and_peak_tflops(self, tmp_path: pathlib.Path):
        csv_text = "\n".join(
            [
                "Name,Duration(us),aic_mac_ratio,aic_mte2_ratio,aic_fixpipe_ratio,aiv_vec_ratio,aiv_mte2_ratio,aiv_scalar_ratio,aiv_scalar_ldst_ratio",
                "dsa_cube_hot,100.0,0.92,0.40,0.30,0.50,0.10,0.10,0.05",
                "dsa_mte2_hot,200.0,0.30,0.88,0.25,0.20,0.45,0.10,0.05",
                "dsa_scalar_ldst,50.0,0.05,0.10,0.00,0.15,0.10,0.85,0.96",
                "dsa_scalar_alu,50.0,0.05,0.10,0.00,0.15,0.10,0.85,0.12",
                "flashmla_cube_97pct,209.25,0.975,0.40,0.60,0.59,0.811,0.657,0.10",
            ]
        )
        p = tmp_path / "kernel_details.csv"
        p.write_text(csv_text, encoding="utf-8")
        # 32 AIC * 8192 * 1650 MHz = 432.5376 TFLOPS
        peak_tf = 32 * 8192 * (1650.0 * 1e6) / 1e12
        rows = {
            r["name"]: r
            for r in analyze_msprof.analyze_csv(p, flops=4.0e10, peak_tflops=peak_tf)
        }
        assert rows["dsa_cube_hot"]["bound"] == "CUBE_BOUND"
        assert rows["dsa_cube_hot"]["tflops"] == pytest.approx(400.0, rel=1e-2)
        assert rows["dsa_cube_hot"]["pct_peak"] == pytest.approx(92.5, abs=0.2)

        assert rows["dsa_mte2_hot"]["bound"] == "MTE2_BOUND"
        assert any("BIU read-port staggering" in n for n in rows["dsa_mte2_hot"]["notes"])
        assert any("L0C->GM->UB round-trip" in n for n in rows["dsa_mte2_hot"]["notes"])

        assert rows["dsa_scalar_ldst"]["bound"] == "SCALARLDST_BOUND"
        assert rows["dsa_scalar_alu"]["bound"] == "SCALAR_ALU_BOUND"

        assert rows["flashmla_cube_97pct"]["bound"] == "CUBE_BOUND"
        assert not any("L0C->GM->UB round-trip" in n for n in rows["flashmla_cube_97pct"]["notes"])

    def test_missing_columns_skip_discipline(self, tmp_path: pathlib.Path):
        # Missing scalar_ldst column must NOT misclassify as SCALAR_ALU_BOUND
        p1 = tmp_path / "no_ldst.csv"
        p1.write_text(
            "Name,Duration(us),aiv_scalar_ratio\nscalar_only,40.0,0.88\n",
            encoding="utf-8",
        )
        r1 = analyze_msprof.analyze_csv(p1)[0]
        assert r1["bound"] == "SCALAR_BOUND"
        assert any("SCALARLDST column absent" in n for n in r1["notes"])

        # Missing all pipe columns reports NO_PIPE_METRICS
        p2 = tmp_path / "no_pipes.csv"
        p2.write_text("Name,Duration(us)\nbare_op,12.5\n", encoding="utf-8")
        r2 = analyze_msprof.analyze_csv(p2)[0]
        assert r2["bound"] == "NO_PIPE_METRICS"


class TestQueryCapi:
    def test_parses_multiline_filters_type_and_skips_deprecated(self, tmp_path: pathlib.Path):
        hdr = tmp_path / "cube_datamove.h"
        hdr.write_text(
            """
            ASC_DEPRECATED(9.2.0, "2027/09/07", new_api)
            __aicore__ inline void asc_copy_l0c2ub(
                __ubuf__ bfloat16_t* dst, __cc__ float* src, uint16_t n);

            __aicore__ inline void asc_copy_l0c2ub(
                __ubuf__ bfloat16_t* dst, __cc__ float* src, uint16_t n_size, uint16_t m_size);

            __aicore__ inline void asc_copy_l0c2ub(
                __ubuf__ float* dst, __cc__ float* src, uint16_t n_size, uint16_t m_size);
            """,
            encoding="utf-8",
        )
        hits = query_capi.query_headers(
            tmp_path, ["asc_copy_l0c2ub"], type_filter="bfloat16_t", exact=True
        )
        assert len(hits) == 1
        assert "uint16_t m_size" in str(hits[0]["declaration"])
        assert hits[0]["deprecated"] is False

        all_hits = query_capi.query_headers(
            tmp_path, ["asc_copy_l0c2ub"], type_filter="bfloat16_t", include_deprecated=True
        )
        assert len(all_hits) == 2
        assert query_capi.main(["--inc-dir", str(tmp_path), "asc_copy_l0c2ub", "--type", "float"]) == 0


class TestAscend950SkillLayout:
    def test_required_skill_files_exist(self):
        hw = SKILLS_ROOT / "ascend950-hardware"
        prof = SKILLS_ROOT / "ascend-kernel-profiling"
        for rel in (
            hw / "SKILL.md",
            hw / "cases.md",
            hw / "reference" / "intrinsics.md",
            hw / "reference" / "measured.md",
            hw / "reference" / "microarch-model.md",
            hw / "scripts" / "device_probe.py",
            hw / "tools" / "asc950_audit.py",
            hw / "tools" / "query_capi.py",
            hw / "tools" / "sasscmp_ascend.py",
            hw / "tools" / "README.md",
            prof / "SKILL.md",
            prof / "cases.md",
            prof / "reference" / "msprof.md",
            prof / "scripts" / "analyze_msprof.py",
        ):
            assert rel.is_file(), f"missing expected skill file: {rel}"

        skill_md = (hw / "SKILL.md").read_text(encoding="utf-8")
        # Multi-SKU & architectural invariant coverage check
        for token in ("28", "32", "36", "96 GiB", "144 GiB", "dav-3510", "SoC_version", "3 KiB", "query_capi.py"):
            assert token in skill_md, f"architectural token {token!r} missing from SKILL.md"

        intrinsics_md = (hw / "reference" / "intrinsics.md").read_text(encoding="utf-8")
        for token in ("-xnone", "DUAL_DST_SPLIT_M", "__no_simd_vf_fusion__", "QuantMode_t::NoQuant", "asc_storealign"):
            assert token in intrinsics_md, f"CANN 9.3 v3 token {token!r} missing from intrinsics.md"

    def test_example_ascend_sparse_mla_task_loads(self):
        from kda.tasks import load_task_toml

        task_dir = REPO_ROOT / "examples" / "ascend_sparse_mla_prefill"
        spec = load_task_toml(task_dir)
        assert spec.name == "ascend_sparse_mla_prefill"
        assert "ascendc" in spec.languages
        assert "triton_ascend" in spec.languages
        assert "tilelang_ascend" in spec.languages
        assert spec.eval.runner == "script"
        assert spec.eval.entry == "eval.py"

    def test_example_holdout_verifier_compat(self, monkeypatch: pytest.MonkeyPatch):
        import torch
        from kda.harness import bench_common as common
        from kda.harness.verify import allclose

        holdout = _load_module(
            "ascend_sparse_mla_holdout",
            REPO_ROOT / "examples" / "ascend_sparse_mla_prefill" / "holdout.py",
        )
        monkeypatch.setattr(common, "_BENCH_INPUT_SECRET", "unit-test-secret")
        # Both raw AllCloseCheck and PerOutputVerifier must work cleanly on CPU
        def _zero_fn(q, kv, indices, topk_length, attn_sink, sm_scale):
            return torch.zeros_like(q)

        res = holdout.verify_holdout(
            _zero_fn,
            _zero_fn,
            allclose(atol=0.006, rtol=0.016, scale_atol_by_rms=False, comparison="additive"),
            ("Q", "KV", "indices", "topk_length", "attn_sink", "sm_scale"),
            torch.device("cpu"),
        )
        assert res is not None and res["passed"] is True

    def test_recorded_device_probe_json_schema(self):
        rec = (
            SKILLS_ROOT
            / "ascend950-hardware"
            / "scripts"
            / "recorded"
            / "device_probe_950dt_9582.json"
        )
        assert rec.is_file()
        data = json.loads(rec.read_text(encoding="utf-8"))
        assert data["soc_name"] == "Ascend950DT_9582"
        assert data["cube_core_num"] == 32
        assert data["vector_core_num"] == 64
        assert data["l2_cache_mib"] == 128.0
        assert data["l2_flusher"] == "_AclHardwareL2Flusher"
        assert data["mspti_version"] != "missing"
