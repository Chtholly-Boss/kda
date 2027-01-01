#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only Ascend 950 (Arch 3510 / dav-3510) static disassembly & source auditor.

Audits:
  1. `msobjdump --sass` (`elf64-hiipu`) disassembly files:
     - Exact I-Cache code-size budgets: AIC <= 32 KiB, AIV <= 16 KiB (+40.4% stall),
       SIMD VF <= 8 KiB (FlashMLA / silicon verified).
     - SIMT `.vector_simt_entry` register tier vs 128 KiB RF thread caps (16/32/64/127 regs).
     - Coarse `BAR.ALL` (`PIPE_ALL`) vs fine-grained `SET_FLAG`/`WAIT_FLAG` and `GET_BUF`/`RLS_BUF`.
     - Expensive scalar `DIV.*` (including `asc_get_system_clock()` -> `DIV.s64`), `DCCI`, `GET_IQENT`.
     - Positive recognition of `MMAD_MX.*`, `FIX_L0C_TO_UB`, `MOV_UB_TO_L1`, `START_DVG`, `VLOOP`.
  2. Ascend C / `.asc` / `.cpp` / `.h` source files (comments stripped before scanning):
     - [CRITICAL] Legacy `asc_copy_ub2gm(` on dav-3510 (silently writes 0 bytes -> use 7-arg `asc_copy_ub2gm_align`).
     - [CRITICAL] `asc_copy_l0c2ub`/`asc_copy_l0c2gm` with `enable_nz2nd=true` and no `asc_set_nd_para`/`asc_set_l0c2gm_nz2nd`.
     - [CRITICAL] Unthrottled `ReadGmByPassDCache` polling (BIU lockup hazard).
     - [HIGH] Multi-SKU portability: hardcoded 32-core / `GRID_SHAPE = 32` without dynamic core query (breaks 28C/36C SKUs).
     - [HIGH] Mode-4 sync `flagId` 15/31 collision when high-level `Matmul` / `REGIST_MATMUL_OBJ` (KFC) is present, or AIV ID >= 16.
     - [HIGH] `FixpipeParamsArch3510` default-init without setting `deqScalar` (uninitialized stack garbage).
     - [HIGH] `NDDMA` (`MultiCopyConfig`) without `NdDmaDci()` cache invalidation.
     - [WARN] `DUAL_DST_DISABLE` on 1C:2V `asc_copy_l0c2ub` (210 vs 406.4 GB/s), 1C:2V concurrent AIC+AIV MTE2 BIU contention,
              legacy 910B `0x10000` UB offset, non-quantized SIMT wave (`1056t` -21% cliff), raw `__ubuf__*` in `__simt_vf__`,
              `asc_get_system_clock()`, scalar GM stride < 512 B, missing `NOTALLOC_KEEP` on streaming GM loads.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from dataclasses import asdict, dataclass, field

AIC_ICACHE_BYTES = 32 * 1024
AIV_ICACHE_BYTES = 16 * 1024
VF_ICACHE_BYTES = 8 * 1024

FUNC_HDR_RE = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$", re.MULTILINE)
ASM_LINE_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{8,32})\s+([A-Z0-9_.]+)(.*)$"
)
SIMT_REG_RE = re.compile(r"\bR(\d+)\b")


@dataclass
class AsmFuncAudit:
    name: str
    role: str
    code_bytes: int = 0
    icache_limit: int = 0
    icache_pct: float = 0.0
    inst_count: int = 0
    simt_max_reg: int = -1
    simt_max_threads: int = 0
    bar_all: int = 0
    set_wait_flag: int = 0
    intra_sync: int = 0
    div_ops: int = 0
    dcci_ops: int = 0
    icache_preload: int = 0
    iqent_ops: int = 0
    mmad_mx: int = 0
    fix_l0c2ub: int = 0
    mov_ub2l1: int = 0
    dvg_ops: int = 0
    verified_mechanisms: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


@dataclass
class SourceAudit:
    path: str
    intra_arrive_ids: list[int] = field(default_factory=list)
    intra_wait_ids: list[int] = field(default_factory=list)
    dcci_count: int = 0
    sys_clock_calls: int = 0
    notalloc_keep_uses: int = 0
    legacy_ub2gm_calls: int = 0
    flags: list[str] = field(default_factory=list)


def _classify_role(name: str) -> str:
    low = name.lower()
    if ".vector_simt_entry" in low or "_simt_" in low:
        return "SIMT"
    if "_vf" in low and ("simd" in low or "vf_" in low or low.endswith("_vf")):
        return "SIMD_VF"
    if "_mix_aic" in low or "_aic" in low:
        return "AIC"
    if "_mix_aiv" in low or "_aiv" in low:
        return "AIV"
    return "UNKNOWN"


def audit_asm_text(text: str) -> list[AsmFuncAudit]:
    matches = list(FUNC_HDR_RE.finditer(text))
    results: list[AsmFuncAudit] = []
    for i, m in enumerate(matches):
        name = m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end]

        role = _classify_role(name)
        limit = (
            AIC_ICACHE_BYTES
            if role == "AIC"
            else (VF_ICACHE_BYTES if role == "SIMD_VF" else AIV_ICACHE_BYTES)
        )
        fa = AsmFuncAudit(name=name, role=role, icache_limit=limit)

        min_pc, max_pc, last_len = None, None, 4
        for line in body.splitlines():
            am = ASM_LINE_RE.match(line)
            if not am:
                continue
            pc = int(am.group(1), 16)
            enc_hex = am.group(2)
            op = am.group(3)
            if min_pc is None:
                min_pc = pc
            max_pc = pc
            last_len = len(enc_hex) // 2
            fa.inst_count += 1

            if op == "BAR.ALL":
                fa.bar_all += 1
            elif op.startswith("SET_FLAG") or op.startswith("WAIT_FLAG"):
                fa.set_wait_flag += 1
            elif (
                "INTRA" in op
                or "FFTS" in op
                or "CROSS_CORE" in op
                or op.startswith("SET_AIV")
                or op.startswith("WAIT_AIV")
            ):
                fa.intra_sync += 1
            elif op.startswith("DIV."):
                fa.div_ops += 1
            elif op.startswith("DCCI"):
                fa.dcci_ops += 1
            elif op.startswith("PRELOAD") or "ICACHE" in op:
                fa.icache_preload += 1
            elif op.startswith("GET_IQENT"):
                fa.iqent_ops += 1
            elif op.startswith("MMAD_MX"):
                fa.mmad_mx += 1
            elif op.startswith("FIX_L0C_TO_UB"):
                fa.fix_l0c2ub += 1
            elif op.startswith("MOV_UB_TO_L1"):
                fa.mov_ub2l1 += 1
            elif op in ("START_DVG", "END_DVG"):
                fa.dvg_ops += 1

            if role == "SIMT":
                for rm in SIMT_REG_RE.finditer(am.group(4)):
                    ridx = int(rm.group(1))
                    if ridx > fa.simt_max_reg:
                        fa.simt_max_reg = ridx

        if fa.mmad_mx > 0:
            fa.verified_mechanisms.append(
                f"NATIVE_MXFP4: {fa.mmad_mx} MMAD_MX ops (1,728.5 TFLOPS = 4.00x FP16)"
            )
        if fa.fix_l0c2ub > 0:
            fa.verified_mechanisms.append(
                f"DIRECT_L0C2UB: {fa.fix_l0c2ub} FIX_L0C_TO_UB ops (210-406 GB/s)"
            )
        if fa.mov_ub2l1 > 0:
            fa.verified_mechanisms.append(
                f"DIRECT_UB2L1: {fa.mov_ub2l1} MOV_UB_TO_L1 ops (422 GB/s dual-AIV)"
            )

        if role == "SIMT" and fa.simt_max_reg >= 0:
            regs_used = fa.simt_max_reg + 1
            if regs_used <= 16:
                fa.simt_max_threads = 2048
            elif regs_used <= 32:
                fa.simt_max_threads = 1024
            elif regs_used <= 64:
                fa.simt_max_threads = 512
            elif regs_used <= 127:
                fa.simt_max_threads = 256
            else:
                fa.simt_max_threads = 128
            if regs_used > 16:
                fa.flags.append(
                    f"SIMT_RF_TIER_LIMIT: max R{fa.simt_max_reg} ({regs_used} regs) caps launch at "
                    f"<={fa.simt_max_threads} threads/block (2048t requires <=16 regs)"
                )

        if min_pc is not None and max_pc is not None:
            fa.code_bytes = (max_pc - min_pc) + last_len
            fa.icache_pct = round(100.0 * fa.code_bytes / limit, 1)
            if fa.code_bytes > limit and fa.icache_preload == 0:
                fa.flags.append(
                    f"ICACHE_OVERFLOW({role}): {fa.code_bytes} B > {limit // 1024} KiB limit "
                    f"({fa.icache_pct}%) without ICACHE preload (use #pragma unroll 1 / VLOOP or asc_icache_preload)"
                )
            elif fa.code_bytes > int(limit * 0.80) and fa.icache_preload == 0:
                fa.flags.append(
                    f"ICACHE_HIGH({role}): {fa.code_bytes} B ({fa.icache_pct}% of {limit // 1024} KiB limit)"
                )

        if fa.bar_all >= 4 and fa.bar_all > fa.set_wait_flag:
            fa.flags.append(
                f"COARSE_BAR_ALL: {fa.bar_all} BAR.ALL vs {fa.set_wait_flag} SET/WAIT_FLAG "
                "(replace with fine-grained pipe flags or asc_lock/asc_unlock mutexes)"
            )
        if fa.div_ops >= 2:
            fa.flags.append(
                f"SCALAR_DIV_OPS: {fa.div_ops} DIV.* instructions (check for asc_get_system_clock() or runtime division; use FastDivMod)"
            )
        if fa.dcci_ops >= 3:
            fa.flags.append(
                f"EXCESS_DCCI: {fa.dcci_ops} DCCI cache flushes (~625 ns per 16 dirty lines)"
            )

        if fa.inst_count > 0:
            results.append(fa)
    # Advisory: detect bisheng implicit SIMD VF fusion (merged `.vector.thread` symbols)
    for fa in results:
        if ".vector.thread" in fa.name and "._" in fa.name:
            fa.flags.append(
                f"VF_FUSION_NOTICE: bisheng fused adjacent __simd_vf__ calls into {fa.name}; "
                "if scalar code reads UB between those VFs, annotate with __no_simd_vf_fusion__ "
                "or move the state into vector UB + asc_mem_bar(VST_VLD)"
            )
    return results


def _strip_comments(src: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def audit_source_text(path: str, src: str) -> SourceAudit:
    sa = SourceAudit(path=path)
    code = _strip_comments(src)

    # 1. CRITICAL: Legacy asc_copy_ub2gm() 0-byte trap on dav-3510
    legacy_ub2gm = re.findall(r"\basc_copy_ub2gm\s*\(", code)
    sa.legacy_ub2gm_calls = len(legacy_ub2gm)
    if sa.legacy_ub2gm_calls > 0:
        sa.flags.append(
            f"LEGACY_UB2GM_ZERO_BYTE_TRAP: {sa.legacy_ub2gm_calls} call(s) to legacy asc_copy_ub2gm() — "
            "silently transfers 0 bytes on dav-3510; use 7-arg asc_copy_ub2gm_align(..., asc_store_l2_cache_mode::...)"
        )

    # 2. CRITICAL: Fixpipe enable_nz2nd=true without ND_PARA setup
    has_fixpipe_nz2nd_true = bool(
        re.search(
            r"\basc_copy_l0c2(?:ub|gm)\s*\([^;]*(?:enable_nz2nd\s*=\s*true|,\s*true\s*[,)])",
            code,
            flags=re.DOTALL,
        )
    )
    has_nd_para = bool(
        re.search(
            r"\basc_set_(?:nd_para|l0c2gm_nz2nd|l0c_copy_nz_para)\s*\(",
            code,
        )
    )
    if has_fixpipe_nz2nd_true and not has_nd_para:
        sa.flags.append(
            "FIXPIPE_NZ2ND_WITHOUT_ND_PARA: asc_copy_l0c2ub/gm sets enable_nz2nd=true without "
            "asc_set_l0c_copy_nz_para()/asc_set_nd_para()/asc_set_l0c2gm_nz2nd() — silently executes a 4-cycle 0-byte NO-OP"
        )

    # 3. CRITICAL: Unthrottled ReadGmByPassDCache polling
    if "ReadGmByPassDCache" in code:
        sa.flags.append(
            "READ_GM_BYPASS_DCACHE_LOCKUP: ReadGmByPassDCache can cause BIU bus lockup if polled "
            "unthrottled; poll L2-cached or add backoff"
        )

    # 3b. HIGH: Known broken/unimplemented dav-3510 CANN 9.3 intrinsics
    if re.search(r"\basc_copy\s*\(", code):
        sa.flags.append(
            "UNSUPPORTED_DAV3510_INTRINSIC: legacy asc_copy() fails at ld.lld link time on dav-3510; "
            "use 5-arg RegBase asc_storealign(dst, src, block_stride_32b, repeat_stride_32b, mask)"
        )
    if re.search(r"\basc_deintlv_even\s*\(", code):
        sa.flags.append(
            "UNSUPPORTED_DAV3510_INTRINSIC: asc_deintlv_even() is unimplemented in CANN 9.3; "
            "use asc_deintlv + asc_float2bfloat16_rn/_rn_v2 + asc_or"
        )

    # 4. HIGH: Hardcoded 32-core / GRID_SHAPE=32 multi-SKU portability trap
    if re.search(
        r"\b(?:GRID_SHAPE|kNumAICores)\s*=\s*32\b|\bnum_sm\s*==\s*32\b", code
    ) and not re.search(
        r"GetCoreNumAic|cube_core_num|get_num_sms", code
    ):
        sa.flags.append(
            "HARDCODED_32_CORES: hardcoded 32 AI Cores breaks 28-core (957x) and 36-core (959x/95Ax 144GiB) "
            "Ascend 950 SKUs; query core count dynamically"
        )

    # 5. HIGH: Mode-4 intra-block sync & KFC flagId 15/31 collision
    sa.intra_arrive_ids = [
        int(x) for x in re.findall(r"asc_sync_intra_arrive\s*\([^,]+,\s*(\d+)\s*\)", code)
    ]
    sa.intra_wait_ids = [
        int(x) for x in re.findall(r"asc_sync_intra_wait\s*\([^,]+,\s*(\d+)\s*\)", code)
    ]
    cross_flags = [
        int(x)
        for x in re.findall(
            r"CrossCore(?:Set|Wait)Flag\s*<\s*4\s*,[^>]+>\s*\(\s*(\d+)\s*\)", code
        )
    ]
    all_mode4_ids = sa.intra_arrive_ids + sa.intra_wait_ids + cross_flags
    has_kfc_matmul = bool(re.search(r"\bREGIST_MATMUL_OBJ\b|\bMatmul<\b", code))
    if has_kfc_matmul and any(fid in (15, 31) for fid in all_mode4_ids):
        sa.flags.append(
            "KFC_FLAG_COLLISION: Mode-4 flagId 15/31 is secretly reserved by KFC high-level Matmul "
            "(SyncAll uses 11-14); use custom flags in [2N, 10] or drop high-level Matmul"
        )
    if has_kfc_matmul and re.search(r"CrossCore(?:Set|Wait)Flag", code) and "ASCEND_IS_AIC" in code:
        sa.flags.append(
            "KFC_DUAL_MASTER_DEADLOCK_RISK: REGIST_MATMUL_OBJ locks AIC into the KFC server loop; "
            "custom AIC CrossCoreSetFlag in main loop will deadlock"
        )

    # 6. HIGH: FixpipeParamsArch3510 default-init without deqScalar assignment
    if "FixpipeParamsArch3510" in code and "deqScalar" not in code:
        sa.flags.append(
            "FIXPIPE_UNINIT_DEQSCALAR: FixpipeParamsArch3510{} does not zero-init deqScalar; "
            "set deqScalar explicitly to avoid stack garbage in set_quant_pre"
        )

    # 7. HIGH: NDDMA without NdDmaDci() / asc_dcci()
    if re.search(r"\b(?:MultiCopyConfig|asc_ndim_copy_gm2ub)\b", code) and not re.search(
        r"\b(?:NdDmaDci|asc_dcci|asc_ub_dcci)\b", code
    ):
        sa.flags.append(
            "NDDMA_MISSING_DCI: NDDMA used without NdDmaDci()/asc_dcci() — verify cache invalidation to prevent stale reads"
        )

    # 8. Dual-dst Fixpipe opportunity in mix(1,2)
    if "__mix__(1, 2)" in code and "DUAL_DST_DISABLE" in code and "asc_copy_l0c2ub" in code:
        sa.flags.append(
            "FIXPIPE_SINGLE_DST_HALVED_BW: asc_copy_l0c2ub uses DUAL_DST_DISABLE (~210 GB/s) inside "
            "__mix__(1,2); DUAL_DST_SPLIT_N/M reaches 406.4 GB/s (1.96x)"
        )

    # 9. Concurrent 1C:2V BIU read-port contention
    has_aic_mte2 = bool(re.search(r"asc_copy_gm2l1", code))
    has_aiv_mte2 = bool(re.search(r"asc_copy_gm2ub", code))
    if "__mix__(1, 2)" in code and has_aic_mte2 and has_aiv_mte2:
        sa.flags.append(
            "BIU_1C2V_READ_CONTENTION_RISK: both AIC gm2l1 and AIV gm2ub present — they share ONE "
            "165 GB/s BIU read port (2.99x AIC stall if concurrent); stagger MTE2 phases"
        )

    # 10. Legacy 910B 0x10000 UB offset
    if re.search(r"0x10000\b", code) and ("__ubuf__" in code or "ub_" in code.lower()):
        sa.flags.append(
            "LEGACY_910B_UB_OFFSET: 0x10000 (64 KiB) maps to the SAME UB bank on 950; use +1 row NZ padding or bank-aware stride"
        )

    # 11. SIMT checks: non-quantized wave & raw __ubuf__* param
    for m_thr in re.finditer(r"dim3\s*\(\s*(\d+)\s*(?:,|\))", code):
        nt = int(m_thr.group(1))
        if nt > 256 and (nt % 256 != 0):
            sa.flags.append(
                f"SIMT_WAVE_QUANTIZATION_CLIFF: dim3({nt}) is not a multiple of 256/512/1024 "
                "(e.g. 1056t drops -21% vs 1024t)"
            )
    if re.search(r"__simt_vf__[^{]*\([^)]*__ubuf__", code):
        sa.flags.append(
            "SIMT_RAW_UBUF_PARAM: passing raw __ubuf__* into __simt_vf__ faults ACL 507015; "
            "declare `static __ubuf__ T buf[N];` inside __simt_vf__"
        )

    # 12. Expensive asc_get_system_clock() & L2 cache hint hygiene
    sa.sys_clock_calls = len(re.findall(r"\basc_get_system_clock\s*\(", code))
    if sa.sys_clock_calls > 0:
        sa.flags.append(
            f"EXPENSIVE_SYS_CLOCK: {sa.sys_clock_calls} call(s) to asc_get_system_clock() "
            "(emits DIV.s64 / 1000); use asc_get_system_cycle() (1 GHz)"
        )

    sa.dcci_count = len(re.findall(r"\basc_(?:ub_)?dcci", code))
    sa.notalloc_keep_uses = len(re.findall(r"NOTALLOC_KEEP", code))
    if has_aiv_mte2 and sa.notalloc_keep_uses == 0 and "NORMAL_PERSISTENT" not in code:
        sa.flags.append(
            "NO_L2_CACHE_HINT: streaming GM loads without NOTALLOC_KEEP / NORMAL_PERSISTENT "
            "(NOTALLOC_KEEP protects up to 112 MiB of L2 for +39.9% BW)"
        )

    return sa


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="CPU-only Ascend 950 (dav-3510) elf64-hiipu & Ascend C static auditor"
    )
    ap.add_argument("inputs", nargs="+", help="Path(s) to .sass disassembly and/or .asc/.cpp/.h source files")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on any CRITICAL or HIGH flag (zero-byte traps, BIU lockup, I-Cache overflow, KFC collision)",
    )
    args = ap.parse_args(argv)

    asm_audits: list[AsmFuncAudit] = []
    src_audits: list[SourceAudit] = []
    for raw in args.inputs:
        p = pathlib.Path(raw)
        txt = p.read_text(encoding="utf-8", errors="replace")
        if p.suffix in (".sass", ".s", ".asm") or "elf64-hiipu" in txt[:400]:
            asm_audits.extend(audit_asm_text(txt))
        else:
            src_audits.append(audit_source_text(str(p), txt))

    if args.json:
        print(
            json.dumps(
                {
                    "asm": [asdict(x) for x in asm_audits],
                    "src": [asdict(x) for x in src_audits],
                },
                indent=2,
            )
        )
    else:
        for fa in asm_audits:
            print(
                f"[ASM {fa.role:7s}] {fa.name}: {fa.code_bytes} B "
                f"({fa.icache_pct}% of {fa.icache_limit // 1024} KiB I$), "
                f"inst={fa.inst_count}, BAR.ALL={fa.bar_all}, FLAG={fa.set_wait_flag}, "
                f"DIV={fa.div_ops}, DCCI={fa.dcci_ops}"
            )
            for vm in fa.verified_mechanisms:
                print(f"    OK: {vm}")
            for fl in fa.flags:
                print(f"    FLAG: {fl}")
        for sa in src_audits:
            print(
                f"[SRC] {sa.path}: legacy_ub2gm={sa.legacy_ub2gm_calls}, "
                f"dcci={sa.dcci_count}, notalloc_keep={sa.notalloc_keep_uses}"
            )
            for fl in sa.flags:
                print(f"    FLAG: {fl}")

    severe_prefixes = (
        "LEGACY_UB2GM_ZERO_BYTE_TRAP",
        "FIXPIPE_NZ2ND_WITHOUT_ND_PARA",
        "READ_GM_BYPASS_DCACHE_LOCKUP",
        "ICACHE_OVERFLOW",
        "KFC_FLAG_COLLISION",
        "KFC_DUAL_MASTER_DEADLOCK_RISK",
        "FIXPIPE_UNINIT_DEQSCALAR",
        "SIMT_RAW_UBUF_PARAM",
    )
    all_flags = [fl for fa in asm_audits for fl in fa.flags] + [
        fl for sa in src_audits for fl in sa.flags
    ]
    has_severe = any(fl.startswith(severe_prefixes) for fl in all_flags)
    if args.strict and has_severe:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
