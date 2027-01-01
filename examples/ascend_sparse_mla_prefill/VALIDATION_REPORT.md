# Ascend 950DT End-to-End KDA Validation Report (`ascend_sparse_mla_prefill`)

This report records live-silicon verification of KDA's Ascend NPU runtime (`feat/ascend-runtime`), multi-SKU Ascend 950 skills (`ascend950-hardware`, `ascend-kernel-profiling`), CPU-only static auditors (`asc950_audit.py`, `sasscmp_ascend.py`, `analyze_msprof.py`), and end-to-end native Judge pipeline (`kda.judge --backend native` + `stage_task_workspace` + `snapshot_skills`) on `Ascend950DT_9582`.

## 1. Calibrated Silicon Environment (`device_probe.py`)

Recorded probe: [`skills/ascend950-hardware/scripts/recorded/device_probe_950dt_9582.json`](../../skills/ascend950-hardware/scripts/recorded/device_probe_950dt_9582.json).

| Property | Measured Value (`ascend-node-05-21`) |
|---|---|
| SoC / Architecture | `Ascend950DT_9582` (`dav-3510` / Arch `3510`, 8-card node) |
| Compute Topology | `32 AIC / 64 AIV` @ `1,650 MHz` (`432.54 TFLOPS` BF16/FP16 dense peak) |
| Cache & Memory | `128 MiB` L2, `96 GiB` HiZQ 2.0 (`98,304 MiB` total HBM) |
| Software Stack | CANN `9.3.0-beta.1`, Driver `25.1.rc3`, Python `3.12.16`, `torch 2.13.0`, `torch_npu 2.13.0` |
| Authoritative Timing | `MSPTI 26.3.0` (`TrustedNpuTimer` / `mspti.KernelMonitor`) + hardware `_AclHardwareL2Flusher` (`aclrtDeviceL2CacheFlush`) |

> **Multi-SKU note:** All KDA skills, `device_probe.py`, and `asc950_audit.py` target the full Ascend 950 family (`28 / 32 / 36 AIC`, `56 / 64 / 72 AIV`, `96 GiB` and `144 GiB` `950DT` tiers plus `950PR`), never hardcoding 32 cores or 96 GiB.

## 2. Authoritative Cold-L2 MSPTI Baseline (`DeepSeek FlashMLA`)

Compiled DeepSeek's `flash_mla.flash_mla_sparse_fwd` (`baseline.py`) on `Ascend950DT_9582` (`H=64, D=512`), verified **10/10 public+stress + 3/3 secret holdout PASS** (`large` self-check geomean `1.0003x`):

| Workload (`M, TopK`) | FLOPs | Baseline Cold-L2 MSPTI (`ms`) | Effective TFLOPS | % of 432.54 TFLOPS Peak | Unfused PyTorch Ref (`ms`, `chunk=16`) |
|---|---:|---:|---:|---:|---:|
| `m64-k128` | `1.07 G` | `0.00955` | `112.4` | `26.0%` | `0.528` (`0.018x`) |
| `m512-k640` | `42.95 G` | `0.10861` | `395.5` | `91.4%` | `2.927` (`0.037x`) |
| `m1024-k640` | `85.90 G` | `0.21171` | `405.7` | `93.8%` | `4.372` (`0.048x`) |
| `m2048-k640` | `171.80 G` | `0.41496` | `414.0` | `95.7%` | `11.020` (`0.038x`) |
| `m1024-k2048` | `274.88 G` | `0.64892` | **`423.6`** | **`97.9%`** | `11.011` (`0.059x`) |

**`msprof PipeUtilization` on `FlashMLA` (`m1024-k640`, `209.25 µs` = `410.5 TFLOPS` = `94.9%` peak):**
- `aic_mac = 97.5%`, `aic_mte1 = 96.9%`, `aiv_mte2 = 81.1%`, `aiv_scalar = 65.7%`, `aic_fixpipe = 60.0%`, `aiv_vec = 59.0%`, `aiv_mte3 = 48.5%`.
- `skills/ascend-kernel-profiling/scripts/analyze_msprof.py` classifies this kernel cleanly as **`CUBE_BOUND`** (prioritizing `cube >= 0.85 and cube >= mte2` over the `0.80` MTE2 threshold and suppressing spurious GM round-trip notices when Cube MAC saturation is `>= 80%`).

## 3. End-to-End Blind KDA Skill-Engineering Ablation (`v1 → v2 → v3`)

Each run used KDA's genuine isolated workflow:
- Fresh workspace staged by `stage_task_workspace()` with `snapshot_skills(("ascend950-hardware", "ascend-kernel-profiling"))` and `holdout.py` excluded from the agent repo.
- Resident `python -m kda.judge --backend native --gpu-indices 0` pinning `136,986+` runtime/task files by SHA-256.
- Brand-new zero-context blind KDA agent with a strict 30-minute active budget interacting solely via `bench_kernel.sh`, `commit_and_submit.sh --wait`, `msobjdump --sass`, `asc950_audit.py --strict`, and `device_probe.py`.

| Metric | Run #1 (`v1` Skill) | Run #2 (`v2` Skill) | Run #3 (`v3` Skill) |
|---|---:|---:|---:|
| Bootstrap & header recon | `16.8 min` | **`4.2 min`** (`4.0×` faster) | **`< 5.0 min`** |
| First full 1C:2V `.asc` compile + run | `30.6 min` (33.6 KB `.asc`) | **`21.8 min`** (`8.8 min` earlier) | **`~22 min`** (42.6 KB `.asc`, **0 errors / 0 warnings / 0 B VF spill on 1st build!**) |
| `asc950_audit.py --strict` hard contracts | `BAR.ALL=0`, `DIV=0`, `DIRECT_L0C2UB`, `DIRECT_UB2L1`; false positive on `asc_set_l0c_copy_nz_para` | **0 critical flags**; AIC `2.4%` I$, AIV `16.6%` I$, 7 VFs `0 B` spill | **0 critical flags**; `legacy_ub2gm=0`, `BAR.ALL=0`, `DIV=0`, `DIRECT_L0C2UB: 6`, `DIRECT_UB2L1: 4`, AIV `48.1%` I$, all VFs `<= 15%` VF I$, `0 B` spill |
| Native `.asc` milestone reached in 30 min | Compiled & ran without hang; hit implicit VF fusion race | Compiled & ran without hang; hit missing `-xnone`, `asc_copy` link error, raw `asc_copy_l0c2ub` offset mismatch | **3-stage KV L1 ring + `gather2` + `__ssbuf__` skip-scale**; rows `1..31` & `33..63` bit-exact `512.0` on `Q@K^T` (`Q=1, KV=1`); isolated `VCVTFF` half-lane dirty bits + row-0 anomaly |
| Authoritative Judge `ACCEPTED` `ledger.csv` | `0` (blocked by `bench_record.py` `nvidia-smi` crash) | `0` (stopped at 29.8m debugging accuracy) | **`1` (`0483402e4f554dea`, 11/11 PASS incl. 3/3 secret holdout, `ledger_row=1`)** |

### Real Harness, Task & CANN 9.3 Compiler Bugs Caught & Fixed by Blind Runs

1. **Runtime bug (`feat/ascend-runtime` commit `543cb80`, exposed by Run #1):** `src/kda/resources/agent_workspace/scripts/bench_record.py:gpu_name()` unconditionally invoked `nvidia-smi`, raising `FileNotFoundError` on Ascend NPUs and blocking `commit_and_submit.sh`. Fixed to query `kda.harness.accelerator.query_npu_smi_summary()` with safe fallback; live-verified as `Ascend950DT_9582 (driver 25.1.rc3)`.
2. **Task holdout bug (`examples/ascend_sparse_mla_prefill/{eval.py,holdout.py}`, exposed by Run #3):** `eval.py` passed raw `allclose(...)` (`AllCloseCheck`) to `load_holdout_fn`, causing `holdout.py` to throw `TypeError: AllCloseCheck.check() got an unexpected keyword argument 'inputs'` only under real Judge execution (where `_BENCH_INPUT_SECRET` is set). Fixed via `per_output(...)` + defensive `normalize_verifier(...)` and locked with unit test `test_example_holdout_verifier_compat`.
3. **Live-verified CANN 9.3 `dav-3510` compiler & ISA contracts folded into `skills/ascend950-hardware/reference/intrinsics.md`, `cases.md`, and `asc950_audit.py`:**
   - **Implicit SIMD VF fusion (`__no_simd_vf_fusion__`):** `bisheng` fuses consecutive `__simd_vf__` functions across `PIPE_V -> PIPE_S` barriers; `asc950_audit.py` now emits `VF_FUSION_NOTICE` on fused `.vector.thread` symbols.
   - **Verbatim CANN 9.3 `<c_api/asc_simd.h>` build & prototypes:** `-xnone` required after `-xasc kernel.asc`; 15-arg `asc_copy_l0c2ub` with `QuantMode_t::NoQuant`; 8-arg `asc_copy_gm2l1_nd2nz` (`src_d_bytes` in bytes vs `d_elems` in elements); `asc_mmad` with `asc_unit_flag_mode`; 5-arg RegBase `asc_storealign` replacing broken `asc_copy` (`ld.lld` link failure on `dav-3510`, now flagged by `asc950_audit.py`).
   - **Live-verified `DUAL_DST_SPLIT_M` UB offset (`ub_off_bytes = 0` and `16384`):** Raw C-API `asc_copy_l0c2ub(..., DUAL_DST_SPLIT_M, ...)` takes the **exact unhalved** local `dst_ub` offset (identical on AIV0 and AIV1); `>> 1` halving applies only to high-level `AscendC::Fixpipe`.
   - **Bidirectional UB D-Cache coherence:** Scalar writes to UB read by a SIMD VF require `asc_dcci_entire_ub()` + `PIPE_S -> PIPE_V` sync.
   - **`VCVTFF.f322bf16` dirty half-lanes under `-Ofast` (exposed by Run #3):** `asc_float2bfloat16_rn` / `_rn_v2` merge in-place and can leave untouched 16-bit half-lanes holding stale register bits before `asc_or`; mask explicitly with `0x0000FFFFu` / `0xFFFF0000u`.

## 4. Verbatim Authoritative Judge Record (`Run #3`, `sub_id = 0483402e4f554dea`)

Authoritative `ledger.csv` written by `kda.judge --backend native` on `Ascend950DT_9582`:

```csv
ts_utc,submission_id,cell,kernel,source,correctness_passed,all_geomean,large_geomean,small_geomean,gpu_model,cuda_version,scoring_mode,score,wall_time_s,timing_mode
2027-01-01T23:38:47Z,0483402e4f554dea,c950dtv301,ascend_sparse_mla_prefill,authoritative,True,0.003618783816820662,0.0037480616297118066,0.0031447512886819367,Ascend950DT_9582,CANN 9.3.0-beta.1,size_policy,0.0037480616297118066,248.88753151893616,eager
```

Authoritative `per_workload/0483402e4f554dea.csv` summary (11/11 PASS):
- **Timed official shapes (5/5 PASS):** `m64-k128` (`0.00955 ms` vs `3.038 ms`), `m512-k640` (`0.10861 ms` vs `32.889 ms`), `m1024-k640` (`0.21171 ms` vs `70.143 ms`), `m2048-k640` (`0.41496 ms` vs `196.215 ms`), `m1024-k2048` (`0.64892 ms` vs `69.312 ms`).
- **Stress probes (5/5 PASS):** `stress-partial-topk`, `stress-oob-indices`, `stress-empty-rows`, `stress-sink-extremes`, `stress-unaligned-m`.
- **Private secret-seeded holdout (3/3 probes PASS):** `holdout` (`passed=True`, `status=candidate_only`).

> Note: Run #3 submitted its clean low-memory PyTorch FP32 `v0` (`chunk=4`) to secure an authoritative `ACCEPTED` ledger row at the 30-minute boundary while retaining its audited 42.6 KB native 1C:2V `.asc` draft (one remaining row-0 KV anomaly away from full accuracy). Matching DeepSeek's `97.9%`-peak hand-tuned `FlashMLA` kernel on `Ascend950DT_9582` remains a genuine, well-calibrated multi-hour KDA benchmark frontier.
