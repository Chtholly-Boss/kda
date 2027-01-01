---
name: ascend-kernel-profiling
description: >-
  Designing, timing, profiling, and bounding Huawei Ascend NPU kernels (Ascend 950 /
  dav-3510 and general Ascend NPUs): 1C:2V pipeline and cycle-budget planning,
  authoritative MSPTI + hardware cold-L2 measurement, avoiding npu.Event dispatch
  inflation, msprof / torch_npu.profiler / ffts_profile pipe diagnosis, msobjdump
  disassembly, npu-check sanitizers, and SKU-normalized theoretical vs reachable
  ceilings. Use when designing, timing, profiling, debugging, or bounding an Ascend
  NPU kernel.
---

# Ascend kernel profiling: plan 1C:2V, measure with MSPTI, diagnose pipes, know when to stop

Hardware limits and contracts live in `ascend950-hardware/SKILL.md`. Measurement pitfalls are in `cases.md`; profiler/sanitizer mechanics in `reference/msprof.md`; offline report parser in `scripts/analyze_msprof.py`.

## Compute-bound 1C:2V kernels: design the pipeline first

Before writing kernel code:
1. **Query the exact SKU first** (`python3 ../ascend950-hardware/scripts/device_probe.py`): record `soc_name`, `cube_core_num`, `vector_core_num`, `L2_cache_size`, `total_memory`, `aicore_freq_mhz`, and `cann_version`. Never size grids or roofs from a different SKU's datasheet.
2. **Write the steady-state 1C:2V cycle budget** (`../ascend950-hardware/reference/microarch-model.md`):
   - `T_cube = 2·M·N·K / FLOP_per_cyc_AIC` (`8,192` BF16 / `16,384` FP8 / `32,768` MXFP4)
   - `T_mte1 = (L1→L0A + L1→L0B) / 256 B/c + (L1→L0_SF) / 32 B/c` (L0A & L0B serialize on one `PIPE_MTE1`)
   - `T_biu_read = (AIC GM→L1 + AIV0 GM→UB + AIV1 GM→UB) / BW_biu_read` (ONE shared `165 GB/s ≈ 100 B/c` port!)
   - `T_fixpipe = L0C→UB / (256 B/c DUAL_DST or 128 B/c SINGLE) + L0C→GM / 128 B/c`
   - `T_hbm_global ≈ (max(B_read, B_write) + 0.3 · min(B_read, B_write)) / (BW_hbm / N_aic)`
   - `T_ring_dep = longest loop-carried dependency chain / stages`
3. **Audit static SASS before spending NPU time** (`asc950_audit.py` + `sasscmp_ascend.py`), then measure with MSPTI + cold L2 and iterate against the dominant pipe.

## 1. Measure with MSPTI + hardware cold L2 (never trust bare `npu.Event`)

- **Why bare `npu.Event` misleads:** On Ascend 950DT (`CANN 9.3`), single-call `torch.npu.Event.elapsed_time()` measures **17×–30× higher** than actual NPU execution on sub-ms kernels (`0.765 ms` vs `0.0455 ms` on 2048³ BF16 MatMul; `29 µs` vs `1.20 µs` on a tiny vector op; case 1). Even 50× tight `NPUGraph.replay()` averaged via events carried `+47%` dispatch overhead.
- **Authoritative timing:** Use KDA's `TrustedNpuTimer` (`mspti.KernelMonitor`), which reads hardware device kernel `[min(start), max(end)]` timestamps directly from the NPU (spanning multi-kernel ops including inter-kernel gaps, matching CUPTI semantics).
- **Hardware cold L2 eviction:** Flush L2 between iterations with **`aclrtDeviceL2CacheFlush(NULL)`** (via `libascendcl.so`, zero dummy kernels in MSPTI, zero dirty lines). On older drivers without `aclrtDeviceL2CacheFlush`, fall back to a **clean read-only `float32` sum** over `max(2 · L2_cache_size, 64 MiB)` — **never `zero_()` write-flush**, which leaves dirty lines and penalizes HiZQ 2.0 R+W bandwidth by `-15.6%` (case 2).
- **Wake out of idle:** Run a `100 ms` duty-cycle warmup (`keep_npu_busy`: call + sync + equal idle) before timed iterations so the NPU leaves low-power idle without thermal throttling.
- **A/B discipline:** Compare variants on the same card under identical L2 state and launch mode (`npu_graph` vs `eager`); report median and spread (reject noisy runs with spread/median `> 10%`), and check worst-case single-shape ratio (`≥ 0.9×`) alongside geomean.

## 2. Diagnose bottlenecks with `msprof` / `ffts_profile`

- **Collection:**
  - For single-process Python / PyTorch kernels: `torch_npu.profiler.profile(activities=[NPU], experimental_config=_ExperimentalConfig(profiler_level=Level1, aic_metrics=PipeUtilization))` or `msprof --application="..." --aic-mode=task-based --aic-metrics=PipeUtilization`.
  - Run `python3 scripts/analyze_msprof.py <prof_dir_or_csv> --aic-cores <N> --freq-mhz <F>` offline (zero NPU needed) to rank kernels and classify bottlenecks.
- **Unified bound priority (check in order; skip any branch whose CSV column is absent — never substitute coarse metrics):**
  1. `MTE2 > 80%` (or highest across the 8 pipes & `> 70%`) → **GM/L2 read bound** (check BIU coalescing, `gather2`, batched metadata DataCache loads, `NOTALLOC_KEEP`, `PA[10]` 4K/1M stride collapse, 1C:2V AIC+AIV MTE2 collision).
  2. `CUBE / MAC > 80%` (or highest & `> 70%`) → **Cube compute bound** (near hardware limit; verify full `SoC_version` peak).
  3. `VEC (or VEC PUSHQ) > 80%` → **Vector compute bound** (check UB bouncing, `8 KiB` VF I-Cache / `VLOOP`, integer 2-cycle half-rate ops, 1-slot Reduce/Pack, `asc_exp_sub`, `asc_or`).
  4. `FIXP > 80%` → **Fixpipe bound** (enable `DUAL_DST_SPLIT_N/M` for `2×` BW, check 512 B row alignment, skip-scale via `3 KiB __ssbuf__`).
  5. `MTE3 > 80%` → **GM/L1 write bound** (check 32B/128B sector alignment, R+W turnaround separation).
  6. `SCALAR / SCALARLDST > 80%` → **Sub-classify before touching scalar code!**
     - `SCALAR ≥ 80%` & `SCALARLDST < SCALAR`: **Scalar ALU bound** → hoist loop invariants, use pow2 bit ops / `FastDivMod`, or move work into SIMD VF.
     - `SCALARLDST ≥ 95%` or `SCALARLDST > SCALAR`: **Scalar load/store bound** → remove lazy-init guards, capture `this->member` into local `const`s, enable `asc_set_ctrl(1ull << 49)`, and batch metadata reads. **Do NOT hoist precomputed fields into member structs** — that shifts ALU pressure onto saturated `SCALARLDST` and regresses cycles! (Case 4.)
  7. **No single pipe bound (all pipes low):** Inspect launch-header overhead (forward compact `CVSharedParams` from AIV to AIC via `3 KiB __ssbuf__` instead of copying full `TilingData` on AIC), inter-core sync stalls, I-Cache misses, or core under-subscription.
- **Hidden anti-patterns to check even when pipes look busy:**
  - **GM round-trip:** `AIC_FIXPIPE_L0C_TO_OUT` + `AIV_MTE2_OUT_TO_UB` moving matching bytes → replace with direct `L0C → UB` Fixpipe (`406 GB/s` dual-dst).
  - **Core / NUMA skew:** Query `--aic-mode=sample-based` (`aicore.db` `AICoreOriginalData.task_cyc`) and compare `max` vs `avg` and first-half vs second-half cores (~6%+ gap signals tail-wave or L2-slice imbalance → dynamic work claiming or `quad28` quadrant balancing).
  - **CANN 9.0 `msprof` silent empty CSV:** Exceeding ~540 relevant launches in one session exits `0` with an empty `op_summary.csv` (case 3). Keep profiling sessions `≤ 500` launches, and never use `msprof op` on `fork()` multi-rank ops.

## 3. Disassembly, sanitizers & fault decoding (`reference/msprof.md`)

- **SASS diff on every edit:** Run `msobjdump --sass` + `sasscmp_ascend.py` and `asc950_audit.py --strict` before re-timing. Verify I-Cache sizes (`AIC ≤ 32 KiB`, `AIV ≤ 16 KiB`, `SIMD VF ≤ 8 KiB`) and zero unintended `BAR.ALL` / `DIV.*` / `DCCI` insertions.
- **Sanitizers (`npu-check`):** Run `memcheck`, `synccheck`, `initcheck`, `racecheck` on standalone repros. Always call `aclrtSynchronizeStream` after launch (without sync, `npu-check` flushes zero records and silently reports clean!).
- **Crash triage (`msaicerr`):** On Ascend 950 ("David" error format), decimal bit IDs partition cleanly by unit (`CUBE 0+`, `MTE 64+`, `L1 128+`, `SC 192+`, `SU 256+`, `VEC 320+`).

## 4. Theoretical limit, reachable ladder & when to stop

- **Theoretical limit (SKU-normalized):** `max(compulsory_FLOP / peak_SKU_FLOPs, compulsory_bytes / measured_SKU_BW, irreducible_dep_latency)`. Always quote `soc_name` and `N_aic @ f_core` with every % of peak.
- **Reachable ladder:** Measure the gap step by step (pure Cube peak → `+ L1/L0 DMA` → `+ Fixpipe/UB epilogue` → `+ cold HBM gather/store`) so you separate unavoidable hardware costs (e.g. `165 GB/s` BIU read port, `α = 0.3` HBM R+W tax, `~1.1 µs` launch floor) from fixable pipeline bubbles.
- **When to stop:** At `≥ 0.95` of theoretical peak, or when every remaining cycle gap is attributed to an unavoidable hardware limit backed by an ablation/pipe measurement and at least two alternative schedules failed to reduce it.
