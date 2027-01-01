---
name: ascend950-hardware
description: >-
  Multi-SKU orthogonal topology, measured limits, official hardware disambiguations,
  1C:2V bus arbitration, memory/buffer layouts, transferable cross-operator patterns,
  and CPU-only SASS/source/header tools for Huawei Ascend 950 NPUs (Arch 3510 / dav-3510:
  Ascend 950DT & 950PR across 28/32/36 AIC, 56/64/72 AIV, 56-144 GiB, CANN 9.2/9.3+).
  Use when writing, reviewing, tuning, or auditing Ascend C, SIMD/SIMT VF,
  TileLang-Ascend, Triton-Ascend, or PyPTO kernels on Ascend 950, or judging whether a
  kernel is at the hardware limit.
---

# Ascend 950 (`dav-3510` / Arch `3510`): multi-SKU architecture, invariants, layouts & idioms

Query the exact full `SoC_version` before writing or sizing any kernel (`python3 scripts/device_probe.py` or `torch.npu.get_device_properties(0)`): **core-count/clock and memory/L2/bandwidth are two independent orthogonal SKU axes (§0).**
Grounded in live `Ascend950DT_9582` silicon probes (`scripts/`), CANN `9.3` `platform_config/Ascend950*.ini`, `hardware_bundle` architectural specs, `msobjdump --sass` (`elf64-hiipu`), 109 Huawei/HiSilicon patents, DeepSeek `FlashMLA` & `DeepGEMM-Ascend`, and `cannbot-knowledge` / `cannbot-skills`.

| File | When to read |
|---|---|
| `tools/README.md` | **CPU-only tools:** local header lookup (`query_capi.py`), static SASS/source audit (`asc950_audit.py`), and `elf64-hiipu` diff (`sasscmp_ascend.py`) |
| `reference/intrinsics.md` | CANN 9.3 `.asc` build quickstart, parameter-unit traps, and minimal live-verified 1C:2V skeleton (query exact local overloads via `tools/query_capi.py`) |
| `cases.md` | Empirical incident proofs, version-specific compiler/header bugs, and ruled-out structures (dead ends) |
| `reference/measured.md` | Full Round 1 & Round 2 microbenchmark tables and SKU calibration data |
| `reference/microarch-model.md` | First-principles 1C:2V execution model, bus equations, and analytical cycle budget |
| `scripts/` | Reproducible device probe + silicon microbenchmarks (`scripts/recorded/` reference logs) |

## 0. Orthogonal multi-SKU matrix (NEVER infer core count from HBM size or throughput)

All Ascend 950 (`__NPU_ARCH__ == 3510`, `dav-3510` / `dav-c310`) SKUs share the **identical** 1C:2V microarchitecture, on-chip SRAM capacities, SIMD-RegBase + SIMT engines, and intrinsic ISA. What varies by SKU lives on **two independent orthogonal axes** (enumerated from CANN `platform_config/Ascend950*.ini`; full table in `cases.md` Case 1):

- **Axis 1 — Compute tier (Cube / Vector cores & core clock):**
  - **28 AIC / 56 AIV @ `1,650 MHz`** (`378.5 TFLOPS` BF16/FP16 dense peak): DT `9571..9578`, PR `9579/7b/7c/7d`.
  - **32 AIC / 64 AIV @ `1,650 MHz`** (`432.5 TFLOPS` peak; *calibrated on `9582`*): DT `9581..9588`, PR `9589/8b`.
  - **36 AIC / 72 AIV @ `1,800 MHz`** (`530.8 TFLOPS` peak): DT `9591/92/95/96`, `95A1/95A2`, PR `9599`.
- **Axis 2 — Memory capacity, L2 cache & HBM bandwidth tier (orthogonal to Axis 1!):**
  - **950DT (HiZQ 2.0, high BW, `ddr_rate` index `54–80`, up to ~`4.0 TB/s`):** `144 GiB` (`9571`, `9581`, `9591`, `95A1` — `128 MiB` L2, rate `80`), `96 GiB` (`9572/75`, `9582/85`, `9592/95`, `95A2` — `128 MiB` L2, rate `80` or `61`), `126 / 84 GiB` (`9573/74/77/78`, `9583/84/87/88` — `112 MiB` L2, rate `70` or `54`), `64 / 56 GiB` (`9576/78`, `9586/88`, `9596`).
  - **950PR (Prefill/Rec, ~`1.4–1.6 TB/s`, `ddr_rate` index `23–31`):** `128 / 112 / 96 / 84 GiB` across `28 / 32 / 36` core tiers (`9579/7b/7c/7d`, `9589/8b`, `9599`).

**SKU portability invariants:**
- **`144 GiB` and `96 GiB` appear in ALL THREE core tiers (`28 / 32 / 36` AIC).** Never infer core count from HBM capacity (`total_memory`) or from measured matmul throughput, and never hardcode `GRID_SHAPE = 32` (breaks 28C and 36C SKUs; case 1).
- **Key platform lookups by full `SoC_version`** (e.g. `Ascend950DT_9582`), **NOT** `Short_SoC_version` (every SKU reports `Ascend950`). Also note `platform_config` `ddr_rate` is a relative bin index, not bytes/sec.
- **Query dynamically at runtime:** `props = torch.npu.get_device_properties(0)` (`props.cube_core_num`, `props.vector_core_num`, `props.L2_cache_size`, `props.total_memory`, `props.name`) or `PlatformAscendC::GetCoreNumAic()/GetCoreNumAiv()/GetCoreMemSize(...)`. Recalibrate compute-vs-memory ridge points per SKU (`950DT` has ~`2.5×` the HBM BW of `950PR` at identical compute).

## 1. Architectural specs & calibrated limits (`Ascend950DT_9582`, 32 AIC / 64 AIV @ 1.649 GHz)

| Subsystem | Spec / Measured Limit (`reference/measured.md`, `hardware_bundle`) |
|---|---|
| **On-chip SRAM (per 1C:2V AI Core)** | **L1** `512 KiB` (`2 × 256 KiB` banks); **L0A** `64 KiB` (`FRACTAL_NZ`); **L0B** `64 KiB`; **L0C** `256 KiB`; **UB** `256 KiB` physical per AIV (`512 KiB` aggregate across the 2 AIVs — **NOT** a single shared 512 KiB pool; default `GetCoreMemSize(UB)` = `248 KiB` / `253,952 B`, `256 KiB` with `--cce-disable-vf-stack-reserved-ubuf`; SIMT `DYN_UBUF` max `216 KiB` / `221,184 B` with `≥32 KiB` DCache); **`__ssbuf__` (SSBuffer)** = **`3 KiB`** shared in `__mix__(1, 2)` (`1 KiB` each AIC/AIV0/AIV1 in non-MIX, 32 B aligned — **NOT** 256 KiB!); **BT** `4,096 B` |
| **Removed 3510 datapaths** | **No direct `GM → L0A` or `GM → L0B`** (must stage via L1); **`LoadDataWithTranspose` is `L1 → L0B` ONLY** (not `L1 → L0A`, despite stale appendix tables) |
| **I-Cache split** | **AIC = `32 KiB`**, **AIV = `16 KiB`** (`+40.4%` stall beyond 16 KiB), **SIMD VF = `8 KiB`** (case 2) |
| **Cube relative throughput (vs FP16/BF16 = `1×`)** | Base `8,192 FLOP/c/AIC` (`432.2 TFLOPS` meas. on 32C): **`FP4 (e2m1/e1m2) = 4×`** (`1,728.5 TFLOPS` meas.), **`FP8 (e4m3fn/e5m2/hif8) = 2×`**, **`HF32 = 0.5×`**, **`FP32 = 0.0625×` (`1/16×`**; ~`6.7×` conv gap with/without HF32); `int4b_t` Cube unsupported |
| **Latency ladder (SIMT P-chase @ 1.649 GHz)** | SIMT L1 DCache (`≤96 KiB`): **`39.4 ns` (`65 cyc`)** → Shared L2 (`256 KiB–128 MiB`): **`128.5–130.1 ns` (`212–214 cyc`)** → HiZQ 2.0 (`≥192 MiB`): **`255.3–256.6 ns` (`421–423 cyc`)** |
| **HiZQ 2.0 & L2 bandwidth (32C / 64 AIV)** | HBM Read **`4,014–4,044 GB/s`**, Write **`3,792 GB/s`** (`94.5%`), **Simultaneous R+W `3,387 GB/s` (`-15.6%` turnaround tax)** → `t_gm ≈ max(R, W) + 0.3·min(R, W)`; `quad28` (7/8 AIC/quadrant) peaks at **`4,301.5 GB/s`**. L2 peak **`5.27 TB/s`** (`5,184 GB/s` pinned up to `112 MiB` via `NORMAL_PERSISTENT` + `NOTALLOC_KEEP` vs `3,706 GB/s` thrash: `+39.9%`) |
| **1C:2V BIU read bottleneck** | Solo AIC `MTE2 (GM→L1)` = `164.5 GB/s`; solo AIV0 `MTE2 (GM→UB)` = `164.6 GB/s`. **Concurrent `AIC + AIV0 + AIV1 MTE2` shares ONE `165.0 GB/s` BIU read port** → AIC stalls **`2.991×`**, AIV stalls `2.49×` (AIV has higher priority; case 3) |
| **1C:2V full-duplex zero-contention rings** | `AIV MTE2 + MTE3` = `0.995×` (`328 GB/s`); `AIC MTE2 + MTE1` = `0.998×` (`417 GB/s`; note `L1→L0A` + `L1→L0B` serialize `2.00×` on 1 `PIPE_MTE1`); **`Fixpipe L0C→UB` `DUAL_DST` = `406.4 GB/s` (`256 B/c`, `1.963×` vs `SINGLE` `207–210 GB/s`)**; `Fixpipe + UB→L1` = `1.000×` (`418.2 GB/s`); `MMAD + MTE1(pong) + Fixpipe(pong)` = `1.0015×` |
| **Pipe FIFO depths (`GET_IQENT`)** | AIC: `MTE2=16, MTE1=32, M=16, FIX=32`; AIV: `MTE2=16, MTE3=16, V=32`. Scalar stalls spike `6.4×` past queue depth (`MTE2` 32, `M` 18–24, `MTE1` 40) |
| **Sync, DCCI, SIMT launch & floor** | `SET_FLAG+WAIT_FLAG = 4.24 ns`; `BAR.ALL = 3.64 ns`; Mode-4 intra-block = `10.31 ns/rt`; `DCCI ENTIRE_OUT (16 lines) = 625.4 ns` (`1 line = 197.2 ns`); empty SIMT `asc_vf_call = 121.0 ns` (~200 cyc); empty kernel launch floor `~1.09 µs` (`MSPTI`) |
| **BF16 Cube precision floor** | Irreducible `σ ≈ 2.6e-6 × sqrt(ceil(K / 128))` (`mmad(k=256)` splits to `2×128` in hardware; split-K via GM passes through HF32 19-bit mantissa and is *worse*; case 8) |

## 2. Hardware contracts (silent failure invariants that tests miss)

1. **Silent 0-byte DMA traps (`dav-3510`).** Legacy `asc_copy_ub2gm()` silently transfers 0 bytes — always use 7-arg `asc_copy_ub2gm_align(..., asc_store_l2_cache_mode::...)`. Passing `enable_nz2nd = true` to Fixpipe `L0C→UB/GM` without first configuring `ND_PARA` (`asc_set_l0c_copy_nz_para` / `asc_set_nd_para` / `asc_set_l0c2gm_nz2nd`) silently executes a 4-cycle 0-byte NO-OP (case 4).
2. **Never exceed `512 KiB` L1.** L1 overflow raises no compile or runtime error — it causes a **silent full hang until ~300 ms timeout**. Enforce `static_assert` / compile-time memory budgets.
3. **Mode-4 intra-block sync (`AIC ↔ AIV0/AIV1`) is PIPE-strict, `+16` asymmetric, and collides with KFC.**
   - `DAV_3510` strictly enforces the `PIPE` parameter (a mismatched pipe compiles to a **silent no-op**).
   - AIC signals/waits `fid` (AIV0) and `fid + 16` (AIV1); AIV always uses `fid & 0xf` (`0..15`).
   - High-level `Matmul` (KFC) secretly reserves `flagId 15` & `31` (`SyncAll` uses `11–14`); safe custom flags beside high-level Matmul = `[2N, 10]`, while raw `Mmad + Fixpipe` owns `0..15`. Never mix `REGIST_MATMUL_OBJ` with custom AIC sync.
4. **Fixpipe has zero device-side parameter assertions.** Invalid params silently corrupt UB:
   - `dstStride` is in **elements** (not 32B blocks); `srcStride` is in `16`-element `BLOCK_CUBE` units. `FixpipeParamsArch3510 p{};` does **not** zero-init `deqScalar`.
   - `DUAL_DST_SPLIT_N` requires **`nSize % 32 == 0`**, `NoQuant`, `reluEn=false`; `DUAL_DST_SPLIT_M` requires even `mSize`. Note the offset convention difference: high-level `AscendC::Fixpipe` halves (`>> 1`) the AIC UB offset in multi-tile M loops, whereas raw C-API `asc_copy_l0c2ub(..., DUAL_DST_SPLIT_M, ...)` takes the **exact unhalved** local `dst_ub` byte offset (identical on AIV0 & AIV1; `reference/intrinsics.md`).
5. **SIMT UB declaration & DCache partition.** SIMT shares per-AIV UB with `≥32 KiB` mandatory DCache (max `216 KiB` UB; default `128 KiB` DCache). Always declare SIMT UB as `static __ubuf__ T buf[N];` inside `__simt_vf__` (raw `__ubuf__*` parameters fault `ACL 507015`).
6. **Bidirectional D-Cache & NDDMA coherence.**
   - Scalar reads of peer-written GM require `asc_dcci_entire` / `asc_dcci_single` (or `asc_load_dev`); pad per-core scalar GM outputs to **`≥512 B`** to prevent false sharing.
   - **Bidirectional UB D-Cache:** both vector/MTE2→scalar reads AND scalar→VF reads require UB DCache flush/invalidate (`asc_ub_dcci_single` / `asc_dcci_entire_ub`) plus explicit `PIPE_V/MTE2 ↔ PIPE_S` sync (`asc_set_ctrl(1ull << 49)` enables scalar DCache on UB reads). Best practice: avoid scalar UB writes completely by computing masks/metadata inside `__simd_vf__`.
   - `NDDMA` (`MultiCopyConfig`) requires `NdDmaDci()` before copying or it reads stale data.
7. **Never unthrottled-poll `ReadGmByPassDCache`.** It locks the BIU bus; poll L2-cached or use `comm::backoff()` (64-cycle pause).
8. **MXFP4 / MXFP8 MAD alignment & parity.** `MAD_K % 64 == 0` is mandatory; zero-fill K-tails and padded MN rows in L1 (`asc_fill_l1`). Under L0 double-buffering, data and MX scales must share exact parity offset `HALF_L0_SIZE * (idx & 1)`.
9. **Pipe barriers vs `PIPE_S` & dual clock domains.** `asc_sync_pipe(PIPE_X)` does **not** stall `PIPE_S` (use explicit `PIPE_X → PIPE_S` flag before reading counters/results). `asc_get_system_cycle()` ticks at **`1.000 GHz`** (never call `asc_get_system_clock()`, which lowers to `DIV.s64`), whereas SIMT `clock64()` ticks at core clock (**`1.65 / 1.80 GHz`**).

## 3. Cross-operator patterns & production idioms (`FlashMLA`, `DeepGEMM-Ascend`, `cannbot`)

- **BIU coalescing law (staging sparse/strided GM through UB):** BIU only coalesces `GM → L1` when **both source and destination are contiguous**. Direct strided ND2NZ scatter from GM to L1 collapses L2 bandwidth — stage sparse tokens contiguously `GM → UB` (via `gather2`), transpose ND2NZ in UB via SIMD VF (`+1`-row UB bank pad), then stream `UB → L1` (`422 GB/s` dual-AIV; case 5).
- **`gather2` (2× in-flight sparse MTE2):** With MTE2 queue depth = 16 per AIV, pair adjacent tokens `(even, odd)` in SIMD VF, sort into `(smaller, larger)` (`src_stride = addr(larger) - addr(smaller) >= 0`, guarded by 40-bit stride cap), and issue one `burst_count=2` `asc_copy_gm2ub_align` (doubles in-flight sparse tokens to 32/AIV = 64/AI Core). Pack `[data | scales]` per token so one burst fetches both.
- **Batched discrete metadata reads in DataCache:** In sparse/indexed inner loops, do **not** interleave 1–2 scalar metadata reads (`GetValue` / index loads) with `DataCopyPad`/MTE2. Batch-read indices/metadata into a cache-line-friendly local array first, then consume them at original granularity.
- **Hybrid-core launch header forwarding via `3 KiB __ssbuf__`:** In 1C:2V kernels, have AIV copy the full `TilingData` once, extract compact `CVSharedParams`, and forward them to AIC via the shared `3 KiB __ssbuf__` + Mode-4 flag — avoiding a duplicate full tiling copy on AIC.
- **Replicated kernel arguments (`8 × 512 B`):** Copy small kernel-arg structs (`≤512 B`) into 8 512B-strided slices indexed by `(core_idx & 7) * 512` so `84–108` cores (AIC+AIV) do not hammer one cold-L2 line at launch.
- **32 hardware buffer mutexes (`asc_lock` / `asc_unlock`):** Independent of the 8 `PipeEvent` IDs (`0..7`); use IDs `0..31` for deep multi-stage rings across `MTE2/MTE1/M/V/MTE3` and `unit_flag` (`ENABLE_KEEP`/`ENABLE_UPDATE`) for zero-overhead `M → FIX` sync.
- **Skip-scale via `3 KiB __ssbuf__`:** Keep FlashAttention `O` resident in L0C (`256 KiB`) until `max((new_max - old_max) * sm_scale) > 6.0`; pass compact per-AIV rescale flags through `__ssbuf__` read by AIC as one `volatile uint64_t` (saves Fixpipe + UB rescale traffic and lowers power for higher sustained clock; case 6).
- **SIMD VF throughput principles (`VL = 256 B`, 8 predicate regs):**
  - Keep VF code **`≤ 8 KiB`** (`#pragma unroll 1` emits hardware `VLOOP`).
  - Prefer fused ops (`asc_exp_sub`), 2-vector interleaving (`j += 2` across both UB bank groups), and `asc_or` over `asc_add` when merging disjoint bit lanes (1 cycle faster).
  - Integer SIMD runs at **half FP throughput** (`2` cyc vs `1` cyc in 2-slot VALU), and Reduce/Pack/Unpack are 1-slot (no dual-issue). Use `Compare + Select` for bitwise-exact NaN/±0 max/min.
- **L2 cache hints & stackless coroutines:** Put `NOTALLOC_KEEP` on streaming operands (`A` when `num_n_blocks ≤ 2`, `B` when `num_m_blocks ≤ 2`; decode KV when `NUM_HEAD_SPLITS == 1`) and `NOTALLOC_CLEAN` on write-once outputs. Overlap independent async phases (e.g. epilogue + comm) via resumable state structs + bounded `advance_*()` steps rather than coarse barriers.

## 4. Memory, buffer & fractal layouts

- **L1 (`512 KiB`) dual-bank split:** Bank 0 = `[0, 256 KiB)`, Bank 1 = `[256 KiB, 512 KiB)`. Split Ping/Pong or AIV0/AIV1 halves across the two banks (`l1_offset = 256 KiB * half_id`) so MTE2 writes and MTE1 reads never collide.
- **Bit-exact `UB_ADDR[17:0]` & the `256 B` SIMD/SIMT reversal:**
  `UB_ADDR[17:0] = { BANK_DEPTH[8:0], BANK[0], BG[2:0], SUBBANK[1:0], BYTE[2:0] }` (8 bank groups × 2 banks = 16 banks; 2 SIMD reads to different banks in the same group do NOT conflict; W+W in same group conflicts).
  - **SIMT half-warp (`16 × 8 B = 128 B` period):** `stride 0/4/8 B = 48 ns` (1-way) → `16 B = 51 ns` (2-way) → `32 B = 57 ns` (4-way) → `64 B = 77 ns` (8-way) → **`128 / 256 / 512 B = 115.6 ns` (16-way MAX!)**. Adding `+256 B` flips `BANK[0]` (SIMD safe) yet hits **worst-case 16-way SIMT serialization**! Legacy 910B `0x10000` (64 KiB) hits the **same bank** on 950.
  - **UB bank-conflict elimination:** Pad NZ UB buffers by **`+1` row** (`rows + 1` or `rows | 1`, stripped by `src_gap_32b = 1` in `asc_copy_ub2l1`); pad UB transpose stride by `+32 B`; use odd SIMT chunk stride (`| 1u`) and XOR-swizzled SIMT histograms (`tid ^ warp_id`).
- **GM stride hash collapse (`PA[10]`):** Cold HBM peaks at **`stride = 1024 B`** (`1,736 GB/s`), drops **`-38%` at `4 KiB`**, and collapses **`2.6×` (HBM) / `4.1×` (Warm L2)** at `1 MiB`! Pad power-of-2 row strides (`4 KiB`, `512 KiB`, `1 MiB`) by `+512 B` or `+1024 B`.
- **Fixpipe alignment cliffs:** Direct `L0C → GM` Fixpipe is fastest on **512 B-aligned rows** (`(mad_n * elem_bytes) % 512 == 0`); unaligned rows with `block_m ≥ 128` are faster via `L0C → UB (DUAL_DST_SPLIT_M) → MTE3 GM`. Align large Fixpipe stores to **128 B L2 sectors** (split edge first if `dst % 128 == 64`).
- **Fractal L0A/L0B rules (`DAV_3510`):** L0A is **`FRACTAL_NZ`** (changed from 910B `ZZ`/`ZN`); `LoadDataWithTranspose` is **`L1 → L0B` only** (`m_step` even for 8-bit/4-bit). In `L1 → L0B`: `QK^T` uses `asc_copy_l12l0b` (no transpose), `SV` uses `asc_copy_l12l0b_transpose`.
- **SIMT RF tiers & wave cliff (`128 KiB` RF, 4 warp schedulers/AIV):**
  - Max registers/thread: **`1025–2048t` → `≤16 regs`** (`24-reg × 2048t` hangs!), `513–1024t` → `≤32 regs`, `257–512t` → `≤64 regs`, `≤256t` → `≤127 regs`.
  - **Wave quantization cliff:** `1024t (32w)` peaks; **`1056t (33w)` drops `-21%`**! Always launch multiples of `256/512/1024` threads (`LAUNCH_BOUND(N)` must match `Dim3(N)`). Beware **128 B DCache sector amplification** (`64×` on BF16 random GM reads).

## 5. Compiler invariants, local header lookup & CPU-only static gate

- **Essential `bisheng` flags for `dav-3510` (`.asc` / Ascend C):**
  `-Ofast -std=c++20 --npu-arch=dav-3510 --cce-res-usage -mllvm -cce-aicore-dcpreload-args=false --cce-disable-vf-stack-reserved-ubuf -mllvm -enable-hiipu-vf-loop-unroll -Wno-unneeded-internal-declaration` (add `-mllvm -cce-loop-vfcall-specialization=false` if Bisheng 15 allocates a spurious VF UB stack in single-row loops; see `reference/intrinsics.md` for full shared-library link flags).
- **Four general compiler invariants (version-specific bugs live in `cases.md` Cases 10–11):**
  1. **Implicit SIMD VF fusion crosses `PIPE_V → PIPE_S` barriers:** `bisheng` automatically merges consecutive `__simd_vf__` calls into one `.vector.thread` symbol, bypassing scalar barriers between them. Keep inter-VF state in vector UB (`asc_mem_bar(VST_VLD)`) or annotate with `__no_simd_vf_fusion__`, and verify `.vector.thread` symbols in `asc950_audit.py`.
  2. **Keep FP32 arithmetic/comparisons in vector VFs, not device scalar:** Device scalar FP32 math/comparisons under `-Ofast` can fail instruction selection or lack libm lowering; perform all FP32 math inside `__simd_vf__` (or inspect IEEE-754 `uint32_t` bit patterns on scalar).
  3. **Query local CANN headers on demand instead of memorizing C-API overloads:** C-API signatures and deprecations shift across CANN minor releases. Query the machine's installed headers directly before writing code:
     ```bash
     python3 tools/query_capi.py asc_copy_l0c2ub asc_reduce_max asc_storealign --type bfloat16_t
     ```
  4. **Run the CPU-only static SASS/source gate before spending NPU time (`tools/README.md`):**
     ```bash
     python3 tools/asc950_audit.py kernel.sass kernel.cpp --strict
     python3 tools/sasscmp_ascend.py base.sass new.sass
     ```
     Pass gate: zero silent 0-byte DMA traps, zero unthrottled `ReadGmByPassDCache`, AIC `≤32 KiB` / AIV `≤16 KiB` / VF `≤8 KiB` I-Cache, dynamic multi-SKU core count (no hardcoded 32-core launch), `DUAL_DST` on 1C:2V Fixpipe, SIMT RF tier & wave quantization respected, `NOTALLOC_KEEP` on streaming loads, and `≥512 B` scalar GM stride.
