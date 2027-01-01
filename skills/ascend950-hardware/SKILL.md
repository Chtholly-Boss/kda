---
name: ascend950-hardware
description: >-
  Measured limits, multi-SKU topology, hardware contracts, 1C:2V bus arbitration,
  memory/buffer layouts, bisheng compiler flags, production idioms, and CPU-only
  SASS/source audits for Huawei Ascend 950 NPUs (Arch 3510 / dav-3510: Ascend 950DT
  96 GiB & 144 GiB, Ascend 950PR, 28/32/36 AIC, 56/64/72 AIV, CANN 9.2/9.3). Use when
  writing, reviewing, tuning, or auditing Ascend C, SIMD/SIMT VF, TileLang-Ascend,
  Triton-Ascend, or PyPTO kernels on Ascend 950, or judging whether a kernel is at
  the hardware limit.
---

# Ascend 950 (`dav-3510` / Arch `3510`) kernels: multi-SKU limits, contracts, idioms, layouts

Check the exact SKU before writing or sizing any kernel (`python3 scripts/device_probe.py` or `torch.npu.get_device_properties(0)`): **Ascend 950 ships in multiple core-count, clock, L2, and memory bins (§0).**
Grounded in live `Ascend950DT_9582` silicon probes (`scripts/`), CANN `9.3.0-beta.1` platform configs, `msobjdump --sass` (`elf64-hiipu`), 109 Huawei/HiSilicon patents, DeepSeek `FlashMLA` & `DeepGEMM-Ascend`, and `cannbot-skills`.

| File | When to read |
|---|---|
| `reference/intrinsics.md` | **Read first before writing `.asc` code:** exact verified CANN 9.3 `dav-3510` 1C:2V C-API signatures, parameter units, build flags, and SIMD VF syntax |
| `cases.md` | Incident evidence, silent zero-byte/hang/compiler traps, and ruled-out structures (dead ends) |
| `reference/measured.md` | Full Round 1 & Round 2 microbenchmark tables and SKU calibration data |
| `reference/microarch-model.md` | First-principles 1C:2V execution model, bus equations, and analytical cycle budget |
| `scripts/` | Reproducible device probe + silicon microbenchmarks (`scripts/recorded/` reference logs) |
| `tools/README.md` | CPU-only static audit (`asc950_audit.py`) and `elf64-hiipu` SASS diff (`sasscmp_ascend.py`) |

## 0. The chips (multi-SKU Ascend 950 matrix — NEVER hardcode 32 cores or 96 GiB)

All Ascend 950 (`__NPU_ARCH__ == 3510`, `dav-3510` / `dav-c310`) SKUs share the **identical** 1C:2V microarchitecture, on-chip SRAM capacities (`512 KiB` L1, `64 KiB` L0A/L0B, `256 KiB` L0C, `248 KiB` user UB per AIV / `256 KiB` with compiler flag, `4 KiB` BT), SIMD-RegBase + SIMT engines, and intrinsic ISA. What **differs by SKU** (CANN 9.3 `platform_config/Ascend950*.ini` + live cluster inventory):

| SKU Tier | Representative SoC / Cluster | Cube (`AIC`) | Vector (`AIV`) | Core Clock | L2 Cache | HBM / Memory Tier | Dense FP16/BF16 Peak (8192 FLOP/c/AIC) |
|---|---|---:|---:|---:|---:|---|---:|
| **950DT 28-core** | `950DT_9571/72/75/76` (`73/74/77/78` = 112 MiB L2) | **28** | **56** | 1,650 MHz | 112 / 128 MiB | HiZQ 2.0 (~4 TB/s) | 378.5 TFLOPS |
| **950DT 32-core** | `950DT_9581/82/85/86` (`83/84/87/88` = 112 MiB L2) — *calibrated* | **32** | **64** | 1,650 MHz | 112 / 128 MiB | **96 GiB** HiZQ 2.0 (4.0 TB/s) | **432.5 TFLOPS** (meas. `432.2`) |
| **950DT 36-core** | `950DT_9591/92/95/96`, `95A1/95A2` (e.g. `hisi-950DT` 144 GiB tier) | **36** | **72** | **1,800 MHz** | 128 MiB | **144 GiB** HiZQ 2.0 | **530.8 TFLOPS** |
| **950PR (Prefill/Rec)** | `950PR_9579/7b/7d` (28C), `9589/8b` (32C), `9599` (36C @ 1800) | 28 / 32 / 36 | 56 / 64 / 72 | 1,650 / 1,800 MHz | 96 / 112 / 128 MiB | 112–128 GiB @ **1.4–1.6 TB/s** | 378.5 / 432.5 / 530.8 TFLOPS |

- **Query dynamically at runtime**: read `props = torch.npu.get_device_properties(0)` (`props.cube_core_num`, `props.vector_core_num`, `props.L2_cache_size`, `props.total_memory`, `props.name`) or `PlatformAscendC::GetCoreNumAic()/GetCoreNumAiv()/GetCoreMemSize(...)` in host tiling. Never hardcode `GRID_SHAPE = 32` (production kernels that assert `num_sm == 32` abort on 28-core and 36-core SKUs; case 1).
- **Roofline shift (950PR vs 950DT)**: compute/SRAM are identical, but 950DT has ~2.5× higher HBM bandwidth than 950PR, shifting the compute-vs-memory ridge point proportionally. Always recalibrate memory-bound cutoffs per SKU.

## 1. Measured limits (`Ascend950DT_9582`, 32 AIC / 64 AIV @ 1.649 GHz, 96 GiB, 128 MiB L2)

| Quantity | Measured on `Ascend950DT_9582` (`reference/measured.md`) |
|---|---|
| **On-chip SRAM (per 1C:2V AI Core)** | L1 `512 KiB` (2 × 256 KiB banks); L0A `64 KiB` (NZ); L0B `64 KiB`; L0C `256 KiB`; **per-AIV UB = `248 KiB` (`253,952 B`)** user-usable (`256 KiB` with `--cce-disable-vf-stack-reserved-ubuf`, **NOT** a shared 512 KiB pool!); SIMT UB max **`216 KiB`** (`≥32 KiB` mandatory DCache) |
| **I-Cache split** | **AIC = `32 KiB`**, **AIV = `16 KiB`** (`+40.4%` stall beyond 16 KiB), **SIMD VF = `8 KiB`** (case 2) |
| **Latency ladder (SIMT P-chase @ 1.649 GHz)** | SIMT L1 DCache (`≤96 KiB`): **`39.4 ns` (`65 cyc`)** → Shared L2 (`256 KiB–128 MiB`): **`128.5–130.1 ns` (`212–214 cyc`)** → HiZQ 2.0 (`≥192 MiB`): **`255.3–256.6 ns` (`421–423 cyc`)** |
| **HiZQ 2.0 bandwidth (64 AIV, 512 MiB)** | Read **`4,014–4,044 GB/s`**; Write **`3,792 GB/s`** (`94.5%`); **Simultaneous R+W `3,387 GB/s` (`-15.6%` turnaround tax)** → model `t_gm ≈ max(R, W) + 0.3 * min(R, W)` |
| **4-HBM-stack topology (`quad28`)** | `7/8` AICs per quadrant (28 AIC / 56 AIV) achieves **`4,301.5 GB/s`** (`max=109.2 µs`), beating contiguous-28 (`4,203.5`) and all-32 (`4,164.2`, tail `128.9 µs`) on pure HBM streams |
| **L2 bandwidth & pinning** | `5.27 TB/s` peak (`5,184 GB/s` protected up to **`112 MiB` = 87.5%** via `NORMAL_PERSISTENT` + `NOTALLOC_KEEP` on streaming loads, vs `3,706 GB/s` under `FIRST_VICTIM` thrash: **`+39.9%`**) |
| **Cube peak (`32 AIC @ 1.649 GHz`)** | FP16/BF16 `asc_mmad` (`128³`): **`432.2 TFLOPS`** (`4096 FMA/c/AIC`); FP8: `~865 TFLOPS`; **MXFP4 `asc_mmad_mx` (`128×256×128`)**: **`1,728.5 TFLOPS` (`4.000×` exact FP16!)** |
| **1C:2V BIU read bottleneck** | Solo AIC `MTE2 (GM→L1)` = `164.5 GB/s`; solo AIV0 `MTE2 (GM→UB)` = `164.6 GB/s`. **Concurrent `AIC + AIV0 + AIV1 MTE2` shares ONE `165.0 GB/s` BIU read port** → AIC stalls **`2.991×`**, AIV stalls `2.49×` (AIV has higher priority!) (case 3) |
| **1C:2V full-duplex zero-contention rings** | `AIV MTE2 + MTE3` = `0.995×` (`328 GB/s`); `AIC MTE2 + MTE1` = `0.998×` (`417 GB/s`, note `L1→L0A` + `L1→L0B` serialize `2.00×` on 1 `PIPE_MTE1`); **`Fixpipe L0C→UB` `DUAL_DST_SPLIT_N` = `406.4 GB/s` (`256 B/c`, `1.963×` vs `SINGLE` `207–210 GB/s`)**; `Fixpipe + UB→L1` = `1.000×` (`418.2 GB/s`); `MMAD + MTE1(pong) + Fixpipe(pong)` = `1.0015×` |
| **Pipe FIFO depths (`GET_IQENT`)** | AIC: `MTE2=16, MTE1=32, M=16, FIX=32`; AIV: `MTE2=16, MTE3=16, V=32`. Scalar stalls hit `6.4×` at MTE2 burst 32, `M` burst 18–24, `MTE1` burst 40 |
| **Sync, DCCI, SIMT launch & floor** | `SET_FLAG+WAIT_FLAG = 4.24 ns`; `BAR.ALL = 3.64 ns`; Mode 4 intra-block = `10.31 ns/rt`; `DCCI ENTIRE_OUT (16 lines) = 625.4 ns` (`1 line = 197.2 ns`); empty SIMT `asc_vf_call = 121.0 ns` (~200 cyc); empty kernel launch floor `~1.09 µs` (`MSPTI`) |
| **BF16 Cube precision floor** | Irreducible `σ ≈ 2.6e-6 × sqrt(ceil(K / 128))` (`mmad(k=256)` splits to `2×128` in hardware; split-K via GM uses HF32 19-bit mantissa and is *worse*; case 8) |

## 2. Hardware contracts (silent failure invariants that tests miss)

1. **Never call legacy `asc_copy_ub2gm()` on `dav-3510`.** Both 3-arg (`65536` overflows `burst_len` to `0`) and 6-arg overloads compile cleanly and **silently write 0 bytes** (`tail_byte=0x00`). Always use 7-arg `asc_copy_ub2gm_align(..., asc_store_l2_cache_mode::...)` (case 4).
2. **Never pass `enable_nz2nd = true` to `asc_copy_l0c2ub` / `asc_copy_l0c2gm` without `asc_set_l0c_copy_nz_para(1, 0, 0)` (CANN 9.3 non-deprecated) / `asc_set_nd_para()` / `asc_set_l0c2gm_nz2nd()`.** Hardware reads `nd_num = 0` and silently executes a 4-cycle **0-byte NO-OP** (case 4).
3. **Never exceed `512 KiB` L1.** Overflowing L1 does not raise a compile or runtime error — it causes a **silent full hang until ~300 ms timeout**. Enforce `static_assert` / CMake compile-time budget checks.
4. **Mode-4 intra-block sync (`AIC ↔ AIV0/AIV1`) enforces `PIPE`, is `+16` asymmetric, and collides with KFC.**
   - Unlike 910B (`DAV_2201`), `DAV_3510` strictly enforces the `PIPE` template param (blocking only that pipe; `<4, PIPE_FIX>` on AIV or `<4, PIPE_V>` on AIC compiles to a **silent no-op**).
   - AIC signals/waits `flag_id` (AIV0) and `flag_id + 16` (AIV1); AIV **always** uses `flag_id & 0xf` (`0..15`, 4-bit max 15).
   - High-level `Matmul` runs via KFC and **secretly reserves `flagId 15` & `31`** (`SyncAll` uses `11–14`). Safe custom flags beside high-level Matmul = `[2N, 10]`; raw low-level `Mmad + Fixpipe` owns all `0..15`. Do not mix `REGIST_MATMUL_OBJ` with custom AIC sync (deadlocks in KFC server loop).
5. **Fixpipe (`FixpipeParamsArch3510`) has zero device-side assertions.** All `ASCENDC_ASSERT` / param checks compile away on device and invalid params silently corrupt UB:
   - `dstStride` is in **elements** (not 32B blocks as in `FixpipeParamsV220`, which also compiles!); `srcStride` is in **`16`-element `BLOCK_CUBE` units** from physical `baseM`.
   - `FixpipeParamsArch3510 p{};` does **not** zero-init `deqScalar` — set it explicitly.
   - `DUAL_DST_SPLIT_N` requires **`nSize % 32 == 0`** (even though high-level messages say `%16`), `NoQuant`, `reluEn=false`; `DUAL_DST_SPLIT_M` requires even `mSize`. **Offset distinction (live-verified):** high-level `AscendC::Fixpipe` halves (`>> 1`) the AIC UB offset in multi-tile M loops, whereas raw C-API `asc_copy_l0c2ub(..., DUAL_DST_SPLIT_M, ...)` takes the **exact unhalved** local `dst_ub` byte offset (identical on AIV0 & AIV1; see `reference/intrinsics.md` §3/§5).
6. **Per-AIV UB & SIMT DCache split.** Each AIV owns `248 KiB` usable UB (`256 KiB` only with `--cce-disable-vf-stack-reserved-ubuf`). SIMT shares UB with DCache (**≥32 KiB mandatory** → max **`216 KiB`** UB; default 128 KiB DCache). Always declare SIMT UB as `static __ubuf__ T buf[N];` inside `__simt_vf__` (raw `__ubuf__*` faults `ACL 507015`).
7. **Scalar D-Cache, UB D-Cache & NDDMA coherence.**
   - Scalar reads of peer-written GM require `asc_dcci_entire` / `asc_dcci_single` (or `asc_load_dev`); pad per-core scalar GM outputs to **`≥512 B`** to prevent cache-line false sharing.
   - **Bidirectional UB D-Cache coherence:** scalar reads of SIMD/SIMT-VF-written UB require `asc_ub_dcci_single` / `asc_dcci_entire_ub()` (place shared scalar line `alignas(64)` at the end of UB; `asc_set_ctrl(1ull << 49)` enables scalar DCache on UB reads), **and** scalar writes to UB before a VF reads that UB ALSO require `asc_dcci_entire_ub()` + `PIPE_S → PIPE_V` sync (better: compute masks/metadata inside `__simd_vf__` so scalar code never writes UB).
   - `NDDMA` (`MultiCopyConfig`) requires `NdDmaDci()` before copying or it reads stale data.
8. **Never unthrottled-poll `ReadGmByPassDCache`.** It locks the BIU bus; poll L2-cached or use `comm::backoff()` (64-cycle pause).
9. **MXFP4 / MXFP8 MAD alignment & parity.** `MAD_K % 64 == 0` is mandatory; zero-fill K-tails (`<64`-aligned) and padded MN rows in L1 (`asc_fill_l1`). Under L0 double-buffering, data and MX scales must share exact parity offset `HALF_L0_SIZE * (idx & 1)`.
10. **Pipe barriers vs `PIPE_S` & dual clock domains.** `asc_sync_pipe(PIPE_X)` does **not** stall `PIPE_S` (use explicit `PIPE_X → PIPE_S` flag before reading counters/results). `asc_get_system_cycle()` ticks at **`1.000 GHz`** (never call `asc_get_system_clock()`, which lowers to `DIV.s64`), whereas SIMT `clock64()` ticks at core clock (**`1.65 GHz` / `1.80 GHz`**).

## 3. Instruction notes, `bisheng` flags & production idioms (`FlashMLA` + `DeepGEMM-Ascend`)

- **Essential `bisheng` flags for `dav-3510` (`.asc` / Ascend C):**
  ```
  -Ofast -std=c++20 --npu-arch=dav-3510 --cce-res-usage
  -mllvm -cce-aicore-dcpreload-args=false     # avoids HW bug in kernel arg preload
  --cce-disable-vf-stack-reserved-ubuf        # fail compile on VF spill & unlock full 256 KiB UB
  -mllvm -enable-hiipu-vf-loop-unroll
  -Wno-unneeded-internal-declaration          # keeps __simd_callee__ from being dropped
  ```
  Add `-mllvm -cce-loop-vfcall-specialization=false` if Bisheng 15 allocates a spurious VF UB stack in single-row loops.
- **BIU coalescing law (why sparse KV stages through UB):** BIU only coalesces `GM → L1` when **both source and destination are contiguous**. Strided on-the-fly ND2NZ scatter from GM to L1 collapses L2 bandwidth — stage sparse tokens contiguously `GM → UB` (via `gather2`), run a SIMD VF ND2NZ transpose in UB, then stream `UB → L1` (`asc_copy_ub2l1` at `422 GB/s` dual-AIV; case 5).
- **`gather2` (2× MTE2 in-flight tokens):** With MTE2 queue depth = 16 per AIV, pair adjacent tokens `(even, odd)` in a SIMD VF, sort into `(smaller, larger)` (`src_stride = addr(larger) - addr(smaller) >= 0`, guarded by 40-bit MTE2 stride cap), and issue one `burst_count=2` `asc_copy_gm2ub_align` (doubles in-flight sparse tokens to 32/AIV = 64/AI Core). Pack decode `[data | scales]` per token so 1 MTE2 burst fetches both.
- **32 hardware buffer mutexes (`asc_lock` / `asc_unlock`):** Independent of the 8 `PipeEvent` IDs (`0..7`); use IDs `0..31` for deep multi-stage rings across `MTE2/MTE1/M/V/MTE3` (and `unit_flag` `ENABLE_KEEP/ENABLE_UPDATE` for zero-overhead `M → FIX` sync).
- **Replicated kernel arguments (`8 × 512 B`):** Copy small kernel-arg structs (`≤512 B`) into 8 512B-strided slices indexed by `(core_idx & 7) * 512` to prevent all `96–108` cores (AIC+AIV) hammering one cold-L2 cache line at launch.
- **Skip-scale via SS Buffer (`__ssbuf__`):** Keep FlashAttention `O` in L0C (`256 KiB`) until `max((new_max - old_max) * sm_scale) > 6.0`; pass per-AIV flags through `ss_buf` read by AIC as one `volatile uint64_t` (avoids Fixpipe + UB rescale overhead and lowers power for higher sustained clock).
- **SIMD VF peak tricks (`<c_api/asc_simd.h>`, `VL = 256 B`, 8 predicate regs):**
  - Keep VF code **`≤ 8 KiB`** (`#pragma unroll 1` emits hardware `VLOOP`).
  - Use `asc_exp_sub(dst, x, max, mask)`; merge `asc_float2bfloat16_rn` + `_rn_v2` via `asc_or` (1 cycle faster than `asc_add`); use `vsstb(..., POST_UPDATE)` (not `asc_storealign_postupdate`, which has a pass-by-ref bug); process 2 adjacent 256B vectors (`j += 2`) to interleave both UB bank groups.
  - Note **integer SIMD is half throughput of FP** (`2` cyc vs `1` cyc in 2-slot VALU), and Reduce/Pack/Unpack are 1-slot (no dual-issue). `Reg::Max/Min` NaN/±0 semantics are undocumented; use `Compare + Select` for bitwise-exact max/min.
- **L2 cache hints & stackless coroutines:** Put `NOTALLOC_KEEP` on the streaming operand (`A` when `num_n_blocks ≤ 2`, `B` when `num_m_blocks ≤ 2`; decode KV when `NUM_HEAD_SPLITS == 1`) and `NOTALLOC_CLEAN` on write-once outputs. Overlap independent async work (e.g. epilogue + comm) via resumable state structs + bounded `advance_*()` step functions rather than blocking barriers.

## 4. Memory, buffer & fractal layouts

- **L1 (`512 KiB`) dual-bank split:** Bank 0 = `[0, 256 KiB)`, Bank 1 = `[256 KiB, 512 KiB)`. Split Ping/Pong or AIV0/AIV1 halves across the two banks (`l1_offset = 256 KiB * half_id`) so MTE2 writes and MTE1 reads never collide.
- **Bit-exact `UB_ADDR[17:0]` & the `256 B` SIMD/SIMT reversal:**
  `UB_ADDR[17:0] = { BANK_DEPTH[8:0], BANK[0], BG[2:0], SUBBANK[1:0], BYTE[2:0] }` (8 bank groups × 2 banks = 16 banks; 2 SIMD reads to different banks in the same group do NOT conflict; W+W in same group conflicts).
  - **SIMT half-warp (`16 × 8 B = 128 B` period):** `stride 0/4/8 B = 48 ns` (1-way) → `16 B = 51 ns` (2-way) → `32 B = 57 ns` (4-way) → `64 B = 77 ns` (8-way) → **`128 / 256 / 512 B = 115.6 ns` (16-way MAX!)**. Adding `+256 B` flips `BANK[0]` (SIMD safe) yet hits **worst-case 16-way SIMT serialization**! Legacy 910B `0x10000` (64 KiB) hits the **same bank** on 950.
  - **UB bank-conflict elimination:** Pad NZ UB buffers by **`+1` row** (`rows + 1` or `rows | 1`, stripped by `src_pad_32b = 1` in `asc_copy_ub2l1`); pad UB transpose stride by `+32 B`; use odd SIMT chunk stride (`| 1u`) and XOR-swizzled SIMT histograms (`tid ^ warp_id`).
- **GM stride hash collapse (`PA[10]`):** Cold HBM peaks at **`stride = 1024 B`** (`1,736 GB/s`), drops **`-38%` at `4 KiB`**, and collapses **`2.6×` (HBM) / `4.1×` (Warm L2)** at `1 MiB`! Pad power-of-2 row strides (`4 KiB`, `512 KiB`, `1 MiB`) by `+512 B` or `+1024 B`.
- **Fixpipe alignment cliffs:** Direct `L0C → GM` Fixpipe is fastest on **512 B-aligned rows** (`(mad_n * elem_bytes) % 512 == 0`); unaligned rows with `block_m ≥ 128` are faster via `L0C → UB (DUAL_DST_SPLIT_M) → MTE3 GM`. Align large Fixpipe stores to **128 B L2 sectors** (split edge first if `dst % 128 == 64`).
- **Fractal L0A/L0B rules (`DAV_3510`):** L0A is **NZ** (changed from 910B `ZZ`); `LoadDataWithTranspose` is **L1→L0B only** (`m_step` even for 8-bit/4-bit). In `L1 → L0B`: `QK^T` uses `asc_copy_l12l0b` (no transpose), `SV` uses `asc_copy_l12l0b_transpose`.
- **SIMT RF tiers & wave cliff (`128 KiB` RF, 4 warp schedulers/AIV):**
  - Max registers/thread: **`1025–2048t` → `≤16 regs`** (`24-reg × 2048t` hangs!), `513–1024t` → `≤32 regs`, `257–512t` → `≤64 regs`, `≤256t` → `≤127 regs`.
  - **Wave quantization cliff:** `1024t (32w)` peaks; **`1056t (33w)` drops `-21%`**! Always launch multiples of `256/512/1024` threads (`LAUNCH_BOUND(N)` must match `Dim3(N)`). Beware **128 B DCache sector amplification** (`64×` on BF16 random GM reads).

## 5. Compiler pitfalls & CPU-only static audit gate

- **Bisheng quirks (`cases.md` Case 10–11 & `reference/intrinsics.md`):**
  - **Implicit SIMD VF fusion (`__no_simd_vf_fusion__`):** `bisheng` silently fuses consecutive `__simd_vf__` calls into one `.vector.thread` across `PIPE_V -> PIPE_S` barriers, causing scalar UB reads between VFs to race with vector stores! Annotate with `__no_simd_vf_fusion__` or keep inter-VF state purely in vector UB + `asc_mem_bar(VST_VLD)`.
  - **`asc_copy_gm2l1_nd2nz` byte stride:** `src_d_value` is in **bytes** (`D * sizeof(T)`), while `d_value` is in **elements** (`D`); wrong units silently scramble rows.
  - **Unimplemented / broken device ops:** `asc_deintlv_even` has no CANN 9.3 backend implementation (use `asc_deintlv` + `asc_float2bfloat16_rn/_rn_v2` + `asc_or`); legacy `asc_copy` compiles cleanly but fails at `ld.lld` link time on `dav-3510` (use 5-arg RegBase `asc_storealign(dst, src, block_stride_32b, repeat_stride_32b, mask)`); never `#include <cmath>`, never call scalar `expf()`, and avoid device scalar FP32 `>`/`<` under `-Ofast` (`Cannot select: setcc f32 ... setgt` — keep FP32 math in `__simd_vf__` or IEEE-754 `uint32_t` bit checks). Always pass `-xnone` immediately after `-xasc kernel.asc` before static archives!
  - **Other quirks:** `__simd_callee__` and CANN 9.2 SIMT lambdas crash the compiler (use macros); incomplete masked-row unrolling miscompiles (`unroll_count(N % (VL*U) == 0 ? U : 1)`); nested array FMA accumulators can drop middle FMAs (use named scalars `y0, y1`); guard `index_copy_len > 0` against 0-byte MTE2 bursts; in `-xasc` combined builds, put `static constexpr CastTrait` inside `__aicore__` functions; `UpdateMask<T>(rem)` mutates `rem` by reference.
- **CPU-only verification before spending NPU time (`tools/README.md`):**
  ```bash
  python3 tools/asc950_audit.py kernel.sass kernel.cpp --strict
  python3 tools/sasscmp_ascend.py base.sass new.sass
  ```
  Pass gate: zero `LEGACY_UB2GM_ZERO_BYTE_TRAP`, zero `FIXPIPE_NZ2ND_WITHOUT_ND_PARA`, zero `READ_GM_BYPASS_DCACHE_LOCKUP`, AIC `≤32 KiB` / AIV `≤16 KiB` / VF `≤8 KiB` I-Cache, no hardcoded 32-core launch assumption without SKU query, `DUAL_DST` on 1C:2V Fixpipe, SIMT RF tier & wave quantization respected, `NOTALLOC_KEEP` on streaming loads, and `≥512 B` scalar GM stride.
