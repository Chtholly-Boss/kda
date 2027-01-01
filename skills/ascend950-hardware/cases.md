# Cases: empirical evidence, incidents, and ruled-out structures (Ascend 950 / `dav-3510`)

When to read: a rule, contract, or pitfall in `SKILL.md` needs its measurement setup, incident proof, or counterexample. Every entry here was verified on live silicon (`Ascend950DT_9582`, CANN `9.3.0-beta.1`, or `950PR_957c`/`9589`, CANN `9.2`), or proven in `FlashMLA` / `DeepGEMM-Ascend` production builds.

## 1. Hardcoded core-count SKU breakage & orthogonal SKU axes (multi-SKU hazard)
- **Full CANN `platform_config/Ascend950*.ini` orthogonal matrix (core tier × memory/L2/BW tier):**
  - **DT 28 AIC / 56 AIV (`1,650 MHz`):** `9571` (144G / 128M L2 / `ddr_rate` 80), `9572` (96G / 128M / 80), `9573` (126G / 112M / 70), `9574` (84G / 112M / 70), `9575` (96G / 128M / 61), `9576` (64G / 128M / 61), `9577` (84G / 112M / 54), `9578` (56G / 112M / 54).
  - **DT 32 AIC / 64 AIV (`1,650 MHz`):** `9581` (144G / 128M / 80), `9582` (96G / 128M / 80 — *calibrated on `ascend-node-05-21`*), `9583` (126G / 112M / 70), `9584` (84G / 112M / 70), `9585` (96G / 128M / 61), `9586` (64G / 128M / 61), `9587` (84G / 112M / 54), `9588` (56G / 112M / 54).
  - **DT 36 AIC / 72 AIV (`1,800 MHz`):** `9591`/`95A1` (144G / 128M / 80), `9592`/`95A2` (96G / 128M / 80), `9595` (96G / 128M / 61), `9596` (64G / 128M / 61).
  - **PR 28 / 32 / 36 (`1.4–1.6 TB/s`, `ddr_rate` 23–31):** `9579/7b/7c/7d` (28C: 128/112/84/96G, rates 31/27/27/23), `9589/8b` (32C: 128/112G, rates 31/27), `9599` (36C @ `1,800 MHz`: 128G, rate 31).
- **Disambiguation:** Both `144 GiB` and `96 GiB` exist in **all three** core tiers (`28 / 32 / 36` AIC) — never infer core count from HBM capacity or matmul throughput. Key config queries by full `SoC_version` (e.g. `Ascend950DT_9582`), not `Short_SoC_version` (all return `Ascend950`), and do not treat `ddr_rate` as bytes/sec.
- **Incident:** Production kernels that bake `static constexpr uint32_t GRID_SHAPE = 32` and assert `num_sm == 32` (as in `FlashMLA` `config.h` and `DeepGEMM-Ascend` MegaMoE/MegaMHC) abort immediately on 28-core and 36-core SKUs. Always query `torch.npu.get_device_properties(0)` (`cube_core_num`, `vector_core_num`, `L2_cache_size`, `total_memory`) or `PlatformAscendC::GetCoreNumAic()` at runtime.

## 2. I-Cache split (`32 KiB` AIC / `16 KiB` AIV / `8 KiB` SIMD VF)
- **Measurement (`r2_p1` Part A on `Ascend950DT_9582`):** Swept unrolled ALU blocks across AIC and AIV:
  - AIC remained flat at `38.84 ns/blk` up to 32 blocks (`~32 KiB`).
  - AIV jumped **`+40.4%`** (`38.9 → 54.61 ns/blk`) past **`16 KiB`**.
- **Production confirmation (`FlashMLA`):** SIMD VF I-Cache is **`8 KiB`**. Using `#pragma unroll 1` (hardware `VLOOP`), fusing AIV main + drain loops into a single `while(true)`, and calling `asc_icache_preload(pc, 8 /*AIV*/ | 16 /*AIC*/)` prevented I-Cache thrashing.

## 3. 1C:2V shared `165 GB/s` BIU read port vs full-duplex direct rings
- **Measurement (`r2_p3` Part C & `r2_p5` on `Ascend950DT_9582`):**
  - Solo `AIC MTE2 (GM→L1)` = `164.5 GB/s`; solo `AIV0 MTE2 (GM→UB)` = `164.6 GB/s`.
  - Running `AIC + AIV0 + AIV1` `MTE2` concurrently delivered **`165.0 GB/s` aggregate** (`AIC` slowed **`2.991×`** to `476.7 µs`, `AIV0/1` slowed `2.49×` to `397.1 µs` — proving a single shared BIU read port where AIV takes priority over AIC).
  - By contrast, `AIV MTE2 + MTE3` overlapped at **`0.995×`** (`327.8 GB/s`), `AIC MTE2 + MTE1` at **`0.998×`** (`417 GB/s`), `AIC Fixpipe L0C→UB + AIV UB→L1` at **`1.000×`** (`418.2 GB/s`), and `MMAD + MTE1(pong) + Fixpipe(pong)` at **`1.0015×`**.
  - `Fixpipe L0C→UB` with `DUAL_DST_SPLIT_N` reached **`406.4 GB/s` (`256 B/c`, `1.963×`)** vs `SINGLE` **`207–210 GB/s` (`128 B/c`)**.
- **Ruled-out structure (1C:1V sparse attention):** `FlashMLA` proved 1C:1V cannot saturate Cube on sparse attention because (a) 1 AIV caps in-flight MTE2 at 16 reqs (32 tokens even with `gather2`), (b) 1 AIV cannot keep up with FP8/FP4 KV dequant, and (c) 128 B/c single-AIV Fixpipe forces `B_TOPK ≥ 96`, blowing UB budget.

## 4. Silent 0-byte C-API traps caught via `msobjdump --sass` and tail-byte checksums
- **Incident 1 (legacy `asc_copy_ub2gm`):** On `dav-3510` CANN 9.3, both 3-arg (`size=65536` overflows 16-bit `burst_len` to `0`) and 6-arg `asc_copy_ub2gm()` compiled cleanly with zero warnings, ran in normal cycles, and **wrote 0 bytes (`tail_byte = 0x00`)**. Switching to 7-arg `asc_copy_ub2gm_align(..., asc_store_l2_cache_mode::...)` verified non-zero `tail_byte = 0x5A` at `3,791.5 GB/s` (`r2_p5`).
- **Incident 2 (`enable_nz2nd = true` without `asc_set_nd_para`):** Calling `asc_copy_l0c2ub` / `asc_copy_l0c2gm` with `enable_nz2nd = true` without first configuring `ND_PARA` (`asc_set_nd_para` / `asc_set_l0c2gm_nz2nd`) silently executed a **4-cycle 0-byte NO-OP**. Setting `enable_nz2nd = false` (or setting `ND_PARA`) immediately restored full `207–406.4 GB/s` verified transfers.

## 5. Ruled-out sparse KV GM→L1 direct scatter (BIU non-coalescing)
- **Tried:** Issuing 32-byte strided `GM → L1` copies directly to perform on-the-fly ND→NZ during token-level sparse gather (`FlashMLA`).
- **Result:** Collapsed L2 bandwidth because the Ascend 950 BIU only coalesces transactions when **both source and destination are contiguous**.
- **Working design:** Contiguous `GM → UB` via `gather2` (`burst_count=2`, sorted positive stride) → SIMD VF ND2NZ in UB (with `+1` padded row = 33 rows to eliminate UB bank conflicts, `2 × 256 B` vector pairs) → `asc_copy_ub2l1` (`src_pad_32b = 1` strips the pad row).

## 6. Ruled-out in-L0C FlashAttention rescale & GM split-K
- **In-L0C rescale dead end:** L0C cannot scale in place. Pulling `64×512` FP32 `O` to UB, rescaling, and multiplying by an identity matrix back into L0C requires disabling HF32 (dropping Cube FP32 rate to 256 FMA/cyc → **8,192 wasted cycles**). Keeping `O` in UB and skipping rescales via `ss_buf` (`RESCALE_THRESHOLD = 6`) avoids this entirely.
- **L0C→UB visibility hazard (`950PR_957c`):** `CrossCoreSetFlag<4, PIPE_FIX>` / `WaitFlag` alone intermittently read empty UB across repeated runs of the same binary; check bidirectional sync or `SyncAll<false>` / `asc_ub_dcci_single` when scalar reads follow vector/Fixpipe writes.

## 7. UB bank geometry (`256 B` reversal) & SIMT register / wave cliffs
- **Measurement (`r2_p3` Part A & `r2_p4` A/B):**
  - SIMT half-warp UB stride sweep: `0/4/8 B = 48 ns` → `16 B = 51 ns` → `32 B = 57 ns` → `64 B = 77 ns` → `128 / 256 / 512 B = 115.6 ns` (exact 16-way max!). A `+256 B` offset flips `BANK[0]` (SIMD safe) while hitting worst-case 16-way SIMT serialization.
  - SIMT wave sweep: `1024t (32 warps)` peaked (`41.24 GFMA/s` low-reg; `91.09 GFMA/s` FMA); adding 1 warp (`1056t = 33 warps`) dropped **`-21%`** (`32.60 GFMA/s`).
  - SIMT 128 KiB RF cliff: a 24-register kernel **hung** at `2048t` while a 10-register kernel passed cleanly (`≤16 regs` cap for `1025–2048t`).

## 8. BF16 Cube Matmul irreducible precision floor & failed workarounds
- **Measurement (`cannbot-skills` A5 precision model):** Hardware `mmad(k=256)` silently splits into `2×128` below software (bitwise-identical output + identical cycles), setting an irreducible BF16 error floor of **`σ ≈ 2.6e-6 × sqrt(ceil(K / 128))`**.
- **Ruled out:** Split-K accumulation via GM (FP32 passes through HF32 19-bit mantissa, injecting `~6e-5` error — worse than baseline); `HF32_MODE_BIT` bit 46 (affects FP32 input conversion only, not BF16).

## 9. HBM stride hash collapse (`PA[10]`), R+W turnaround tax & small-shape anti-patterns
- **Stride sweep (`r2_p2` Part A):** Cold HBM peaked at `stride = 1024 B` (`1,736 GB/s`), dropped `-38%` at `4 KiB` (`1,080 GB/s`), and collapsed `2.6×` (HBM `668 GB/s`) / `4.1×` (Warm L2 `1,010 vs 4,128 GB/s`) at `1 MiB`.
- **R+W contention (`r2_p5` A + `cannbot-skills`):** Simultaneous HiZQ 2.0 Read+Write drops aggregate bandwidth `-15.6%` (`3,387 vs 4,014 GB/s`); `combined_gm_time ≈ max(R, W) + 0.3 * min(R, W)`.
- **Small-shape dead ends (`1–10 µs` on 950PR):** Single-core scalar loop regressed 201-elem ops from `2.6 µs → 13.9 µs`; 64B multi-core tiling replication (`GROUP=5`) regressed `-7%` across small tiers; adaptive core sizing (`ceil(elems/128)` capped at 1024t) won `+16%`.

## Case 10 · Bisheng 15 (Clang 15) + GCC 13 `libstdc++` `stl_pair.h` `-std=c++20` failure

- **Symptom:** Compiling Ascend C `.asc` kernels that include `<kernel_operator.h>` with `bisheng -std=c++20` on Ubuntu 22.04/24.04 containers carrying GCC 13 PPA fails inside `/usr/include/c++/13/bits/stl_pair.h:416` with `error: class member cannot be redeclared: operator=(const pair&)` because Bisheng's Clang 15 frontend rejects GCC 13's C++20 constrained `std::pair::operator=`.
- **Fix:** Either avoid `<kernel_operator.h>` in low-level `<c_api/asc_simd.h>` kernels, or prepend GCC 11 `libstdc++` headers (`-isystem /usr/include/c++/11 -isystem /usr/include/aarch64-linux-gnu/c++/11 -isystem /usr/include/c++/11/backward`) when compiling C++20 kernels with `bisheng`.

## Case 11 — `bisheng` implicit SIMD VF fusion, `gm2l1_nd2nz` byte-stride mismatch, `asc_deintlv_even`, and `-Ofast` scalar `setcc f32` crash (live CANN 9.3 blind-agent incidents)

- **Incident A (Implicit SIMD VF fusion across `PIPE_V -> PIPE_S`):** Calling two `__simd_vf__` functions back-to-back with `set_flag/wait_flag(PIPE_V, PIPE_S)` and scalar UB reads in between caused `bisheng` to fuse both VFs into a single `.vector.thread` symbol (`vf1._...vf2.vector.thread`), bypassing the scalar barrier and racing with UB stores (producing non-finite outputs).
  - **Fix:** Annotate VFs separated by scalar UB reads with `__no_simd_vf_fusion__`, or keep inter-VF state purely in vector UB with `asc_mem_bar(VST_VLD)` inside one VF. Check `asc950_audit.py` output for unexpected fused `.vector.thread` symbols.
- **Incident B (`asc_copy_gm2l1_nd2nz` `src_d_value` unit):** Passing `src_d_value = D` (elements) instead of `D * sizeof(T)` (bytes) compiled cleanly and silently scrambled every row after row 0 (`d_value` is elements, `src_d_value` is bytes; see `reference/intrinsics.md`).
- **Incident C (`asc_deintlv_even` unimplemented):** Declared in `reg_permute_sel.h` with internal linkage but lacks a CANN 9.3 backend lowering.
  - **Fix:** Use `asc_deintlv` + `asc_float2bfloat16_rn` / `asc_float2bfloat16_rn_v2` + `asc_or`.
- **Incident D (Scalar FP32 `>`/`<` under `-Ofast` and `<cmath>`):** Device scalar FP32 comparisons under `-Ofast` abort LLVM selection (`Cannot select: setcc f32 ... setgt`), and `<cmath>` / `expf()` is unavailable on device.
  - **Fix:** Keep all FP32 math/comparisons inside `__simd_vf__`, or inspect IEEE-754 `uint32_t` bit patterns on scalar.
- **Incident E (Missing `-xnone`, `asc_copy` link error, and raw `asc_copy_l0c2ub` `DUAL_DST_SPLIT_M` offset):**
  - Passing `-xasc kernel.asc` without `-xnone` before `-Wl,--whole-archive .../libascendc_runtime.a` makes `bisheng` parse the static archive as `.asc` source.
  - Calling `asc_copy` in `vector_datamove.h` compiles cleanly but fails at `ld.lld` link time on `dav-3510`; use 5-arg RegBase `asc_storealign(dst, src, block_stride_32b, repeat_stride_32b, mask)`.
  - Under raw C-API `asc_copy_l0c2ub(..., DUAL_DST_SPLIT_M, ...)`, live silicon verification at `ub_off_bytes = 16384` confirmed AIC must pass the **exact unhalved** `dst_ub` byte offset (identical on AIV0 and AIV1); halving (`>> 1`) applies only to high-level `AscendC::Fixpipe`.
  - Scalar writes to UB before a SIMD VF reads that UB require `asc_dcci_entire_ub()` + `PIPE_S -> PIPE_V` sync (or avoid scalar UB writes completely).
- **Incident F (`VCVTFF.f322bf16` dirty half-lanes under `-Ofast`):**
  - Under `-Ofast` on CANN 9.3, `asc_float2bfloat16_rn` and `asc_float2bfloat16_rn_v2` lower to in-place `VCVTFF.f322bf16`, leaving untouched 16-bit half-lanes holding stale register contents from live FP32 values and corrupting a subsequent `asc_or`.
  - **Fix:** Explicitly mask `u_even = asc_and((vector_uint32_t&)b_even, asc_duplicate_scalar(0x0000FFFFu), m32)` and `u_odd = asc_and((vector_uint32_t&)b_odd, asc_duplicate_scalar(0xFFFF0000u), m32)` before `asc_or` (verified on live `Ascend950DT_9582`).
