# Ascend 950 (`dav-3510`, CANN 9.3) 1C:2V C-API Quickstart & Parameter-Unit Reference

Verified against CANN `9.3.0-beta.1` headers (`aarch64-linux/asc/include/c_api/asc_simd.h`) and live `Ascend950DT_9582` silicon smoke tests.

> **Version-drift rule:** C-API overloads and deprecation tags change across CANN minor releases. Do **not** guess or memorize function prototypes — query the installed headers on your machine directly with:
> ```bash
> python3 ../tools/query_capi.py asc_copy_l0c2ub asc_copy_gm2l1_nd2nz asc_reduce_max --type bfloat16_t
> ```
> Use this sheet for what headers do **not** tell you cleanly: build/link command flags, parameter unit traps (bytes vs elements vs 32B blocks vs fractals), `DUAL_DST_SPLIT_M` offset conventions, `-Ofast` compiler hazards, and a live-verified minimal 1C:2V skeleton.

## 1. Headers & Minimal `bisheng -xasc` Shared-Library Build

- **Pure C-API `.asc` (recommended — avoids `<kernel_operator.h>` & GCC 13 `stl_pair.h` clashes):**
  ```cpp
  #include <cstdint>
  #include <type_traits>
  #include <acl/acl.h>
  #include <c_api/asc_simd.h>
  // Never #include <cmath> in device .asc under -std=c++20 (no device expf(); clashes with GCC 13).
  ```
- **When `<kernel_operator.h>` is also included** (e.g. for `AscendC::CrossCoreSetFlag<4, PIPE>`), prepend GCC 11 libstdc++ headers:
  `-isystem /usr/include/c++/11 -isystem /usr/include/aarch64-linux-gnu/c++/11 -isystem /usr/include/c++/11/backward`.
- **Compile `.asc -> $TMPDIR/libk_<hash>.so` (always build into `$TMPDIR`, never `solution/`):**
  **CRITICAL:** Put **`-xnone`** immediately after `-xasc kernel.asc` so `bisheng` does NOT parse `libascendc_runtime.a` as `.asc` source!
  ```bash
  bisheng -shared -fPIC -Ofast -std=c++20 --npu-arch=dav-3510 \
    -isystem /usr/include/c++/11 \
    -isystem /usr/include/aarch64-linux-gnu/c++/11 \
    -isystem /usr/include/c++/11/backward \
    -isystem "$ASCEND_HOME_PATH/aarch64-linux/include" \
    -isystem "$ASCEND_HOME_PATH/aarch64-linux/asc/include" \
    -mllvm -enable-hiipu-vf-loop-unroll \
    -mllvm -cce-aicore-dcpreload-args=false \
    --cce-disable-vf-stack-reserved-ubuf \
    --cce-res-usage \
    -Wno-unneeded-internal-declaration -Wno-deprecated-declarations \
    -xasc kernel.asc -xnone \
    -L"$ASCEND_HOME_PATH/aarch64-linux/lib64" \
    -Wl,--whole-archive "$ASCEND_HOME_PATH/aarch64-linux/lib64/libascendc_runtime.a" -Wl,--no-whole-archive \
    -lascendcl -o "$TMPDIR/libk.so"
  ```
- **Invoke from Python (`ctypes`)**: pass `int(torch.npu.current_stream(dev).npu_stream)` as `void* stream_ptr`, cast to `aclrtStream`, cast host buffer pointers with plain `static_cast<bfloat16_t*>(ptr)` / `(bfloat16_t*)ptr` (do **not** use `reinterpret_cast<__gm__ T*>(ptr)` — Clang rejects address-space `reinterpret_cast`!), and launch `my_kernel<<<grid, nullptr, stream>>>(...)` where `grid = min(num_work_items, props.cube_core_num)` (never hardcode `32`).

## 2. 1C:2V Execution, Sync & Hardware Buffer Mutexes

```cpp
__global__ __mix__(1, 2) void my_kernel(...) {
    const int32_t blk = static_cast<int32_t>(block_idx); // or get_block_idx()
    if ASC_IS_AIC { /* 1 Cube core per block */ }
    if ASC_IS_AIV {
        const int32_t sub = static_cast<int32_t>(asc_get_sub_block_id()); // 0 or 1
        asc_set_gm2ub_loop_size(1ul, 1ul);
        asc_set_ub2gm_loop_size(1ul, 1ul);
        /* 2 Vector cores per block */
    }
}
```

- **Intra-core pipe sync (8 event IDs `EVENT_ID0..EVENT_ID7`):**
  `asc_sync_notify(PIPE_A, PIPE_B, EVENT_ID0); asc_sync_wait(PIPE_A, PIPE_B, EVENT_ID0);` (or `set_flag` / `wait_flag`).
  Use explicit `PIPE_V <-> PIPE_S` and `PIPE_MTE2 <-> PIPE_S` flags (`asc_sync_pipe(PIPE_V)` does NOT stall `PIPE_S`!).
- **32 hardware buffer mutexes (`0..31`, independent of event IDs):**
  `get_buf(PIPE, buf_id, false); ... rls_buf(PIPE, buf_id, false);` (or `asc_lock` / `asc_unlock`).
- **Mode-4 intra-block sync (`AIC <-> AIV0/AIV1`):**
  - `asc_sync_intra_arrive(PIPE, fid)` / `asc_sync_intra_wait(PIPE, fid)` (or `AscendC::CrossCoreSetFlag<4, PIPE>(fid)` / `CrossCoreWaitFlag<4, PIPE>(fid)`).
  - **Asymmetric `+16` rule:** AIC signals/waits `fid` for AIV0 and `fid + 16` for AIV1; both AIV0 and AIV1 always use `fid` (`0..15`).
  - **PIPE-strict on `dav-3510`:** AIV must use `PIPE_V`/`PIPE_MTE2`/`PIPE_MTE3`/`PIPE_S`; AIC must use `PIPE_MTE1`/`PIPE_MTE2`/`PIPE_M`/`PIPE_FIX`/`PIPE_S`.
- **Scalar UB DCache (BOTH read & write coherence!):**
  - Call `asc_set_ctrl(1ull << 49);` once on AIV to cache scalar reads from UB.
  - **Vector/MTE2 writes → Scalar reads:** call `asc_dcci_entire_ub();` or `asc_ub_dcci_single(ptr);` after `PIPE_V/MTE2 -> PIPE_S` wait before reading UB from scalar.
  - **Scalar writes → Vector VF reads:** ALSO requires `asc_dcci_entire_ub();` (plus `PIPE_S -> PIPE_V` wait) so dirty scalar cache lines flush back to UB before `asc_load` reads them! Better: compute masks/metadata inside `__simd_vf__` so scalar code never writes UB at all.

## 3. Data Movement & Cube Intrinsics (Verbatim CANN 9.3 `<c_api/asc_simd.h>` Signatures)

### AIC / AIV One-Time Setup
```cpp
// AIC:
asc_set_gm2l1_nz_para(uint64_t(1) | (uint64_t(1) << 16) | (uint64_t(M_rows) << 32));
asc_set_l0c_copy_nz_para(1u, 0u, 0u);  // CANN 9.3 non-deprecated (required before enable_nz2nd=true!)
asc_set_l3d_rpt_b(1 << 16);
// AIV:
asc_set_gm2ub_loop_size(1ul, 1ul);
asc_set_ub2gm_loop_size(1ul, 1ul);
```

### GM ↔ L1 / UB and UB → L1
| Intrinsic | Exact Signature & Critical Parameter Units |
|---|---|
| **`asc_copy_gm2l1_nd2nz`** | `(dst_l1, src_gm, uint64_t src_d_bytes, asc_load_l2_cache_mode::..., uint16_t n_rows, uint32_t d_elems, uint64_t src_nd_matrix_stride, bool enable_small_c0)` — uses `asc_set_gm2l1_nz_para(...)`. **TRAP:** `src_d_bytes` is row stride in **BYTES** (`D * sizeof(T)`), while `d_elems` is row width in **ELEMENTS** (`D`)! Output layout in L1 is `[D/16, M_rows, 16]` NZ (BF16/FP16). *(There is also a 10-arg self-contained overload `(dst, src, nd_num, n, d, src_mat_stride, src_d_elems, dst_c0_stride, dst_n_stride, dst_mat_stride)`.)* |
| **`asc_copy_gm2ub_align`** | `(dst_ub, src_gm, uint32_t n_burst, uint32_t len_bytes, 0, 0, false, asc_load_l2_cache_mode::..., uint64_t src_stride_bytes, uint32_t dst_stride_bytes)` — `n_burst=1` for single row (`strides=0`); `n_burst=2` for `gather2` (`src_stride_bytes = byte_addr(hi) - byte_addr(lo) >= 0`, `dst_stride_bytes = token_bytes`); `n_burst=0` skips invalid loads safely. |
| **`asc_copy_ub2gm_align`** | `(dst_gm, src_ub, uint32_t n_burst, uint32_t len_bytes, asc_store_l2_cache_mode::..., uint64_t dst_stride_bytes, uint32_t src_stride_bytes)` — **7-arg overload ONLY** (legacy `asc_copy_ub2gm` silently writes 0 bytes!). Strides are in **BYTES**. |
| **`asc_copy_ub2l1`** | `(dst_l1, src_ub, uint16_t n_burst, uint16_t burst_len_32b, uint16_t src_gap_32b, uint16_t dst_gap_32b)` (or 3-arg `(dst_l1, src_ub, uint32_t size_bytes)`). In the 6-arg overload, `burst_len_32b`, `src_gap_32b`, `dst_gap_32b` are ALL in **32-byte blocks** (`rows * 16 * sizeof(bf16) / 32 == rows`). With `+1`-row UB bank-conflict padding (`rows+1` stride), pass `src_gap_32b = 1`. |

### L1 → L0A / L0B, Cube `asc_mmad`, and Direct Fixpipe `L0C → UB`
| Intrinsic | Exact Signature & Critical Parameter Units |
|---|---|
| **`asc_copy_l12l0a`** | `(dst_l0a, src_l1, m_start_frac, k_start_frac, m_fracs, k_fracs, src_m_stride_frac, dst_m_stride_frac)` — all counts/strides in **16-element fractals** (`FRAC=16` for BF16/FP16). |
| **`asc_copy_l12l0b`** | `(dst_l0b, src_l1, n_start_frac, k_start_frac, n_fracs, k_fracs, src_n_stride_frac, dst_n_stride_frac)` — **no transpose**; use for `Q @ K^T` when `K` is `[N, K]` NZ in L1. Split `N` across LO/HI banks: HI writes to `l0b + N_half * FRAC`, `src_stride = N_half/16`, `dst_stride = N/16`. |
| **`asc_copy_l12l0b_transpose`** | `(dst_l0b, src_l1, k_start_frac, n_start_frac, k_fracs, n_fracs, src_k_stride_frac, dst_n_stride_frac)` — **transposes 16×16 fractals**; use for `S @ V` when `V` is `[K, N]` NZ in L1. Split `K` across LO/HI banks: HI writes to `l0b + K_half * N_tile`, `src_stride = K_half/16`, `dst_stride = N_tile/16`. |
| **`asc_mmad`** | `(dst_l0c, src_l0a, src_l0b, M, K, N, asc_unit_flag_mode::DISABLE\|ENABLE_KEEP\|ENABLE_UPDATE, /*disable_gemv=*/true, /*cmatrix_source=*/false, /*cmatrix_init_val=*/bool)` — call `asc_set_mmad_direction_m()` for M-major (`QK^T`) or `asc_set_mmad_direction_n()` for N-major (`SV`). `cmatrix_init_val=true` clears L0C on first K-tile, `false` accumulates. |
| **`asc_copy_l0c2ub`** | **15-arg CANN 9.3 C-API:** `(dst_ub, src_l0c, uint16_t n_size, uint16_t m_size, uint32_t dst_stride_elems, uint16_t src_stride_rows, int8_t sub_blockid, asc_dual_dst_mode::DUAL_DST_SPLIT_M\|DUAL_DST_SPLIT_N\|DUAL_DST_DISABLE, asc_unit_flag_mode::..., QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, bool enable_nz2nd, false, false)` — Note `asc_quant_mode` aliases `QuantMode_t` (member is `QuantMode_t::NoQuant`, NOT `NO_QUANT`). **Verified on live silicon:** pass the **exact unhalved** local `dst_ub` byte offset under `DUAL_DST_SPLIT_M` (`[0, M/2)`→AIV0, `[M/2, M)`→AIV1 at the identical `dst_ub` address; `>> 1` halving applies ONLY to the high-level `AscendC::Fixpipe` template, NOT raw `asc_copy_l0c2ub`!). When `enable_nz2nd=true`, `asc_set_l0c_copy_nz_para(1u, 0u, 0u)` is mandatory (`dst_stride_elems = n_size` for `SPLIT_M`, `n_size / 2` for `SPLIT_N`). |

## 4. SIMD VF (`__simd_vf__`) Rules & Compiler Traps (`dav-3510`)

- **Vector width & types (`<c_api/asc_simd.h>`):** `256 B` (`64 × float/int32/uint32` or `128 × bfloat16_t/uint16`). Exact type names: **`vector_float`** (not `vector_float_t`!), `vector_half`, `vector_bfloat16_t`, `vector_uint16_t`, `vector_int32_t`, `vector_uint32_t`, `vector_bool`. Keep each VF `≤ 8 KiB` (`#pragma unroll 1` emits `VLOOP`).
- **Predicates (8 regs) & loads/broadcasts/arith/reductions/select:**
  - `auto m32 = asc_create_mask_b32(PAT_ALL);` / `auto m16 = asc_create_mask_b16(PAT_ALL);` (also `PAT_VL8`, `PAT_VL16`, `PAT_VL32`, `PAT_VL64`).
  - `vector_float v = asc_load(ptr);` (1-arg return or 2-arg `asc_load(v, ptr)` — no mask arg).
  - `vector_float vs = asc_duplicate_scalar(scalar_f32);`, `vector_float v_idx = asc_arange(0.0f);`
  - Return-value arithmetic & comparisons (3-arg): `asc_mul(v0, v1, m32)`, `asc_mul_scalar(v0, s, m32)`, `asc_add`, `asc_sub`, `asc_max`, `asc_exp_sub(v0, vmax, m32)`, `asc_lt_scalar(v, s, m32)`, `asc_gt_scalar(v, s, m32)`, `asc_and(b0, b1, m32)`.
  - Reductions & select: `vector_float rmax = asc_duplicate(asc_reduce_max(v, m32), m32);`, `vector_float rsum = asc_duplicate(asc_reduce_sum(v, m32), m32);`, `vector_float out = asc_select(v_true, v_false, b_mask);`.
- **CRITICAL — Implicit VF Fusion (`__no_simd_vf_fusion__`):**
  `bisheng` automatically fuses consecutive `__simd_vf__` calls into one `.vector.thread` function, **bypassing `PIPE_V -> PIPE_S` sync barriers placed between them**! If scalar code reads UB values written by VF1 before calling VF2, either annotate both VFs with `__no_simd_vf_fusion__` OR pass the state through vector UB with `asc_mem_bar(VST_VLD)` inside one VF (zero scalar UB reads between VFs).
- **Intra-VF UB load-after-store:** Always insert `asc_mem_bar(VST_VLD);` if the same VF stores to UB and loads back from that UB address.
- **FP32→BF16 2-row pack (never call `asc_deintlv_even` — unimplemented in CANN 9.3!):**
  **TRAP (`VCVTFF.f322bf16` in-place merge under `-Ofast`):** `asc_float2bfloat16_rn` and `_rn_v2` write only their even/odd 16-bit half-lanes and may leave untouched half-lanes containing stale register bits under `-Ofast`! Always mask with `0x0000FFFFu` / `0xFFFF0000u` before `asc_or`:
  ```cpp
  vector_bfloat16_t b_even, b_odd;
  asc_float2bfloat16_rn(b_even, f_row0, m32);     // 3-arg void out-param, fills even 16-bit lanes
  asc_float2bfloat16_rn_v2(b_odd, f_row1, m32);   // 3-arg void out-param, fills odd 16-bit lanes
  vector_uint32_t u_even = asc_and((vector_uint32_t&)b_even, asc_duplicate_scalar(0x0000FFFFu), m32);
  vector_uint32_t u_odd  = asc_and((vector_uint32_t&)b_odd,  asc_duplicate_scalar(0xFFFF0000u), m32);
  vector_uint32_t b_intlv = asc_or(u_even, u_odd, m32);
  // Two 64-elem halves -> two full 128-BF16 rows via asc_deintlv(row0_128, row1_128, (vector_bfloat16_t&)intlv_lo, (vector_bfloat16_t&)intlv_hi).
  ```
- **ND→NZ scatter in UB (NEVER call `asc_copy` — fails at `ld.lld` link time on `dav-3510`!):**
  Use the clean **5-arg RegBase `asc_storealign`**:
  ```cpp
  // block_stride_32b & repeat_stride_32b are in 32-byte blocks (16 BF16 elements = 1 block):
  // e.g., scatter 8 x 16-BF16 chunks of a 128-BF16 row into NZ columns spaced by (rows_padded) blocks:
  asc_storealign(dst_nz_ptr, row_bf16_vec, /*block_stride_32b=*/rows_padded, /*repeat_stride_32b=*/1u, m16);
  ```
  (3-arg `asc_storealign(dst, vec, m16)` stores contiguously; avoid `asc_storealign_postupdate` due to pass-by-ref bug.)
- **CRITICAL — No Device Scalar FP32 Comparisons Under `-Ofast`:**
  Writing scalar `float a > b` or `expf()` in AIC/AIV device code under `-Ofast` triggers LLVM backend failure `Cannot select: setcc f32 ... setgt` (or missing `expf`). Perform all FP32 math/comparisons inside `__simd_vf__` (or inspect `±inf`/`NaN` via `uint32_t` IEEE-754 bit patterns on scalar).

## 5. Live-Verified Minimal 1C:2V `L0C → UB (DUAL_DST_SPLIT_M)` + SIMD VF Skeleton

Compiled and verified on live `Ascend950DT_9582` (`CANN 9.3.0-beta.1`, zero warnings on device, `0 B` VF stack spill, verified non-zero `ub_off_bytes = 16384`):

```cpp
#include <cstdint>
#include <type_traits>
#include <acl/acl.h>
#include <c_api/asc_simd.h>

__simd_vf__ __no_simd_vf_fusion__ void vf_scale_and_pack(
    __ubuf__ bfloat16_t* dst_bf16, __ubuf__ float* src_f32, float scale)
{
    auto m32 = asc_create_mask_b32(PAT_ALL);
    auto m16 = asc_create_mask_b16(PAT_ALL);
    vector_float v0 = asc_mul(asc_load(src_f32), asc_duplicate_scalar(scale), m32);
    vector_float v1 = asc_mul(asc_load(src_f32 + 64), asc_duplicate_scalar(scale), m32);
    vector_bfloat16_t b_even, b_odd, r0, r1;
    asc_float2bfloat16_rn(b_even, v0, m32);
    asc_float2bfloat16_rn_v2(b_odd, v1, m32);
    vector_uint32_t u_even = asc_and((vector_uint32_t&)b_even, asc_duplicate_scalar(0x0000FFFFu), m32);
    vector_uint32_t u_odd  = asc_and((vector_uint32_t&)b_odd,  asc_duplicate_scalar(0xFFFF0000u), m32);
    vector_uint32_t b_intlv = asc_or(u_even, u_odd, m32);
    asc_deintlv(r0, r1, (vector_bfloat16_t&)b_intlv, (vector_bfloat16_t&)b_intlv);
    asc_storealign(dst_bf16, r0, /*block_stride_32b=*/1u, /*repeat_stride_32b=*/1u, m16);
}

__global__ __mix__(1, 2) void minimal_1c2v_matmul_vec(
    __gm__ bfloat16_t* gm_a, __gm__ bfloat16_t* gm_b, __gm__ float* gm_out, uint32_t ub_off_bytes)
{
    if ASC_IS_AIC {
        __cbuf__ bfloat16_t* l1_a = (__cbuf__ bfloat16_t*)0;
        __cbuf__ bfloat16_t* l1_b = (__cbuf__ bfloat16_t*)(16 * 1024);
        __ca__ bfloat16_t* l0a = (__ca__ bfloat16_t*)0;
        __cb__ bfloat16_t* l0b = (__cb__ bfloat16_t*)0;
        __cc__ float* l0c = (__cc__ float*)0;
        asc_set_gm2l1_nz_para(uint64_t(1) | (uint64_t(1) << 16) | (uint64_t(32) << 32));
        asc_copy_gm2l1_nd2nz(l1_a, gm_a, 64u * sizeof(bfloat16_t), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 32u, 64u, 0u, false);
        asc_set_gm2l1_nz_para(uint64_t(1) | (uint64_t(1) << 16) | (uint64_t(64) << 32));
        asc_copy_gm2l1_nd2nz(l1_b, gm_b, 64u * sizeof(bfloat16_t), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 64u, 64u, 0u, false);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        asc_copy_l12l0a(l0a, l1_a, 0, 0, 2, 4, 2, 2);
        asc_copy_l12l0b(l0b, l1_b, 0, 0, 4, 4, 4, 4);
        asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0); asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
        asc_set_mmad_direction_m();
        asc_mmad(l0c, l0a, l0b, 32, 64, 64, asc_unit_flag_mode::DISABLE, true, false, true);
        asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0); asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_set_l0c_copy_nz_para(1u, 0u, 0u);
        asc_copy_l0c2ub((__ubuf__ float*)((uint64_t)ub_off_bytes), l0c, 64, 32, 64, 32, 0,
            asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::DISABLE,
            QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
        asc_sync_intra_arrive(PIPE_FIX, 0); asc_sync_intra_arrive(PIPE_FIX, 16);
    }
    if ASC_IS_AIV {
        const int32_t sub = static_cast<int32_t>(asc_get_sub_block_id());
        asc_set_gm2ub_loop_size(1ul, 1ul); asc_set_ub2gm_loop_size(1ul, 1ul);
        asc_sync_intra_wait(PIPE_MTE3, 0); // or PIPE_V before VF reads ub_in
        __ubuf__ float* ub_in = (__ubuf__ float*)((uint64_t)ub_off_bytes); // exact same offset on AIV0 & AIV1!
        asc_copy_ub2gm_align(gm_out + sub * 16 * 64, ub_in, 1u, 16u * 64u * sizeof(float),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0u, 0u);
    }
}
```
