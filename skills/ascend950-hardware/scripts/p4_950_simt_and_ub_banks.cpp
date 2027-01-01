// p4_950_simt_and_ub_banks.cpp — Ascend 950DT (dav-3510) AIV Built-in SIMT Engine Verification:
//   1. Parameter-buffer ABI alignment verification (put 64-bit __gm__* BEFORE 32-bit __ubuf__*!)
//   2. 32-thread warp shuffle / ballot / asc_syncthreads() + UB 16-Bank Conflict Stride Probe
//   3. SIMT Thread-Count & Register-Tier Scaling (32..2048 threads/AIV across 4 warp schedulers & 128 KiB RF!)
//   4. Fixpipe L0C->UB (DUAL_DST_SPLIT_N) exact numerical check (testing c_matrix_init_val & L1->L0A/B)
#include <cstdio>
#include <cstdint>
#include "acl/acl.h"
#include "c_api/asc_simd.h"
#include "simt_api/asc_simt.h"

constexpr int STRIDE_I64 = 64;

// SIMT VF 0: Pure register + GM write smoke (verified err=0!)
__simt_vf__ void vf_simt_reg_only(__gm__ int64_t* out) {
    uint32_t tid = threadIdx.x;
    int32_t wsz = warpSize;
    int32_t val = (int32_t)tid;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += asc_shfl_down(val, offset, 32);
    }
    uint32_t mask = asc_ballot(tid < 16);
    if (tid == 0) {
        out[0] = (int64_t)wsz;
        out[1] = (int64_t)val;   // expect 496
        out[2] = (int64_t)mask;  // expect 0xFFFF
        out[3] = 0x51A73510LL;
    }
}

// SIMT VF 1: NOTE PARAMETER ORDER! 64-bit __gm__* FIRST, 32-bit __ubuf__* SECOND!
// (Fixes BiSheng 9.3-beta1 PUSH_PB ABI packing mismatch when 32-bit __ubuf__* precedes 64-bit __gm__*!)
__simt_vf__ void vf_simt_ub_init(__gm__ int64_t* out, __ubuf__ uint32_t* ub) {
    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 4096; i += 32) {
        ub[i] = i + 1;
    }
    asc_syncthreads();
    if (tid == 0) {
        out[0] = (int64_t)ub[0];
        out[1] = (int64_t)ub[31];
        out[2] = (int64_t)ub[2047];
    }
}

// SIMT VF 2: UB Bank-Conflict Stride Probe (all args 32-bit: __ubuf__*, __ubuf__*, int32, int32)
__simt_vf__ void vf_ub_bank_stride(__ubuf__ uint32_t* ub, __ubuf__ uint32_t* sink, int32_t stride, int32_t iters) {
    uint32_t tid = threadIdx.x;
    uint32_t base = (tid * (uint32_t)stride) & 2047u;
    uint32_t acc = tid;
    for (int32_t i = 0; i < iters; ++i) {
        uint32_t idx = (base + (acc & 1u)) & 2047u;
        acc += ub[idx];
        acc += ub[(idx + 32u * (uint32_t)stride) & 2047u];
        acc += ub[(idx + 64u * (uint32_t)stride) & 2047u];
        acc += ub[(idx + 96u * (uint32_t)stride) & 2047u];
    }
    sink[tid] = acc;
}

// SIMT VF 3: Thread-Count & Warp-Scheduler Scaling (64-bit __gm__* FIRST, int32 SECOND!)
__simt_vf__ void vf_simt_fma_scale(__gm__ float* gm_sink, int32_t iters) {
    uint32_t tid = threadIdx.x;
    float a0 = 1.0001f + tid * 1e-4f, a1 = 1.0002f, a2 = 1.0003f, a3 = 1.0004f;
    float a4 = 1.0005f, a5 = 1.0006f, a6 = 1.0007f, a7 = 1.0008f;
    float b = 0.99991f, c = 0.00013f;
    for (int32_t i = 0; i < iters; ++i) {
        a0 = a0 * b + c; a1 = a1 * b + c; a2 = a2 * b + c; a3 = a3 * b + c;
        a4 = a4 * b + c; a5 = a5 * b + c; a6 = a6 * b + c; a7 = a7 * b + c;
    }
    if (tid == 0) gm_sink[0] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

__global__ __mix__(1, 2) void k_simt_probe(int32_t mode, int32_t arg1, int32_t iters, __gm__ int64_t* out, __gm__ float* f_sink) {
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            __ubuf__ uint32_t* ub   = (__ubuf__ uint32_t*)(64 * 1024);
            __ubuf__ uint32_t* sink = (__ubuf__ uint32_t*)(96 * 1024);
            asc_sync_pipe(PIPE_ALL);
            if (mode == 0) {
                asc_vf_call<vf_simt_reg_only>(dim3(32, 1, 1), out);
                asc_sync_pipe(PIPE_ALL);
            } else if (mode == 1) {
                asc_vf_call<vf_simt_ub_init>(dim3(32, 1, 1), out, ub);
                asc_sync_pipe(PIPE_ALL);
            } else if (mode == 2) {
                asc_vf_call<vf_simt_ub_init>(dim3(32, 1, 1), out + STRIDE_I64, ub);
                asc_sync_pipe(PIPE_ALL);
                int64_t t0 = asc_get_system_cycle();
                asc_vf_call<vf_ub_bank_stride>(dim3(32, 1, 1), ub, sink, arg1, iters);
                asc_sync_pipe(PIPE_ALL);
                int64_t t1 = asc_get_system_cycle();
                out[0] = t1 - t0;
                asc_dcci_entire_out();
            } else if (mode == 3) {
                int64_t t0 = asc_get_system_cycle();
                asc_vf_call<vf_simt_fma_scale>(dim3((uint32_t)arg1, 1, 1), f_sink, iters);
                asc_sync_pipe(PIPE_ALL);
                int64_t t1 = asc_get_system_cycle();
                out[0] = t1 - t0;
                asc_dcci_entire_out();
            }
        }
    }
}

// Fixpipe L0C->UB Exact Numerical Verification (using asc_fill_l0a / asc_copy_gm2l1_nd2nz / explicit L0A+L0B!)
__global__ __mix__(1, 2) void k_fixpipe_exact_verify(
    __gm__ half* gm_a, __gm__ half* gm_b, __gm__ float* gm_from_l0c, __gm__ float* gm_from_ub0, __gm__ float* gm_from_ub1)
{
    if ASC_IS_AIC {
        if (block_idx == 0) {
            __cbuf__ half* l1_a = (__cbuf__ half*)0;
            __cbuf__ half* l1_b = (__cbuf__ half*)(16 * 1024);
            __ca__   half* l0a  = (__ca__   half*)0;
            __cb__   half* l0b  = (__cb__   half*)0;
            __cc__  float* l0c  = (__cc__  float*)0;

            // Use gm2l1_align with uint8_t byte count (same proven path as gm2ub_align!)
            asc_copy_gm2l1_align((__cbuf__ uint8_t*)l1_a, (__gm__ uint8_t*)gm_a, 1, 16 * 64 * 2, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
            asc_copy_gm2l1_align((__cbuf__ uint8_t*)l1_b, (__gm__ uint8_t*)gm_b, 1, 64 * 64 * 2, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
            asc_sync_pipe(PIPE_ALL);
            asc_copy_l12l0a(l0a, l1_a, 0, 0, 1, 4, 1, 1);
            asc_copy_l12l0b(l0b, l1_b, 0, 0, 4, 4, 4, 4);
            asc_sync_pipe(PIPE_ALL);
            // c_matrix_init_val = true (init C=0)
            asc_mmad(l0c, l0a, l0b, 16, 64, 64, asc_unit_flag_mode::DISABLE, false, false, true);
            asc_sync_pipe(PIPE_ALL);

            asc_copy_l0c2gm(
                gm_from_l0c, l0c, 64, 16, 64, 16,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE,
                false, true, false, false);
            asc_copy_l0c2ub(
                (__ubuf__ float*)0, l0c, 64, 16, 32, 16,
                0, asc_dual_dst_mode::DUAL_DST_SPLIT_N,
                asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE,
                false, true, false, false);
            asc_sync_pipe(PIPE_ALL);
            asc_sync_intra_arrive(PIPE_FIX, 0);
            asc_sync_intra_arrive(PIPE_FIX, 16);
        }
    }
    if ASC_IS_AIV {
        if (block_idx == 0) {
            int64_t sub = asc_get_sub_block_id();
            asc_sync_intra_wait(PIPE_MTE3, 0);
            __gm__ float* dst = (sub == 0) ? gm_from_ub0 : gm_from_ub1;
            asc_copy_ub2gm(dst, (__ubuf__ void*)0, 16 * 32 * sizeof(float));
            asc_sync_pipe(PIPE_ALL);
        }
    }
}

int main() {
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream s = nullptr;
    aclrtCreateStream(&s);

    // --- Part 0: Fixpipe L0C->UB Exact 64.0 Verification ---
    printf("=== Part 0: Fixpipe L0C->UB (DUAL_DST_SPLIT_N) Exact Numerical Verification ===\n");
    uint16_t* h_ones = new uint16_t[64 * 64];
    for (int i = 0; i < 64 * 64; ++i) h_ones[i] = 0x3C00; // FP16 1.0
    void *d_a = nullptr, *d_b = nullptr, *d_g0 = nullptr, *d_u0 = nullptr, *d_u1 = nullptr;
    aclrtMalloc(&d_a,  16 * 64 * 2, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_b,  64 * 64 * 2, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_g0, 16 * 64 * 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_u0, 16 * 32 * 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_u1, 16 * 32 * 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(d_a, 16 * 64 * 2, h_ones, 16 * 64 * 2, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_b, 64 * 64 * 2, h_ones, 64 * 64 * 2, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemset(d_g0, 16 * 64 * 4, 0, 16 * 64 * 4);
    aclrtMemset(d_u0, 16 * 32 * 4, 0, 16 * 32 * 4);
    aclrtMemset(d_u1, 16 * 32 * 4, 0, 16 * 32 * 4);

    k_fixpipe_exact_verify<<<1, nullptr, s>>>((half*)d_a, (half*)d_b, (float*)d_g0, (float*)d_u0, (float*)d_u1);
    aclError e0 = aclrtSynchronizeStream(s);
    float hg[1024] = {}, hu0[512] = {}, hu1[512] = {};
    aclrtMemcpy(hg,  sizeof(hg),  d_g0, sizeof(hg),  ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(hu0, sizeof(hu0), d_u0, sizeof(hu0), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(hu1, sizeof(hu1), d_u1, sizeof(hu1), ACL_MEMCPY_DEVICE_TO_HOST);
    printf("  sync_err=%d\n", (int)e0);
    printf("  L0C->GM [0, 31, 63, 1023]   : [%.1f, %.1f, %.1f, %.1f] (expect 64.0)\n", hg[0], hg[31], hg[63], hg[1023]);
    printf("  L0C->AIV0 UB [0, 31, 511]   : [%.1f, %.1f, %.1f] (expect 64.0)\n", hu0[0], hu0[31], hu0[511]);
    printf("  L0C->AIV1 UB [0, 31, 511]   : [%.1f, %.1f, %.1f] (expect 64.0)\n", hu1[0], hu1[31], hu1[511]);

    int64_t* d_out = nullptr;
    float* d_fsink = nullptr;
    aclrtMalloc((void**)&d_out, 4 * STRIDE_I64 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_fsink, 512 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(d_out, 4 * STRIDE_I64 * sizeof(int64_t), 0, 4 * STRIDE_I64 * sizeof(int64_t));

    // --- Part 1: Pure Register SIMT Smoke ---
    printf("\n=== Part 1: Ascend 950DT AIV Built-in SIMT Smoke (WO2022266851A1) ===\n");
    k_simt_probe<<<1, nullptr, s>>>(0, 0, 0, d_out, d_fsink);
    aclError e1 = aclrtSynchronizeStream(s);
    int64_t h[8] = {};
    aclrtMemcpy(h, sizeof(h), d_out, sizeof(h), ACL_MEMCPY_DEVICE_TO_HOST);
    printf("  mode0 (reg-only) err=%d | warpSize=%ld (32) shfl_sum=%ld (496) ballot=0x%lx (0xffff) magic=0x%lx\n",
           (int)e1, h[0], h[1], h[2], h[3]);

    // --- Part 1B: SIMT UB Init Smoke (64-bit __gm__* FIRST, 32-bit __ubuf__* SECOND!) ---
    aclrtMemset(d_out, 4 * STRIDE_I64 * sizeof(int64_t), 0, 4 * STRIDE_I64 * sizeof(int64_t));
    k_simt_probe<<<1, nullptr, s>>>(1, 0, 0, d_out, d_fsink);
    aclError e1b = aclrtSynchronizeStream(s);
    aclrtMemcpy(h, sizeof(h), d_out, sizeof(h), ACL_MEMCPY_DEVICE_TO_HOST);
    printf("  mode1 (UB@64KiB, gm-first ABI fix!) err=%d | ub[0]=%ld (1) ub[31]=%ld (32) ub[2047]=%ld (2048)\n",
           (int)e1b, h[0], h[1], h[2]);

    if (e1b == ACL_SUCCESS) {
        // --- Part 2: UB 16-Bank Conflict Stride Probe ---
        printf("\n=== Part 2: UB Bank-Conflict Stride Probe (32 threads, 4 loads/iter x 10000 iters) ===\n");
        printf("  %-12s  %-12s  %-12s  %-12s\n", "stride_u32", "stride_B", "total_ns", "ns/4-loads");
        int strides[] = {1, 2, 4, 8, 16, 32};
        for (int i = 0; i < 6; ++i) {
            int st = strides[i];
            k_simt_probe<<<1, nullptr, s>>>(2, st, 10000, d_out, d_fsink);
            aclrtSynchronizeStream(s);
            aclrtMemcpy(h, 16, d_out, 16, ACL_MEMCPY_DEVICE_TO_HOST);
            printf("  %-12d  %-12d  %-12ld  %-12.2f\n", st, st * 4, h[0], (double)h[0] / 10000.0);
        }
    }

    // --- Part 3: SIMT Thread-Count & Register-Tier Scaling (runs unconditionally!) ---
    printf("\n=== Part 3: SIMT Thread-Count & Register-Tier Scaling (1 AIV, 8000 FMAs/thread) ===\n");
    printf("  %-10s  %-8s  %-12s  %-14s\n", "threads", "warps", "total_ns", "GFMA/s (1 AIV)");
    int ths[] = {32, 64, 128, 256, 512, 1024, 2048};
    for (int i = 0; i < 7; ++i) {
        int nt = ths[i];
        k_simt_probe<<<1, nullptr, s>>>(3, nt, 1000, d_out, d_fsink);
        aclError es = aclrtSynchronizeStream(s);
        aclrtMemcpy(h, 16, d_out, 16, ACL_MEMCPY_DEVICE_TO_HOST);
        double total_fmas = (double)nt * 8000.0;
        double gfmas = (es == ACL_SUCCESS && h[0] > 0) ? total_fmas / (double)h[0] : 0.0;
        printf("  %-10d  %-8d  %-12ld  %-14.2f  (err=%d)\n", nt, nt / 32, h[0], gfmas, (int)es);
    }

    delete[] h_ones;
    aclrtFree(d_a); aclrtFree(d_b); aclrtFree(d_g0); aclrtFree(d_u0); aclrtFree(d_u1);
    aclrtFree(d_out); aclrtFree(d_fsink);
    aclrtDestroyStream(s);
    aclFinalize();
    return 0;
}
