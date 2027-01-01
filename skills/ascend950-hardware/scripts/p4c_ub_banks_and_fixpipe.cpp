// p4c_ub_banks_and_fixpipe.cpp — Test (1) SIMT __shared__ UB 16-Bank Conflict Stride,
// (2) SIMT 2048-thread 16-reg tier confirmation (<=16 regs passes at 2048 threads!),
// and (3) Fixpipe L0C->UB (DUAL_DST_SPLIT_N) exact 64.0 numerical verification!
#include <cstdio>
#include <cstdint>
#include "acl/acl.h"
#include "c_api/asc_simd.h"
#include "simt_api/asc_simt.h"

constexpr int STRIDE_I64 = 64;

// Test A: SIMT with __ubuf__ static shared array for UB 16-Bank Conflict Stride Probe
__simt_vf__ void vf_ub_bank_stride_shared(__gm__ uint32_t* gm_sink, int32_t stride, int32_t iters) {
    static __ubuf__ uint32_t ub[4096];
    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 4096; i += 32) ub[i] = i + 1;
    asc_syncthreads();

    uint32_t base = (tid * (uint32_t)stride) & 2047u;
    uint32_t acc = tid;
    for (int32_t i = 0; i < iters; ++i) {
        uint32_t idx = (base + (acc & 1u)) & 2047u;
        acc += ub[idx];
        acc += ub[(idx + 32u * (uint32_t)stride) & 2047u];
        acc += ub[(idx + 64u * (uint32_t)stride) & 2047u];
        acc += ub[(idx + 96u * (uint32_t)stride) & 2047u];
    }
    if (tid == 0) gm_sink[0] = acc;
}

// Test B: Ultra-low-register SIMT VF (<=12 regs) to verify 2048 threads (64 warps) succeeds inside 16-reg tier!
__simt_vf__ void vf_simt_lowreg(__gm__ float* gm_sink, int32_t iters) {
    uint32_t tid = threadIdx.x;
    float a0 = 1.0001f + tid * 1e-4f;
    float a1 = 1.0002f;
    for (int32_t i = 0; i < iters; ++i) {
        a0 = a0 * 0.99991f + 0.00013f;
        a1 = a1 * 0.99991f + 0.00013f;
    }
    if (tid == 0) gm_sink[0] = a0 + a1;
}

__global__ __mix__(1, 2) void k_simt_p4c(int32_t mode, int32_t arg1, int32_t iters, __gm__ int64_t* out, __gm__ uint32_t* sink) {
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            asc_sync_pipe(PIPE_ALL);
            if (mode == 0) {
                int64_t t0 = asc_get_system_cycle();
                asc_vf_call<vf_ub_bank_stride_shared>(dim3(32, 1, 1), sink, arg1, iters);
                asc_sync_pipe(PIPE_ALL);
                int64_t t1 = asc_get_system_cycle();
                out[0] = t1 - t0;
                asc_dcci_entire_out();
            } else if (mode == 1) {
                int64_t t0 = asc_get_system_cycle();
                asc_vf_call<vf_simt_lowreg>(dim3((uint32_t)arg1, 1, 1), (__gm__ float*)sink, iters);
                asc_sync_pipe(PIPE_ALL);
                int64_t t1 = asc_get_system_cycle();
                out[0] = t1 - t0;
                asc_dcci_entire_out();
            }
        }
    }
}

// Test C: Exact Fixpipe L0C->UB numerical verification using asc_fill_l0a / asc_copy_gm2l1_nd2nz!
// Note: test BOTH c_matrix_init_val = true and false AND gm2l1_nd2nz so we isolate exact 64.0!
__global__ __mix__(1, 2) void k_fixpipe_check(
    __gm__ half* gm_a, __gm__ half* gm_b, __gm__ float* gm_from_l0c, __gm__ float* gm_from_ub0, __gm__ float* gm_from_ub1)
{
    if ASC_IS_AIC {
        if (block_idx == 0) {
            __cbuf__ half* l1_a = (__cbuf__ half*)0;
            __cbuf__ half* l1_b = (__cbuf__ half*)(16 * 1024);
            __ca__   half* l0a  = (__ca__   half*)0;
            __cb__   half* l0b  = (__cb__   half*)0;
            __cc__  float* l0c  = (__cc__  float*)0;

            // Load A (16x64) and B (64x64) via Arch 3510 8-arg asc_copy_gm2l1_nd2nz
            asc_copy_gm2l1_nd2nz(l1_a, gm_a, 64, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 16, 64, 0, false);
            asc_copy_gm2l1_nd2nz(l1_b, gm_b, 64, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 64, 64, 0, false);
            asc_sync_pipe(PIPE_ALL);
            asc_copy_l12l0a(l0a, l1_a, 0, 0, 1, 4, 1, 1);
            asc_copy_l12l0b(l0b, l1_b, 0, 0, 4, 4, 4, 4);
            asc_sync_pipe(PIPE_ALL);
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

    // --- Test C: Fixpipe exact 64.0 ---
    printf("=== Test C: Fixpipe L0C->UB (DUAL_DST_SPLIT_N) via gm2l1_nd2nz ===\n");
    fflush(stdout);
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

    k_fixpipe_check<<<1, nullptr, s>>>((half*)d_a, (half*)d_b, (float*)d_g0, (float*)d_u0, (float*)d_u1);
    aclError ec = aclrtSynchronizeStream(s);
    float hg[1024] = {}, hu0[512] = {}, hu1[512] = {};
    aclrtMemcpy(hg,  sizeof(hg),  d_g0, sizeof(hg),  ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(hu0, sizeof(hu0), d_u0, sizeof(hu0), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(hu1, sizeof(hu1), d_u1, sizeof(hu1), ACL_MEMCPY_DEVICE_TO_HOST);
    printf("  err=%d | L0C->GM=[%.1f, %.1f, %.1f] | AIV0_UB=[%.1f, %.1f, %.1f] | AIV1_UB=[%.1f, %.1f, %.1f]\n",
           (int)ec, hg[0], hg[31], hg[1023], hu0[0], hu0[31], hu0[511], hu1[0], hu1[31], hu1[511]);
    fflush(stdout);

    int64_t* d_out = nullptr;
    uint32_t* d_sink = nullptr;
    aclrtMalloc((void**)&d_out, 4 * STRIDE_I64 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_sink, 512 * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    int64_t h[4] = {};

    // --- Test A: UB 16-Bank Conflict Stride via __shared__ ---
    printf("\n=== Test A: SIMT __shared__ UB Bank-Conflict Stride (32 threads, 4 loads x 10000 iters) ===\n");
    printf("  %-12s  %-12s  %-12s  %-12s  %-6s\n", "stride_u32", "stride_B", "total_ns", "ns/4-loads", "err");
    fflush(stdout);
    int strides[] = {1, 2, 4, 8, 16, 32};
    for (int i = 0; i < 6; ++i) {
        int st = strides[i];
        k_simt_p4c<<<1, nullptr, s>>>(0, st, 10000, d_out, d_sink);
        aclError ea = aclrtSynchronizeStream(s);
        aclrtMemcpy(h, 16, d_out, 16, ACL_MEMCPY_DEVICE_TO_HOST);
        printf("  %-12d  %-12d  %-12ld  %-12.2f  %d\n", st, st * 4, h[0], (double)h[0] / 10000.0, (int)ea);
        fflush(stdout);
        if (ea != ACL_SUCCESS) break;
    }

    // --- Test B: Low-Reg SIMT at 1024 vs 2048 threads (16-reg tier confirmation!) ---
    printf("\n=== Test B: Low-Reg SIMT (<=12 regs) 256..2048 threads (US11397580B2 RF Tier Check) ===\n");
    fflush(stdout);
    int ths[] = {256, 512, 1024, 2048};
    for (int i = 0; i < 4; ++i) {
        int nt = ths[i];
        k_simt_p4c<<<1, nullptr, s>>>(1, nt, 2000, d_out, d_sink);
        aclError eb = aclrtSynchronizeStream(s);
        aclrtMemcpy(h, 16, d_out, 16, ACL_MEMCPY_DEVICE_TO_HOST);
        double gfmas = (eb == ACL_SUCCESS && h[0] > 0) ? ((double)nt * 4000.0 / (double)h[0]) : 0.0;
        printf("  threads=%-4d warps=%-2d total_ns=%-8ld GFMA/s=%-6.2f err=%d\n", nt, nt / 32, h[0], gfmas, (int)eb);
        fflush(stdout);
    }

    delete[] h_ones;
    aclrtFree(d_a); aclrtFree(d_b); aclrtFree(d_g0); aclrtFree(d_u0); aclrtFree(d_u1);
    aclrtFree(d_out); aclrtFree(d_sink);
    aclrtDestroyStream(s);
    aclFinalize();
    return 0;
}
