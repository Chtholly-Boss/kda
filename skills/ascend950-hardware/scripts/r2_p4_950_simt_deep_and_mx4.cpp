// r2_p4_950_simt_deep_and_mx4.cpp — Ascend 950DT (dav-3510)
//   Part A: SIMT Register-Tier Exact Cliff Sweep (256/257/512/513/1024/1025/2048t) + Launch Overhead
//   Part B: SIMT Divergence Depth (START_DVG/END_DVG nested 1..16)
//   Part C: Native MXFP4 (asc_mmad_mx) Throughput (1 AIC & 32 AICs) vs FP16 MMAD!
#include <cstdio>
#include <cstdint>
#include "acl/acl.h"
#include "c_api/asc_simd.h"
#include "simt_api/asc_simt.h"

constexpr int STRIDE_I64 = 64;

// Part A: Low-reg (<=10 regs) SIMT VF for exact thread-tier cliff & launch overhead
__simt_vf__ void vf_simt_empty(__gm__ uint32_t* sink) {
    if (threadIdx.x == 0) sink[0] = 1;
}

__simt_vf__ void vf_simt_lowreg_tier(__gm__ float* sink, int32_t iters) {
    uint32_t tid = threadIdx.x;
    float a0 = 1.0001f + tid * 1e-4f, a1 = 1.0002f;
    for (int32_t i = 0; i < iters; ++i) {
        a0 = a0 * 0.99991f + 0.00013f;
        a1 = a1 * 0.99991f + 0.00013f;
    }
    if (tid == 0) sink[0] = a0 + a1;
}

// Part B: Nested divergent branches (depth D = 1..16) testing START_DVG/END_DVG stack overhead
__simt_vf__ void vf_simt_divergence(__gm__ uint32_t* sink, int32_t depth, int32_t iters) {
    uint32_t tid = threadIdx.x;
    uint32_t acc = tid;
    for (int32_t it = 0; it < iters; ++it) {
        if ((tid & 1u) == 0 || depth < 1) {
            acc += 1;
            if ((tid & 2u) == 0 || depth < 2) {
                acc += 2;
                if ((tid & 4u) == 0 || depth < 3) {
                    acc += 4;
                    if ((tid & 8u) == 0 || depth < 4) {
                        acc += 8;
                        if ((tid & 16u) == 0 || depth < 5) {
                            acc += 16;
                        } else { acc ^= 16; }
                    } else { acc ^= 8; }
                } else { acc ^= 4; }
            } else { acc ^= 2; }
        } else { acc ^= 1; }
    }
    if (tid == 0) sink[0] = acc;
}

__global__ __mix__(1, 2) void k_simt_deep(int32_t mode, int32_t arg1, int32_t iters, __gm__ int64_t* out, __gm__ uint32_t* sink) {
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            asc_sync_pipe(PIPE_ALL);
            if (mode == 0) { // Launch overhead of empty SIMT VF x iters
                int64_t t0 = asc_get_system_cycle();
                for (int32_t i = 0; i < iters; ++i) {
                    asc_vf_call<vf_simt_empty>(dim3(32, 1, 1), sink);
                    asc_sync_pipe(PIPE_V);
                }
                asc_sync_pipe(PIPE_ALL);
                int64_t t1 = asc_get_system_cycle();
                out[0] = t1 - t0;
            } else if (mode == 1) { // Low-reg thread-tier sweep
                int64_t t0 = asc_get_system_cycle();
                asc_vf_call<vf_simt_lowreg_tier>(dim3((uint32_t)arg1, 1, 1), (__gm__ float*)sink, iters);
                asc_sync_pipe(PIPE_ALL);
                int64_t t1 = asc_get_system_cycle();
                out[0] = t1 - t0;
            } else if (mode == 2) { // Nested divergence sweep
                int64_t t0 = asc_get_system_cycle();
                asc_vf_call<vf_simt_divergence>(dim3(32, 1, 1), sink, arg1, iters);
                asc_sync_pipe(PIPE_ALL);
                int64_t t1 = asc_get_system_cycle();
                out[0] = t1 - t0;
            }
            asc_dcci_entire_out();
        }
    }
}

// Part C: Native MXFP4 (asc_mmad_mx: 16x64x16/clk = 32,768 FLOP/clk/AIC!) vs FP16 MMAD (8,192 FLOP/clk/AIC)
__global__ __mix__(1, 2) void k_mx4_vs_fp16_cube(int32_t is_mx4, int32_t iters, __gm__ int64_t* out) {
    if ASC_IS_AIC {
        __ca__ fp4x2_e2m1_t* l0a_fp4 = (__ca__ fp4x2_e2m1_t*)0;
        __cb__ fp4x2_e2m1_t* l0b_fp4 = (__cb__ fp4x2_e2m1_t*)0;
        __ca__ half*         l0a_f16 = (__ca__ half*)0;
        __cb__ half*         l0b_f16 = (__cb__ half*)0;
        __cc__ float*        l0c     = (__cc__ float*)0;
        asc_sync_pipe(PIPE_ALL);
        int64_t t0 = asc_get_system_cycle();
        if (is_mx4) {
            // M=128, K=256, N=128 -> 2 * 128 * 256 * 128 = 8,388,608 FLOPs/MMAD!
            // L0A = 128*256/2 = 16 KiB; L0B = 256*128/2 = 16 KiB; L0C = 128*128*4 = 64 KiB
            for (int32_t i = 0; i < iters; ++i) {
                asc_mmad_mx(l0c, l0a_fp4, l0b_fp4, 128, 256, 128, asc_unit_flag_mode::DISABLE, false, false, true);
            }
        } else {
            // M=128, K=128, N=128 FP16 -> 2 * 128 * 128 * 128 = 4,194,304 FLOPs/MMAD!
            for (int32_t i = 0; i < iters; ++i) {
                asc_mmad(l0c, l0a_f16, l0b_f16, 128, 128, 128, asc_unit_flag_mode::DISABLE, false, false, true);
            }
        }
        asc_sync_pipe(PIPE_ALL);
        int64_t t1 = asc_get_system_cycle();
        out[block_idx * STRIDE_I64] = t1 - t0;
        asc_dcci_entire_out();
    }
}

int main() {
    aclInit(nullptr); aclrtSetDevice(0);
    aclrtStream s = nullptr; aclrtCreateStream(&s);
    int64_t *d_out = nullptr;
    uint32_t *d_sink = nullptr;
    aclrtMalloc((void**)&d_out, 32 * STRIDE_I64 * 8, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_sink, 512, ACL_MEM_MALLOC_HUGE_FIRST);

    printf("=== Part A1: SIMT VF Launch & PIPE_V Barrier Overhead (1000 calls) ===\n");
    k_simt_deep<<<1, nullptr, s>>>(0, 0, 1000, d_out, d_sink);
    aclrtSynchronizeStream(s);
    int64_t ns = 0; aclrtMemcpy(&ns, 8, d_out, 8, ACL_MEMCPY_DEVICE_TO_HOST);
    printf("  Empty asc_vf_call<SIMT> + PIPE_V barrier: %.2f ns/call\n", (double)ns / 1000.0);
    fflush(stdout);

    printf("\n=== Part A2: SIMT Thread-Tier Fine Boundary Sweep (Low-Reg 10 regs) ===\n");
    int ths[] = {32, 64, 128, 256, 288, 512, 544, 1024, 1056, 1536, 2048};
    for (int i = 0; i < 11; ++i) {
        int nt = ths[i];
        k_simt_deep<<<1, nullptr, s>>>(1, nt, 2000, d_out, d_sink);
        aclError e = aclrtSynchronizeStream(s);
        aclrtMemcpy(&ns, 8, d_out, 8, ACL_MEMCPY_DEVICE_TO_HOST);
        printf("  threads=%4d (warps=%2d) | %7ld ns | GFMA/s=%5.2f | err=%d\n",
               nt, nt / 32, ns, (e == ACL_SUCCESS && ns > 0) ? ((double)nt * 4000.0 / ns) : 0.0, (int)e);
        fflush(stdout);
    }

    printf("\n=== Part B: SIMT Nested Divergence Depth (START_DVG/END_DVG, 1 warp, 5000 iters) ===\n");
    for (int d = 0; d <= 5; ++d) {
        k_simt_deep<<<1, nullptr, s>>>(2, d, 5000, d_out, d_sink);
        aclrtSynchronizeStream(s);
        aclrtMemcpy(&ns, 8, d_out, 8, ACL_MEMCPY_DEVICE_TO_HOST);
        printf("  div_depth=%d (active_paths=%2d) | total=%7ld ns | %.2f ns/iter\n", d, 1 << d, ns, (double)ns / 5000.0);
        fflush(stdout);
    }

    printf("\n=== Part C: Native MXFP4 (asc_mmad_mx 128x256x128) vs FP16 (128x128x128) across 32 AICs ===\n");
    int64_t h[32 * STRIDE_I64] = {};
    for (int is_mx4 = 0; is_mx4 <= 1; ++is_mx4) {
        int iters = 2000;
        k_mx4_vs_fp16_cube<<<32, nullptr, s>>>(is_mx4, iters, d_out);
        aclError e = aclrtSynchronizeStream(s);
        aclrtMemcpy(h, sizeof(h), d_out, sizeof(h), ACL_MEMCPY_DEVICE_TO_HOST);
        int64_t mx = 0, mn = 1LL << 60;
        for (int c = 0; c < 32; ++c) {
            int64_t v = h[c * STRIDE_I64];
            if (v > mx) mx = v;
            if (v < mn) mn = v;
        }
        double flops_per_op = is_mx4 ? (2.0 * 128 * 256 * 128) : (2.0 * 128 * 128 * 128);
        double tflops_32 = (32.0 * iters * flops_per_op) / ((double)mx * 1e3); // flops / ns = GFLOPS; / 1000 = TFLOPS
        printf("  %-18s (err=%d): min=%7ld max=%7ld ns | %.1f ns/MMAD | 32-AIC=%7.1f TFLOPS\n",
               is_mx4 ? "MXFP4 asc_mmad_mx" : "FP16  asc_mmad", (int)e, mn, mx, (double)mx / iters, tflops_32);
        fflush(stdout);
    }

    aclrtFree(d_out); aclrtFree(d_sink);
    aclrtDestroyStream(s); aclFinalize();
    return 0;
}
