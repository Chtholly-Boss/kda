// p3_950_cv_direct_and_cube.cpp — Ascend 950DT (dav-3510) Direct 1C:2V On-Chip Paths & Cube Engine Probe:
//   1. UB -> L1 (MTE3, spec 128 B/clk): 1 AIV vs 2 AIVs concurrent into split L1 halves (0 / 256 KiB)
//   2. L1 -> L0A / L0B (MTE1, spec 256 B/clk)
//   3. Cube FP16 asc_mmad throughput (16x16x16/clk) + L0A Stationary Reuse ablation (US11334648B2)
//   4. Direct Fixpipe L0C -> UB (dualDstCtl DUAL_DST_SPLIT_N, WO2026253715A1 + CN118689448B) vs L0C -> GM -> UB
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#define CANN_ASC_USE_EXPERIMENTAL 1
#include "c_api/asc_simd.h"
#include "c_api/experimental/asc_get_pipe_idle_slot_count.h"

constexpr int STRIDE_I64 = 64; // 512B scalar D-Cache isolation

// Part 1: UB -> L1 (PIPE_MTE3) direct AIV->AIC bandwidth (1 AIV vs 2 AIVs simultaneously into split L1!)
__global__ __mix__(1, 2) void k_ub2l1_bw(int32_t bytes, int32_t iters, int32_t two_aiv, __gm__ int64_t* out) {
    if ASC_IS_AIV {
        if (block_idx == 0) {
            int64_t sub = asc_get_sub_block_id();
            if (two_aiv || sub == 0) {
                __ubuf__ uint8_t* ub_src = (__ubuf__ uint8_t*)0;
                // AIV0 targets L1 lower 256 KiB, AIV1 targets L1 upper 256 KiB (Verify MegaKernel bank split!)
                __cbuf__ uint8_t* l1_dst = (__cbuf__ uint8_t*)(sub * 256 * 1024);
                asc_sync_pipe(PIPE_ALL);
                int64_t t0 = asc_get_system_cycle();
                for (int32_t i = 0; i < iters; ++i) {
                    asc_copy_ub2l1(l1_dst, ub_src, (uint32_t)bytes);
                }
                asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
                int64_t t1 = asc_get_system_cycle();
                out[sub * STRIDE_I64] = t1 - t0;
                asc_dcci_entire_out();
            }
        }
    }
}

// Part 2 & 3: L1 -> L0A/L0B (PIPE_MTE1) BW + Cube FP16 asc_mmad ceiling + L0A Stationary Reuse (US11334648B2)
__global__ __mix__(1, 2) void k_cube_and_mte1(int32_t iters, __gm__ int64_t* out) {
    if ASC_IS_AIC {
        if (block_idx == 0) {
            __cbuf__ half* l1_a = (__cbuf__ half*)0;
            __cbuf__ half* l1_b = (__cbuf__ half*)(64 * 1024);
            __ca__   half* l0a  = (__ca__   half*)0;
            __cb__   half* l0b  = (__cb__   half*)0;
            __cc__  float* l0c  = (__cc__  float*)0;

            // 2A: MTE1 L1 -> L0A bandwidth (64 KiB = 8x16 = 128 fractals of 512 B, Arch 3510 Nz)
            asc_sync_pipe(PIPE_ALL);
            int64_t t0 = asc_get_system_cycle();
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l12l0a(l0a, l1_a, 0, 0, 8, 16, 8, 8);
            }
            asc_sync_pipe(PIPE_ALL);
            int64_t t1 = asc_get_system_cycle();

            // 2B: MTE1 L1 -> L0B bandwidth (64 KiB = 8x16 = 128 fractals of 512 B, Arch 3510 Zn)
            int64_t t2 = asc_get_system_cycle();
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l12l0b(l0b, l1_b, 0, 0, 8, 16, 8, 8);
            }
            asc_sync_pipe(PIPE_ALL);
            int64_t t3 = asc_get_system_cycle();

            // 3A: Pure resident Cube FP16 MMAD (M=128, K=128, N=128 -> 32 KiB L0A, 32 KiB L0B, 64 KiB L0C)
            // FLOPs/MMAD = 2 * 128 * 128 * 128 = 4,194,304; ideal cycles @ 16x16x16/clk = 512 cycles!
            asc_sync_pipe(PIPE_ALL);
            int64_t t4 = asc_get_system_cycle();
            for (int32_t i = 0; i < iters; ++i) {
                asc_mmad(l0c, l0a, l0b, 128, 128, 128, asc_unit_flag_mode::DISABLE, false, false, true);
            }
            asc_sync_pipe(PIPE_ALL);
            int64_t t5 = asc_get_system_cycle();

            // 3B: US11334648B2 L0A Stationary Reuse Ablation (small M=64, K=64, N=64 -> 8 KiB L0A/L0B = 16 fracts)
            // Compare (a) reloading BOTH L0A+L0B per N-tile vs (b) holding L0A stationary across 4 N-tiles!
            int32_t groups = iters / 4;
            asc_sync_pipe(PIPE_ALL);
            int64_t t6 = asc_get_system_cycle();
            for (int32_t g = 0; g < groups; ++g) {
                for (int32_t j = 0; j < 4; ++j) {
                    asc_copy_l12l0a(l0a, l1_a, 0, 0, 4, 4, 4, 4);
                    asc_copy_l12l0b(l0b, l1_b + j * 4096, 0, 0, 4, 4, 4, 4);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    asc_mmad(l0c, l0a, l0b, 64, 64, 64, asc_unit_flag_mode::DISABLE, false, false, true);
                    asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
                }
            }
            asc_sync_pipe(PIPE_ALL);
            int64_t t7 = asc_get_system_cycle();

            // (b) L0A stationary across 4 N-tiles, double-buffered L0B (0 and 16 KiB)
            asc_sync_pipe(PIPE_ALL);
            int64_t t8 = asc_get_system_cycle();
            for (int32_t g = 0; g < groups; ++g) {
                asc_copy_l12l0a(l0a, l1_a, 0, 0, 4, 4, 4, 4);
                for (int32_t j = 0; j < 4; ++j) {
                    __cb__ half* l0b_slot = l0b + (j & 1) * 8192;
                    asc_copy_l12l0b(l0b_slot, l1_b + j * 4096, 0, 0, 4, 4, 4, 4);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    asc_mmad(l0c, l0a, l0b_slot, 64, 64, 64, asc_unit_flag_mode::DISABLE, false, false, true);
                    asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
                }
            }
            asc_sync_pipe(PIPE_ALL);
            int64_t t9 = asc_get_system_cycle();

            out[0] = t1 - t0; // MTE1 L1->L0A (iters * 64 KiB)
            out[1] = t3 - t2; // MTE1 L1->L0B (iters * 64 KiB)
            out[2] = t5 - t4; // Resident FP16 MMAD 128x128x128 (iters)
            out[3] = t7 - t6; // Reload L0A+L0B every N-tile (4*groups tiles)
            out[4] = t9 - t8; // Stationary L0A across 4 N-tiles (4*groups tiles)
            asc_dcci_entire_out();
        }
    }
}

// Part 4: Direct Fixpipe L0C -> UB (DUAL_DST_SPLIT_N, 0 GM traffic!) vs L0C -> GM -> UB round-trip!
// Computes real FP16 C[16, 64] = A[16, 64](all 1.0) * B[64, 64](all 1.0) = 64.0
// Note: AIV0 receives cols [0..31] (16x32 FP32 = 2 KiB), AIV1 receives cols [32..63] (16x32 FP32 = 2 KiB) via Fixpipe!
__global__ __mix__(1, 2) void k_fixpipe_direct_vs_gm(
    __gm__ half* gm_a, __gm__ half* gm_b, __gm__ float* gm_tmp,
    int32_t iters, __gm__ int64_t* out_meta, __gm__ float* out_vals)
{
    if ASC_IS_AIC {
        if (block_idx == 0) {
            __cbuf__ half* l1_a = (__cbuf__ half*)0;
            __cbuf__ half* l1_b = (__cbuf__ half*)(16 * 1024);
            __ca__   half* l0a  = (__ca__   half*)0;
            __cb__   half* l0b  = (__cb__   half*)0;
            __cc__  float* l0c  = (__cc__  float*)0;

            // Load A (16x64 = 2 KiB = 1x4 fracts) and B (64x64 = 8 KiB = 4x4 fracts) from GM -> L1 -> L0A/L0B
            asc_copy_gm2l1_align(l1_a, gm_a, 1, 16 * 64 * 2, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
            asc_copy_gm2l1_align(l1_b, gm_b, 1, 64 * 64 * 2, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            asc_copy_l12l0a(l0a, l1_a, 0, 0, 1, 4, 1, 1);
            asc_copy_l12l0b(l0b, l1_b, 0, 0, 4, 4, 4, 4);
            asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
            asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
            // Compute C[16, 64] in L0C (FP32, all elements = 64.0)
            asc_mmad(l0c, l0a, l0b, 16, 64, 64, asc_unit_flag_mode::DISABLE, false, false, true);
            asc_sync_pipe(PIPE_ALL);

            // (A) Direct Fixpipe L0C -> UB (DUAL_DST_SPLIT_N: 16x64 FP32 split into 16x32 on AIV0 & 16x32 on AIV1!)
            // Warmup once + correctness capture
            asc_copy_l0c2ub(
                (__ubuf__ float*)0, l0c,
                /*n_size=*/64, /*m_size=*/16, /*dst_stride=*/32, /*src_stride=*/16,
                /*sub_blockid=*/0, asc_dual_dst_mode::DUAL_DST_SPLIT_N,
                asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE,
                false, true, false, false);
            asc_sync_intra_arrive(PIPE_FIX, 0);
            asc_sync_intra_arrive(PIPE_FIX, 16);
            asc_sync_intra_wait(PIPE_FIX, 1);
            asc_sync_intra_wait(PIPE_FIX, 17);

            asc_sync_pipe(PIPE_ALL);
            int64_t t0 = asc_get_system_cycle();
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l0c2ub(
                    (__ubuf__ float*)0, l0c,
                    64, 16, 32, 16, 0, asc_dual_dst_mode::DUAL_DST_SPLIT_N,
                    asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE,
                    false, true, false, false);
                asc_sync_intra_arrive(PIPE_FIX, 0);
                asc_sync_intra_arrive(PIPE_FIX, 16);
                asc_sync_intra_wait(PIPE_FIX, 1);
                asc_sync_intra_wait(PIPE_FIX, 17);
            }
            asc_sync_pipe(PIPE_ALL);
            int64_t t1 = asc_get_system_cycle();

            // (B) Compare against L0C -> GM -> UB round-trip (classic 910B/C path!)
            int64_t t2 = asc_get_system_cycle();
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l0c2gm(
                    gm_tmp, l0c, 64, 16, 64, 16,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE,
                    false, true, false, false);
                asc_sync_intra_arrive(PIPE_FIX, 2);
                asc_sync_intra_arrive(PIPE_FIX, 18);
                asc_sync_intra_wait(PIPE_FIX, 3);
                asc_sync_intra_wait(PIPE_FIX, 19);
            }
            asc_sync_pipe(PIPE_ALL);
            int64_t t3 = asc_get_system_cycle();

            out_meta[0] = t1 - t0; // Direct L0C->UB handoff round-trip
            out_meta[1] = t3 - t2; // L0C->GM->UB handoff round-trip
            asc_dcci_entire_out();
        }
    }
    if ASC_IS_AIV {
        if (block_idx == 0) {
            int64_t sub = asc_get_sub_block_id();
            __ubuf__ float* ub_in = (__ubuf__ float*)0;
            // Warmup + correctness capture from direct L0C->UB!
            asc_sync_intra_wait(PIPE_S, 0);
            asc_ub_dcci_single(ub_in);
            // Save first element received in AIV0 / AIV1 UB to GM (512B apart!)
            out_vals[sub * 128 + 0] = ub_in[0];
            out_vals[sub * 128 + 1] = ub_in[31];
            out_vals[sub * 128 + 2] = ub_in[15 * 32 + 31];
            asc_dcci_entire_out();
            asc_sync_intra_arrive(PIPE_S, 1);

            for (int32_t i = 0; i < iters; ++i) {
                asc_sync_intra_wait(PIPE_S, 0);
                asc_sync_intra_arrive(PIPE_S, 1);
            }

            // (B) L0C -> GM -> UB round-trip: AIV reads 2 KiB from gm_tmp into UB
            for (int32_t i = 0; i < iters; ++i) {
                asc_sync_intra_wait(PIPE_MTE2, 2);
                asc_copy_gm2ub(ub_in, gm_tmp + sub * 512, 16 * 32 * sizeof(float));
                asc_sync_intra_arrive(PIPE_MTE2, 3);
            }
        }
    }
}

// Part 5: Exact MTE2 FIFO Saturation Cliff (sweep burst_N = 16..40 to find exact idle==0 scalar stall!)
__global__ __mix__(1, 2) void k_mte2_fifo_exact(__gm__ uint8_t* buf, int32_t burst_n, __gm__ int64_t* out) {
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            __ubuf__ uint8_t* ub0 = (__ubuf__ uint8_t*)0;
            asc_sync_pipe(PIPE_ALL);
            int64_t t0 = asc_get_system_cycle();
            for (int32_t k = 0; k < burst_n; ++k) {
                asc_copy_gm2ub_align(ub0, buf + (int64_t)k * 65536, 1, 65536, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
            }
            int64_t t1 = asc_get_system_cycle();
            int64_t idle_after = asc_get_pipe_mte2_idle_slot_count();
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
            int64_t t2 = asc_get_system_cycle();
            out[0] = idle_after;
            out[1] = t1 - t0;
            out[2] = t2 - t0;
            asc_dcci_entire_out();
        }
    }
}

#define CHECK_ACL(expr) do { aclError e = (expr); if (e != ACL_SUCCESS) { printf("ACL ERR %d at line %d\n", (int)e, __LINE__); return 1; } } while (0)

int main() {
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream s = nullptr;
    CHECK_ACL(aclrtCreateStream(&s));

    int64_t* d_out = nullptr;
    CHECK_ACL(aclrtMalloc((void**)&d_out, 8 * STRIDE_I64 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));

    // --- Part 1: UB -> L1 (PIPE_MTE3) ---
    printf("=== Part 1: Direct AIV UB -> AIC L1 (PIPE_MTE3, Arch 3510 spec 128 B/clk) ===\n");
    const int32_t ub_bytes = 64 * 1024;
    const int32_t ub_iters = 500;
    for (int two = 0; two <= 1; ++two) {
        CHECK_ACL(aclrtMemset(d_out, 8 * STRIDE_I64 * sizeof(int64_t), 0, 8 * STRIDE_I64 * sizeof(int64_t)));
        k_ub2l1_bw<<<1, nullptr, s>>>(ub_bytes, ub_iters, two, d_out);
        CHECK_ACL(aclrtSynchronizeStream(s));
        int64_t h[2 * STRIDE_I64] = {};
        CHECK_ACL(aclrtMemcpy(h, sizeof(h), d_out, sizeof(h), ACL_MEMCPY_DEVICE_TO_HOST));
        int64_t ns0 = h[0], ns1 = h[STRIDE_I64];
        int64_t max_ns = two ? (ns0 > ns1 ? ns0 : ns1) : ns0;
        double total_bytes = (double)(two ? 2 : 1) * ub_bytes * ub_iters;
        printf("  %d AIV -> L1 (64 KiB x %d): AIV0=%ld ns, AIV1=%ld ns -> Aggregate = %.1f GB/s (%.1f B/ns)\n",
               two ? 2 : 1, ub_iters, ns0, ns1, total_bytes / (double)max_ns, total_bytes / (double)max_ns);
    }

    // --- Part 2 & 3: MTE1 L1->L0A/L0B & Cube FP16 MMAD & US11334648B2 L0A Reuse ---
    printf("\n=== Part 2 & 3: MTE1 (L1->L0) & Cube FP16 MMAD & L0A Stationary Reuse (US11334648B2) ===\n");
    const int32_t c_iters = 400;
    CHECK_ACL(aclrtMemset(d_out, 8 * STRIDE_I64 * sizeof(int64_t), 0, 8 * STRIDE_I64 * sizeof(int64_t)));
    k_cube_and_mte1<<<1, nullptr, s>>>(c_iters, d_out);
    CHECK_ACL(aclrtSynchronizeStream(s));
    int64_t hc[8] = {};
    CHECK_ACL(aclrtMemcpy(hc, sizeof(hc), d_out, sizeof(hc), ACL_MEMCPY_DEVICE_TO_HOST));
    double mte1_a_gbps = (double)c_iters * 65536.0 / (double)hc[0];
    double mte1_b_gbps = (double)c_iters * 65536.0 / (double)hc[1];
    double mmad_ns = (double)hc[2] / c_iters;
    double flops_per_mmad = 2.0 * 128.0 * 128.0 * 128.0;
    double single_aic_tflops = (flops_per_mmad / (mmad_ns * 1e-9)) / 1e12;
    double implied_cube_ghz = 512.0 / mmad_ns; // 128^3 / (16^3) = 512 ideal cube cycles!
    printf("  MTE1 L1->L0A (64 KiB x %d)          : %.1f GB/s (%.1f B/ns)\n", c_iters, mte1_a_gbps, mte1_a_gbps);
    printf("  MTE1 L1->L0B (64 KiB x %d)          : %.1f GB/s (%.1f B/ns)\n", c_iters, mte1_b_gbps, mte1_b_gbps);
    printf("  Cube FP16 MMAD (128x128x128)        : %.1f ns/MMAD -> %.2f TFLOPS/AIC (32 AIC = %.1f TFLOPS), implied Cube clk = %.3f GHz\n",
           mmad_ns, single_aic_tflops, single_aic_tflops * 32.0, implied_cube_ghz);
    printf("  US11334648B2 (64x64x64, 400 tiles)  : reload L0A+L0B = %ld ns vs stationary L0A = %ld ns (speedup = %.2fx)\n",
           hc[3], hc[4], (double)hc[3] / (double)hc[4]);

    // --- Part 4: Direct Fixpipe L0C -> UB (DUAL_DST_SPLIT_N) vs L0C -> GM -> UB ---
    printf("\n=== Part 4: Direct Fixpipe L0C -> UB (DUAL_DST_SPLIT_N, 0 GM) vs L0C -> GM -> UB ===\n");
    uint16_t* h_ones = new uint16_t[64 * 64];
    for (int i = 0; i < 64 * 64; ++i) h_ones[i] = 0x3C00; // FP16 1.0
    void *d_a = nullptr, *d_b = nullptr, *d_tmp = nullptr, *d_vals = nullptr;
    CHECK_ACL(aclrtMalloc(&d_a, 16 * 64 * 2, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&d_b, 64 * 64 * 2, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&d_tmp, 16 * 64 * 4, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&d_vals, 512 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(d_a, 16 * 64 * 2, h_ones, 16 * 64 * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_b, 64 * 64 * 2, h_ones, 64 * 64 * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemset(d_vals, 512 * sizeof(float), 0, 512 * sizeof(float)));
    CHECK_ACL(aclrtMemset(d_out, 8 * STRIDE_I64 * sizeof(int64_t), 0, 8 * STRIDE_I64 * sizeof(int64_t)));

    const int32_t f_iters = 500;
    k_fixpipe_direct_vs_gm<<<1, nullptr, s>>>((half*)d_a, (half*)d_b, (float*)d_tmp, f_iters, d_out, (float*)d_vals);
    CHECK_ACL(aclrtSynchronizeStream(s));
    int64_t hf[4] = {};
    float hv[512] = {};
    CHECK_ACL(aclrtMemcpy(hf, sizeof(hf), d_out, sizeof(hf), ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(hv, sizeof(hv), d_vals, sizeof(hv), ACL_MEMCPY_DEVICE_TO_HOST));
    printf("  Correctness (expect 64.0): AIV0 UB=[%.1f, %.1f, %.1f]  AIV1 UB=[%.1f, %.1f, %.1f]\n",
           hv[0], hv[1], hv[2], hv[128], hv[129], hv[130]);
    printf("  Direct L0C -> UB (DUAL_DST_SPLIT_N) : %.1f ns/handoff\n", (double)hf[0] / f_iters);
    printf("  Legacy L0C -> GM -> UB              : %.1f ns/handoff (Direct speedup = %.2fx)\n",
           (double)hf[1] / f_iters, (double)hf[1] / (double)hf[0]);

    // --- Part 5: Exact MTE2 FIFO Cliff (burst 16..40 of 64 KiB) ---
    printf("\n=== Part 5: Exact MTE2 FIFO Scalar-Stall Cliff (burst 16..40 x 64 KiB) ===\n");
    void* d_big = nullptr;
    CHECK_ACL(aclrtMalloc(&d_big, 64LL * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemset(d_big, 64LL * 1024 * 1024, 1, 64LL * 1024 * 1024));
    int bursts[] = {16, 24, 28, 30, 31, 32, 33, 34, 36, 40};
    printf("  %-8s  %-12s  %-14s  %-14s\n", "burst_N", "idle_after", "scalar_iss_ns", "total_drain_ns");
    for (int bi = 0; bi < 10; ++bi) {
        int bn = bursts[bi];
        k_mte2_fifo_exact<<<1, nullptr, s>>>((uint8_t*)d_big, bn, d_out);
        CHECK_ACL(aclrtSynchronizeStream(s));
        int64_t hr[3] = {};
        CHECK_ACL(aclrtMemcpy(hr, sizeof(hr), d_out, sizeof(hr), ACL_MEMCPY_DEVICE_TO_HOST));
        printf("  %-8d  %-12ld  %-14ld  %-14ld\n", bn, hr[0], hr[1], hr[2]);
    }
    aclrtFree(d_big);

    delete[] h_ones;
    aclrtFree(d_a); aclrtFree(d_b); aclrtFree(d_tmp); aclrtFree(d_vals); aclrtFree(d_out);
    aclrtDestroyStream(s);
    aclFinalize();
    return 0;
}
