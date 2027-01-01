// r2_p3_950_ub_l1_banks_arb.cpp — Ascend 950DT (dav-3510)
//   Part A: SIMT UB Subbank Matrix (0..512 B stride + 256 B SIMD-vs-SIMT reversal + 0x10000!)
//   Part B: L1 (512 KiB) Bank / Partition Stride Sweep (Dual-AIV UB->L1 at delta = 0..256 KiB)
//   Part C: Full 1C:2V Multi-Master Bus & BIU Arbitration Matrix:
//           - Solo B/clk for AIV MTE2/MTE3, AIC MTE2/MTE1(L0A/L0B/both)/Fixpipe(GM/UB-single/UB-dual)
//           - Concurrent: AIV0 MTE2+MTE3 (BIU duplex + UB R/W delta 0/256/512/65536),
//                         AIV0+AIV1+AIC MTE2 (BIU sharing across 1C:2V!),
//                         AIC MTE2 + MTE1 (L1 R+W),
//                         AIC Fixpipe(L0C->UB) + AIV0 MTE3(UB->L1) (bidirectional CV!),
//                         Cube MMAD + MTE1 + Fixpipe (L0 ping/pong overlap!)
#include <cstdio>
#include <cstdint>
#include "acl/acl.h"
#include "c_api/asc_simd.h"
#include "simt_api/asc_simt.h"

constexpr int STRIDE_I64 = 64; // 512 B per-core isolation

// ============================================================================
// PART A: SIMT UB Subbank Stride Matrix (0, 4, 8, 16, 32, 64, 128, 256, 512 B)
// UB_ADDR[17:0] = {DEPTH[8:0], BANK[0], BG[2:0], subbank[1:0], byte[2:0]}
// Predicts 256 B (64 u32) = 16-way WORST-CASE conflict in SIMT (even though BANK[0] flips in SIMD!)
// ============================================================================
__simt_vf__ void vf_ub_subbank_sweep(__gm__ uint32_t* gm_sink, int32_t stride_u32, int32_t iters) {
    static __ubuf__ uint32_t ub[8192]; // 32 KiB
    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 8192; i += 32) ub[i] = i + 1;
    asc_syncthreads();

    uint32_t base = (tid * (uint32_t)stride_u32) & 4095u;
    uint32_t acc = tid;
    for (int32_t i = 0; i < iters; ++i) {
        uint32_t idx = (base + (acc & 1u)) & 4095u;
        acc += ub[idx];
        acc += ub[(idx + 1024u) & 8191u];
        acc += ub[(idx + 2048u) & 8191u];
        acc += ub[(idx + 3072u) & 8191u];
    }
    if (tid == 0) gm_sink[0] = acc;
}

__global__ __mix__(1, 2) void k_simt_ub_subbank(int32_t stride_u32, int32_t iters, __gm__ int64_t* out, __gm__ uint32_t* sink) {
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            asc_sync_pipe(PIPE_ALL);
            int64_t t0 = asc_get_system_cycle();
            asc_vf_call<vf_ub_subbank_sweep>(dim3(32, 1, 1), sink, stride_u32, iters);
            asc_sync_pipe(PIPE_ALL);
            int64_t t1 = asc_get_system_cycle();
            out[0] = t1 - t0;
            asc_dcci_entire_out();
        }
    }
}

// ============================================================================
// PART B: L1 (512 KiB) Bank / Partition Stride Sweep (Dual-AIV UB->L1 at delta)
// ============================================================================
__global__ __mix__(1, 2) void k_l1_bank_sweep(int32_t delta_bytes, int32_t iters, __gm__ int64_t* out) {
    if ASC_IS_AIC {
        if (block_idx == 0) {
            // Release both AIVs simultaneously
            asc_sync_intra_arrive(PIPE_S, 0);
            asc_sync_intra_arrive(PIPE_S, 16);
        }
    }
    if ASC_IS_AIV {
        if (block_idx == 0) {
            int64_t sub = asc_get_sub_block_id();
            asc_sync_intra_wait(PIPE_S, 0);
            asc_sync_pipe(PIPE_ALL);
            int64_t l1_off = (sub == 0) ? 0 : (int64_t)delta_bytes;
            int64_t t0 = asc_get_system_cycle();
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_ub2l1((__cbuf__ void*)(l1_off + (i & 3) * 16384), (__ubuf__ void*)((i & 3) * 16384), 16384);
            }
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
            int64_t t1 = asc_get_system_cycle();
            out[sub * STRIDE_I64] = t1 - t0;
            asc_dcci_entire_out();
        }
    }
}

// ============================================================================
// PART C: Full 1C:2V Multi-Master Bus & BIU Arbitration Matrix (1 Mix Group, 64 KiB ops)
// mode:
//   0: Solo AIV0 MTE2 (GM->UB, 64KiB x N, L2-hot)
//   1: Solo AIV0 MTE3 (UB->GM, 64KiB x N)
//   2: Concurrent AIV0 MTE2 + MTE3 (disjoint UB: 0..128K vs 128..256K -> tests AIV BIU duplex!)
//   3: Concurrent AIV0 MTE2 + MTE3 (UB colliding mod 512 B: write @0, read @65536 = 0x10000!)
//   4: Concurrent AIV0 MTE2 + MTE3 (UB BG-diff Bank: write @0, read @65536+256!)
//   5: Solo AIC MTE2 (GM->L1, 64KiB x N, L2-hot)
//   6: Concurrent AIV0 MTE2 + AIV1 MTE2 + AIC MTE2 (tests 1C:2V BIU sharing!)
//   7: Solo AIC MTE1 (L1->L0A 64KiB x N)
//   8: Interleaved AIC MTE1 (L1->L0A + L1->L0B alternating, tests 256 vs 512 B/clk!)
//   9: Concurrent AIC MTE2(GM->L1) + AIC MTE1(L1->L0A) (L1 simultaneous R+W!)
//  10: Solo AIC Fixpipe L0C->UB single-AIV (64x64 f32 = 16 KiB x N)
//  11: Solo AIC Fixpipe L0C->UB DUAL_DST_SPLIT_N (64x64 f32 split 2x8KiB -> AIV0+AIV1 x N)
//  12: Solo AIC Fixpipe L0C->GM (64x64 f32 = 16 KiB x N)
//  13: Concurrent AIC Fixpipe(L0C->UB @0) + AIV0 MTE3(UB->L1 @128KiB) (bidirectional CV!)
//  14: Solo Cube MMAD (128x128x128 FP16 x N)
//  15: Concurrent Cube MMAD + MTE1(L1->L0A pong) + Fixpipe(L0C->GM pong) (L0 ping/pong overlap!)
// ============================================================================
__global__ __mix__(1, 2) void k_arb_matrix(
    int32_t mode, int32_t iters, __gm__ uint8_t* gm_a, __gm__ uint8_t* gm_b, __gm__ int64_t* out)
{
    if ASC_IS_AIC {
        if (block_idx != 0) return;
        __cbuf__ half* l1_0 = (__cbuf__ half*)0;
        __cbuf__ half* l1_1 = (__cbuf__ half*)(256 * 1024);
        __ca__   half* l0a  = (__ca__   half*)0;
        __cb__   half* l0b  = (__cb__   half*)0;
        __cc__  float* l0c0 = (__cc__  float*)0;
        __cc__  float* l0c1 = (__cc__  float*)(128 * 1024);
        asc_sync_pipe(PIPE_ALL);

        if (mode == 6 || mode == 13) {
            asc_sync_intra_arrive(PIPE_S, 0);
            asc_sync_intra_arrive(PIPE_S, 16);
        }
        int64_t t0 = asc_get_system_cycle();
        if (mode == 5 || mode == 6) {
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_gm2l1_align((__cbuf__ uint8_t*)((i & 3) * 65536), gm_a + ((i & 15) * 65536), 1, 65536,
                                     0, 0, false, asc_load_l2_cache_mode::NORMAL_PERSISTENT, 0, 0);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        } else if (mode == 7) {
            for (int32_t i = 0; i < iters; ++i) asc_copy_l12l0a(l0a, l1_0, 0, 0, 8, 16, 8, 8);
            asc_sync_pipe(PIPE_ALL);
        } else if (mode == 8) {
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l12l0a(l0a, l1_0, 0, 0, 8, 16, 8, 8);
                asc_copy_l12l0b(l0b, l1_1, 0, 0, 8, 16, 8, 8);
            }
            asc_sync_pipe(PIPE_ALL);
        } else if (mode == 9) {
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_gm2l1_align((__cbuf__ uint8_t*)(256 * 1024 + (i & 1) * 65536), gm_a + ((i & 15) * 65536), 1, 65536,
                                     0, 0, false, asc_load_l2_cache_mode::NORMAL_PERSISTENT, 0, 0);
                asc_copy_l12l0a(l0a, l1_0, 0, 0, 8, 16, 8, 8);
            }
            asc_sync_pipe(PIPE_ALL);
        } else if (mode == 10 || mode == 13) {
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l0c2ub((__ubuf__ float*)((i & 3) * 16384), l0c0, 64, 64, 64, 64, 0,
                    asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant,
                    asc_relu_pre_mode::NONE, false, true, false, false);
            }
            asc_sync_notify(PIPE_FIX, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_FIX, PIPE_S, EVENT_ID0);
        } else if (mode == 11) {
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l0c2ub((__ubuf__ float*)((i & 3) * 8192), l0c0, 64, 64, 32, 64, 0,
                    asc_dual_dst_mode::DUAL_DST_SPLIT_N, asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant,
                    asc_relu_pre_mode::NONE, false, true, false, false);
            }
            asc_sync_notify(PIPE_FIX, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_FIX, PIPE_S, EVENT_ID0);
        } else if (mode == 12) {
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l0c2gm((__gm__ float*)(gm_b + (i & 15) * 16384), l0c0, 64, 64, 64, 64,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                    QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
            }
            asc_sync_notify(PIPE_FIX, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_FIX, PIPE_S, EVENT_ID0);
        } else if (mode == 14) {
            for (int32_t i = 0; i < iters; ++i) {
                asc_mmad(l0c0, l0a, l0b, 128, 128, 128, asc_unit_flag_mode::DISABLE, false, false, true);
            }
            asc_sync_pipe(PIPE_ALL);
        } else if (mode == 15) {
            for (int32_t i = 0; i < iters; ++i) {
                asc_mmad(l0c0, l0a, l0b, 128, 128, 128, asc_unit_flag_mode::DISABLE, false, false, true);
                asc_copy_l12l0a((__ca__ half*)(32 * 1024), l1_0, 0, 0, 4, 8, 4, 4); // 16 KiB pong load
                asc_copy_l0c2gm((__gm__ float*)(gm_b + (i & 15) * 16384), l0c1, 64, 64, 64, 64,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                    QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
            }
            asc_sync_pipe(PIPE_ALL);
        }
        int64_t t1 = asc_get_system_cycle();
        out[0] = t1 - t0;
        asc_dcci_entire_out();
    }

    if ASC_IS_AIV {
        if (block_idx != 0) return;
        int64_t sub = asc_get_sub_block_id();
        asc_sync_pipe(PIPE_ALL);
        if (mode == 6 || mode == 13) asc_sync_intra_wait(PIPE_S, 0);

        int64_t t0 = asc_get_system_cycle();
        if (mode == 0 && sub == 0) {
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_gm2ub_align((__ubuf__ uint8_t*)((i & 1) * 65536), gm_a + ((i & 15) * 65536), 1, 65536,
                                     0, 0, false, asc_load_l2_cache_mode::NORMAL_PERSISTENT, 0, 0);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        } else if (mode == 1 && sub == 0) {
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_ub2gm(gm_b + ((i & 15) * 65536), (__ubuf__ void*)((i & 1) * 65536), 65536);
            }
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        } else if ((mode == 2 || mode == 3 || mode == 4) && sub == 0) {
            int64_t rd_base = (mode == 2) ? 131072 : ((mode == 3) ? 65536 : (65536 + 256));
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_gm2ub_align((__ubuf__ uint8_t*)0, gm_a + ((i & 15) * 65536), 1, 65536,
                                     0, 0, false, asc_load_l2_cache_mode::NORMAL_PERSISTENT, 0, 0);
                asc_copy_ub2gm(gm_b + ((i & 15) * 65536), (__ubuf__ void*)rd_base, 65536);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID1); asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID1);
        } else if (mode == 6) {
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_gm2ub_align((__ubuf__ uint8_t*)((i & 1) * 65536), gm_a + (((i + sub * 7) & 15) * 65536), 1, 65536,
                                     0, 0, false, asc_load_l2_cache_mode::NORMAL_PERSISTENT, 0, 0);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        } else if (mode == 13 && sub == 0) {
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_ub2l1((__cbuf__ void*)((i & 3) * 16384), (__ubuf__ void*)(131072 + (i & 3) * 16384), 16384);
            }
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        }
        int64_t t1 = asc_get_system_cycle();
        out[(1 + sub) * STRIDE_I64] = t1 - t0;
        asc_dcci_entire_out();
    }
}

int main() {
    aclInit(nullptr); aclrtSetDevice(0);
    aclrtStream s = nullptr; aclrtCreateStream(&s);
    int64_t *d_out = nullptr;
    uint32_t *d_sink = nullptr;
    uint8_t *d_a = nullptr, *d_b = nullptr;
    aclrtMalloc((void**)&d_out, 8 * STRIDE_I64 * 8, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_sink, 512, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_a, 8 * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_b, 8 * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(d_a, 8 * 1024 * 1024, 1, 8 * 1024 * 1024);

    // --- PART A: SIMT UB Subbank Matrix (0..512 B stride!) ---
    printf("=== Part A: SIMT UB Subbank Matrix (0..512 B stride -> proving 256 B SIMD-safe / SIMT-16-way cliff!) ===\n");
    int strides_u32[] = {0, 1, 2, 4, 8, 16, 32, 64, 128};
    for (int i = 0; i < 9; ++i) {
        int su = strides_u32[i];
        k_simt_ub_subbank<<<1, nullptr, s>>>(su, 10000, d_out, d_sink);
        aclrtSynchronizeStream(s);
        int64_t ns = 0; aclrtMemcpy(&ns, 8, d_out, 8, ACL_MEMCPY_DEVICE_TO_HOST);
        printf("  stride=%3d u32 (%3d B) | total=%7ld ns | %.2f ns / 4-loads\n", su, su * 4, ns, (double)ns / 10000.0);
        fflush(stdout);
    }

    // --- PART B: L1 (512 KiB) Bank / Partition Stride Sweep ---
    printf("\n=== Part B: L1 (512 KiB) Bank Stride Sweep (Dual-AIV UB->L1, 16 KiB x 500 each) ===\n");
    int deltas[] = {0, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536, 131072, 262144};
    double tot_b = 2.0 * 500.0 * 16384.0;
    for (int i = 0; i < 12; ++i) {
        int db = deltas[i];
        k_l1_bank_sweep<<<1, nullptr, s>>>(db, 500, d_out);
        aclrtSynchronizeStream(s);
        int64_t h[2 * STRIDE_I64] = {}; aclrtMemcpy(h, sizeof(h), d_out, sizeof(h), ACL_MEMCPY_DEVICE_TO_HOST);
        int64_t mx = (h[0] > h[STRIDE_I64]) ? h[0] : h[STRIDE_I64];
        printf("  L1_delta=%6d B | AIV0=%6ld ns AIV1=%6ld ns | Agg=%6.1f GB/s (%.1f B/clk @1.649GHz)\n",
               db, h[0], h[STRIDE_I64], tot_b / (double)mx, (tot_b / (double)mx) / 1.649);
        fflush(stdout);
    }

    // --- PART C: Full 1C:2V Multi-Master Bus & BIU Arbitration Matrix ---
    printf("\n=== Part C: 1C:2V Multi-Master Bus & BIU Arbitration Matrix (iters=400, @1.649 GHz) ===\n");
    const char* mnames[] = {
        " 0: Solo AIV0 MTE2 (GM->UB 64K L2-hot)",
        " 1: Solo AIV0 MTE3 (UB->GM 64K)",
        " 2: Conc AIV0 MTE2+MTE3 (UB 0 vs 128K)",
        " 3: Conc AIV0 MTE2+MTE3 (UB 0 vs 0x10000!)",
        " 4: Conc AIV0 MTE2+MTE3 (UB 0 vs 0x10000+256B)",
        " 5: Solo AIC  MTE2 (GM->L1 64K L2-hot)",
        " 6: Conc AIV0+AIV1+AIC MTE2 (1C:2V BIU share)",
        " 7: Solo AIC  MTE1 (L1->L0A 64K)",
        " 8: Interl AIC MTE1 (L1->L0A + L1->L0B 64K+64K)",
        " 9: Conc AIC  MTE2(GM->L1) + MTE1(L1->L0A)",
        "10: Solo AIC  Fixpipe L0C->UB SINGLE (16K)",
        "11: Solo AIC  Fixpipe L0C->UB DUAL_N (16K split)",
        "12: Solo AIC  Fixpipe L0C->GM (16K)",
        "13: Conc AIC  Fixpipe(L0C->UB) + AIV0 UB->L1",
        "14: Solo AIC  Cube MMAD (128x128x128 FP16)",
        "15: Conc AIC  MMAD + MTE1(pong) + Fixpipe(pong)"
    };
    int iters = 400;
    for (int m = 0; m < 16; ++m) {
        aclrtMemset(d_out, 4 * STRIDE_I64 * 8, 0, 4 * STRIDE_I64 * 8);
        k_arb_matrix<<<1, nullptr, s>>>(m, iters, d_a, d_b, d_out);
        aclrtSynchronizeStream(s);
        int64_t h[3 * STRIDE_I64] = {}; aclrtMemcpy(h, sizeof(h), d_out, sizeof(h), ACL_MEMCPY_DEVICE_TO_HOST);
        int64_t aic = h[0], v0 = h[STRIDE_I64], v1 = h[2 * STRIDE_I64];
        printf("  %-47s | AIC=%7ld ns | AIV0=%7ld ns | AIV1=%7ld ns\n", mnames[m], aic, v0, v1);
        fflush(stdout);
    }

    aclrtFree(d_out); aclrtFree(d_sink); aclrtFree(d_a); aclrtFree(d_b);
    aclrtDestroyStream(s); aclFinalize();
    return 0;
}
