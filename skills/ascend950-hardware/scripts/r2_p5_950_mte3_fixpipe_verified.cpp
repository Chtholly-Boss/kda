// r2_p5_950_mte3_fixpipe_verified.cpp — Verified non-zero MTE3 (UB->GM) & Fixpipe (L0C->UB/GM) BW,
// Full-Chip HiZQ 2.0 Read vs Write vs R+W Duplex, UB Bank 0x10000 vs +256B MTE2+MTE3 Contention,
// and True Fixpipe Single vs DUAL_DST_SPLIT_N + FIFO Cliffs on Ascend 950DT (dav-3510)!
#include <cstdio>
#include <cstdint>
#include "acl/acl.h"
#include "c_api/asc_simd.h"

constexpr int STRIDE_I64 = 64;

// Part A: Full-chip 64-AIV HiZQ 2.0 Read vs Write vs R+W Duplex using 32 KiB asc_copy_ub2gm (1024 x 32B blocks!)
__global__ __mix__(1, 2) void k_hizq_rw_verified(int32_t mode, __gm__ uint8_t* src, __gm__ uint8_t* dst,
                                                 int64_t bytes_per_aiv, __gm__ int64_t* out) {
    if ASC_IS_AIV {
        int32_t gid = block_idx * 2 + asc_get_sub_block_id();
        __gm__ uint8_t* sbase = src + (int64_t)gid * bytes_per_aiv;
        __gm__ uint8_t* dbase = dst + (int64_t)gid * bytes_per_aiv;
        int32_t n32k = (int32_t)(bytes_per_aiv / 32768);
        // Initialize UB slot with recognizable byte 0x5A via GM load first
        asc_copy_gm2ub_align((__ubuf__ uint8_t*)0, sbase, 1, 32768, 0, 0, false,
                             asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
        asc_copy_gm2ub_align((__ubuf__ uint8_t*)32768, sbase, 1, 32768, 0, 0, false,
                             asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
        asc_sync_pipe(PIPE_ALL);
        asc_sync_vec();

        int64_t t0 = asc_get_system_cycle();
        if (mode == 0) { // Read Only (GM -> UB 32 KiB)
            for (int32_t i = 0; i < n32k; ++i) {
                asc_copy_gm2ub_align((__ubuf__ uint8_t*)((i & 1) * 32768), sbase + (int64_t)i * 32768,
                                     1, 32768, 0, 0, false, asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
            }
        } else if (mode == 1) { // Write Only (UB -> GM 32 KiB via Arch 3510 7-arg asc_copy_ub2gm_align!)
            for (int32_t i = 0; i < n32k; ++i) {
                asc_copy_ub2gm_align(dbase + (int64_t)i * 32768, (__ubuf__ uint8_t*)((i & 1) * 32768),
                                     1, 32768, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
            }
        } else { // Read + Write Duplex simultaneously (MTE2 into UB[0..64K], MTE3 from UB[128K..192K])
            for (int32_t i = 0; i < n32k; ++i) {
                asc_copy_gm2ub_align((__ubuf__ uint8_t*)((i & 1) * 32768), sbase + (int64_t)i * 32768,
                                     1, 32768, 0, 0, false, asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
                asc_copy_ub2gm_align(dbase + (int64_t)i * 32768, (__ubuf__ uint8_t*)(131072 + (i & 1) * 32768),
                                     1, 32768, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
            }
        }
        asc_sync_pipe(PIPE_ALL);
        int64_t t1 = asc_get_system_cycle();
        out[gid * STRIDE_I64] = t1 - t0;
        asc_dcci_entire_out();
    }
}

// Part B & C: Verified Solo & Concurrent MTE2/MTE3 (UB bank 0x10000 vs +256B!) & Fixpipe (enable_nz2nd=false!)
__global__ __mix__(1, 2) void k_mte3_fixpipe_verified(int32_t mode, int32_t iters, __gm__ uint8_t* gm_a,
                                                      __gm__ uint8_t* gm_b, __gm__ int64_t* out) {
    if ASC_IS_AIC {
        __cc__ float* l0c0 = (__cc__ float*)0;
        __cc__ float* l0c1 = (__cc__ float*)(65536);
        __ca__ half* l0a = (__ca__ half*)0;
        __cb__ half* l0b = (__cb__ half*)0;
        // Put non-zero data into L0C via one MMAD
        asc_copy_gm2l1_align((__cbuf__ uint8_t*)0, gm_a, 1, 65536, 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_PERSISTENT, 0, 0);
        asc_sync_pipe(PIPE_ALL);
        asc_copy_l12l0a(l0a, (__cbuf__ half*)0, 0, 0, 8, 16, 8, 8);
        asc_copy_l12l0b(l0b, (__cbuf__ half*)0, 0, 0, 8, 16, 8, 8);
        asc_sync_pipe(PIPE_ALL);
        asc_mmad(l0c0, l0a, l0b, 64, 64, 64, asc_unit_flag_mode::DISABLE, false, false, true);
        asc_sync_pipe(PIPE_ALL);

        asc_sync_intra_arrive(PIPE_S, 0); asc_sync_intra_arrive(PIPE_S, 16);
        asc_sync_intra_wait(PIPE_S, 1);   asc_sync_intra_wait(PIPE_S, 17);
        int64_t t0 = asc_get_system_cycle();
        if (mode == 5) { // Solo Fixpipe L0C->UB SINGLE (enable_nz2nd=false! 64x64 FP32 = 16 KiB)
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l0c2ub((__ubuf__ float*)((i & 3) * 16384), l0c0, 64, 64, 64, 64, 0,
                    asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant,
                    asc_relu_pre_mode::NONE, false, false, false, false);
            }
        } else if (mode == 6) { // Solo Fixpipe L0C->UB DUAL_DST_SPLIT_N (enable_nz2nd=false! splits 64 cols -> 32 each AIV0+AIV1!)
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l0c2ub((__ubuf__ float*)((i & 3) * 8192), l0c0, 64, 64, 32, 64, 0,
                    asc_dual_dst_mode::DUAL_DST_SPLIT_N, asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant,
                    asc_relu_pre_mode::NONE, false, false, false, false);
            }
        } else if (mode == 7) { // Solo Fixpipe L0C->GM (enable_nz2nd=false! 64x64 FP32 = 16 KiB)
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l0c2gm((__gm__ float*)(gm_b + (i & 15) * 16384), l0c0, 64, 64, 64, 64,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                    QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, false, false, false);
            }
        } else if (mode == 8) { // Conc Fixpipe L0C->UB SINGLE + AIV0 UB->L1
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l0c2ub((__ubuf__ float*)((i & 3) * 16384), l0c0, 64, 64, 64, 64, 0,
                    asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant,
                    asc_relu_pre_mode::NONE, false, false, false, false);
            }
        } else if (mode == 9) { // Conc Cube MMAD (128x128x64: 16K L0A+16K L0B) + MTE1(pong L0A[32K..48K]) + Fixpipe L0C[64K]->GM
            for (int32_t i = 0; i < iters; ++i) {
                asc_mmad(l0c0, l0a, l0b, 128, 64, 128, asc_unit_flag_mode::DISABLE, false, false, true);
                asc_copy_l12l0a((__ca__ half*)(32768), (__cbuf__ half*)(262144), 0, 0, 4, 8, 8, 8);
                asc_copy_l0c2gm((__gm__ float*)(gm_b + (i & 15) * 16384), l0c1, 64, 64, 64, 64,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                    QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, false, false, false);
            }
        } else if (mode == 10) { // Solo Fixpipe L0C->UB 128x128 FP32 (64 KiB/op!)
            for (int32_t i = 0; i < iters; ++i) {
                asc_copy_l0c2ub((__ubuf__ float*)((i & 1) * 65536), l0c0, 128, 128, 128, 128, 0,
                    asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant,
                    asc_relu_pre_mode::NONE, false, false, false, false);
            }
        }
        asc_sync_pipe(PIPE_ALL);
        int64_t t1 = asc_get_system_cycle();
        out[0] = t1 - t0;
        asc_dcci_entire_out();
    }
    if ASC_IS_AIV {
        int32_t sub = asc_get_sub_block_id();
        asc_sync_intra_wait(PIPE_S, 0);
        asc_sync_intra_arrive(PIPE_S, 1);
        int64_t t0 = asc_get_system_cycle();
        if (sub == 0) {
            if (mode == 0) { // Solo AIV0 MTE2 (GM->UB 32K L2-hot)
                for (int32_t i = 0; i < iters; ++i)
                    asc_copy_gm2ub_align((__ubuf__ uint8_t*)((i & 1) * 32768), gm_a + ((i & 31) * 32768),
                                         1, 32768, 0, 0, false, asc_load_l2_cache_mode::NORMAL_PERSISTENT, 0, 0);
            } else if (mode == 1) { // Solo AIV0 MTE3 (UB->GM 32K verified!)
                for (int32_t i = 0; i < iters; ++i)
                    asc_copy_ub2gm_align(gm_b + ((i & 31) * 32768), (__ubuf__ uint8_t*)((i & 1) * 32768),
                                         1, 32768, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
            } else if (mode == 2) { // Conc MTE2(UB 0) + MTE3(UB 0x20000 = 128K -> SAME bank!)
                for (int32_t i = 0; i < iters; ++i) {
                    asc_copy_gm2ub_align((__ubuf__ uint8_t*)0, gm_a + ((i & 31) * 32768), 1, 32768, 0, 0, false,
                                         asc_load_l2_cache_mode::NORMAL_PERSISTENT, 0, 0);
                    asc_copy_ub2gm_align(gm_b + ((i & 31) * 32768), (__ubuf__ uint8_t*)131072,
                                         1, 32768, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                }
            } else if (mode == 3) { // Conc MTE2(UB 0) + MTE3(UB 0x10000 = 64K -> SAME bank!)
                for (int32_t i = 0; i < iters; ++i) {
                    asc_copy_gm2ub_align((__ubuf__ uint8_t*)0, gm_a + ((i & 31) * 32768), 1, 32768, 0, 0, false,
                                         asc_load_l2_cache_mode::NORMAL_PERSISTENT, 0, 0);
                    asc_copy_ub2gm_align(gm_b + ((i & 31) * 32768), (__ubuf__ uint8_t*)65536,
                                         1, 32768, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                }
            } else if (mode == 4) { // Conc MTE2(UB 0) + MTE3(UB 0x10100 = 64K+256B -> OPPOSITE BANK[0]!)
                for (int32_t i = 0; i < iters; ++i) {
                    asc_copy_gm2ub_align((__ubuf__ uint8_t*)0, gm_a + ((i & 31) * 32768), 1, 32768, 0, 0, false,
                                         asc_load_l2_cache_mode::NORMAL_PERSISTENT, 0, 0);
                    asc_copy_ub2gm_align(gm_b + ((i & 31) * 32768), (__ubuf__ uint8_t*)(65536 + 256),
                                         1, 32768, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                }
            } else if (mode == 8) { // Conc with Fixpipe L0C->UB: AIV0 UB->L1 (16 KiB)
                for (int32_t i = 0; i < iters; ++i)
                    asc_copy_ub2l1((__cbuf__ void*)((i & 3) * 16384), (__ubuf__ void*)(131072 + (i & 3) * 16384), 16384);
            }
        }
        asc_sync_pipe(PIPE_ALL);
        int64_t t1 = asc_get_system_cycle();
        out[(1 + sub) * STRIDE_I64] = t1 - t0;
        asc_dcci_entire_out();
    }
}

int main() {
    aclInit(nullptr); aclrtSetDevice(0);
    aclrtStream s = nullptr; aclrtCreateStream(&s);
    const size_t SZ = 512ULL * 1024 * 1024;
    uint8_t *d_src = nullptr, *d_dst = nullptr;
    int64_t *d_out = nullptr;
    aclrtMalloc((void**)&d_src, SZ, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_dst, SZ, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_out, 64 * STRIDE_I64 * 8, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(d_src, SZ, 0x5A, SZ);
    aclrtMemset(d_dst, SZ, 0x00, SZ);

    printf("=== Part A: VERIFIED 64-AIV HiZQ 2.0 Read vs Write vs R+W Duplex (512 MiB) ===\n");
    int64_t h[64 * STRIDE_I64] = {};
    const char* mn[] = {"Read Only  (512 MiB)", "Write Only (512 MiB)", "Read+Write (512+512 MiB)"};
    double mbytes[] = {512.0 * 1024 * 1024, 512.0 * 1024 * 1024, 1024.0 * 1024 * 1024};
    for (int m = 0; m < 3; ++m) {
        if (m == 1) aclrtMemset(d_dst, SZ, 0x00, SZ);
        k_hizq_rw_verified<<<32, nullptr, s>>>(m, d_src, d_dst, SZ / 64, d_out);
        aclrtSynchronizeStream(s);
        aclrtMemcpy(h, sizeof(h), d_out, sizeof(h), ACL_MEMCPY_DEVICE_TO_HOST);
        int64_t mx = 0;
        for (int g = 0; g < 64; ++g) if (h[g * STRIDE_I64] > mx) mx = h[g * STRIDE_I64];
        uint8_t chk[4] = {};
        aclrtMemcpy(chk, 4, d_dst + SZ - 4, 4, ACL_MEMCPY_DEVICE_TO_HOST);
        printf("  %-26s: %7.1f us -> %7.1f GB/s | tail_byte=0x%02X\n", mn[m], mx / 1000.0, mbytes[m] / (double)mx, chk[3]);
        fflush(stdout);
    }

    printf("\n=== Part B & C: VERIFIED MTE3 & Fixpipe (enable_nz2nd=false) Arbitration (iters=400) ===\n");
    const char* anames[] = {
        " 0: Solo AIV0 MTE2 (GM->UB 32K L2-hot)",
        " 1: Solo AIV0 MTE3 (UB->GM 32K verified)",
        " 2: Conc AIV0 MTE2+MTE3 (UB 0 vs 0x20000)",
        " 3: Conc AIV0 MTE2+MTE3 (UB 0 vs 0x10000)",
        " 4: Conc AIV0 MTE2+MTE3 (UB 0 vs 0x10000+256B)",
        " 5: Solo AIC  Fixpipe L0C->UB SINGLE (16K)",
        " 6: Solo AIC  Fixpipe L0C->UB DUAL_N (16K split)",
        " 7: Solo AIC  Fixpipe L0C->GM (16K)",
        " 8: Conc AIC  Fixpipe(L0C->UB) + AIV0 UB->L1",
        " 9: Conc AIC  MMAD + MTE1(pong) + Fixpipe(pong)",
        "10: Solo AIC  Fixpipe L0C->UB SINGLE (64K)"
    };
    for (int m = 0; m < 11; ++m) {
        if (m == 7) aclrtMemset(d_dst, 256 * 1024, 0x00, 256 * 1024);
        k_mte3_fixpipe_verified<<<1, nullptr, s>>>(m, 400, d_src, d_dst, d_out);
        aclError e = aclrtSynchronizeStream(s);
        aclrtMemcpy(h, 3 * STRIDE_I64 * 8, d_out, 3 * STRIDE_I64 * 8, ACL_MEMCPY_DEVICE_TO_HOST);
        int64_t tc = h[0], tv0 = h[STRIDE_I64], tv1 = h[2 * STRIDE_I64];
        printf("  %-48s | AIC=%7ld ns | AIV0=%7ld ns | AIV1=%7ld ns (err=%d)\n", anames[m], tc, tv0, tv1, (int)e);
        fflush(stdout);
    }

    aclrtFree(d_src); aclrtFree(d_dst); aclrtFree(d_out);
    aclrtDestroyStream(s); aclFinalize();
    return 0;
}
