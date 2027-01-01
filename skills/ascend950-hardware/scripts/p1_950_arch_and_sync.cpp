// p1_950_arch_and_sync.cpp — Ascend 950DT (dav-3510) Arch, Pipe FIFO Depths, Scalar Cacheline Coherence, and Mix(1,2) Mode 4 Sync
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#define CANN_ASC_USE_EXPERIMENTAL 1
#include "c_api/asc_simd.h"
#include "c_api/experimental/asc_get_pipe_idle_slot_count.h"

// 512B stride (64 int64_t) per core so non-coherent scalar D-Cache writebacks never share a cache line!
constexpr int STRIDE_I64 = 64;

// Probe 1A: Launch Mix(1,2) with 32 blocks -> all 32 AIC + 64 AIV!
__global__ __mix__(1, 2) void k_arch_and_fifos(__gm__ int64_t* aic_out, __gm__ int64_t* aiv_out) {
    if ASC_IS_AIC {
        int64_t bid = block_idx;
        if (bid < 32) {
            int64_t c0 = asc_get_system_cycle();
            int64_t clk0 = asc_get_system_clock();
            uint32_t ver = 0;
            asc_get_arch_ver(ver);
            int64_t cid = asc_get_core_id();
            int64_t vf = asc_get_vf_len();
            asc_sync_pipe(PIPE_ALL);
            int64_t f_mte2 = asc_get_pipe_mte2_idle_slot_count();
            int64_t f_mte1 = asc_get_pipe_mte1_idle_slot_count();
            int64_t f_m    = asc_get_pipe_m_idle_slot_count();
            int64_t f_fix  = asc_get_pipe_fix_idle_slot_count();
            volatile int64_t acc = bid;
            for (int i = 0; i < 10000; ++i) acc = acc * 3 + 1;
            int64_t c1 = asc_get_system_cycle();
            int64_t clk1 = asc_get_system_clock();
            __gm__ int64_t* row = aic_out + bid * STRIDE_I64;
            row[0] = c1 - c0;
            row[1] = clk1 - clk0;
            row[2] = (int64_t)ver;
            row[3] = cid;
            row[4] = vf;
            row[5] = f_mte2;
            row[6] = f_mte1;
            row[7] = f_m;
            row[8] = f_fix;
            row[9] = acc;
            row[10] = 0xA1C03510LL;
            asc_dcci_entire_out();
        }
    }
    if ASC_IS_AIV {
        int64_t bid = block_idx;
        int64_t sub = asc_get_sub_block_id();
        int64_t idx = bid * 2 + sub;
        if (idx < 64) {
            int64_t c0 = asc_get_system_cycle();
            int64_t clk0 = asc_get_system_clock();
            uint32_t ver = 0;
            asc_get_arch_ver(ver);
            int64_t cid = asc_get_core_id();
            int64_t vf = asc_get_vf_len();
            asc_sync_pipe(PIPE_ALL);
            int64_t f_mte2 = asc_get_pipe_mte2_idle_slot_count();
            int64_t f_mte3 = asc_get_pipe_mte3_idle_slot_count();
            int64_t f_v    = asc_get_pipe_v_idle_slot_count();
            volatile int64_t acc = idx;
            for (int i = 0; i < 10000; ++i) acc = acc * 3 + 1;
            int64_t c1 = asc_get_system_cycle();
            int64_t clk1 = asc_get_system_clock();
            __gm__ int64_t* row = aiv_out + idx * STRIDE_I64;
            row[0] = c1 - c0;
            row[1] = clk1 - clk0;
            row[2] = (int64_t)ver;
            row[3] = cid;
            row[4] = vf;
            row[5] = f_mte2;
            row[6] = f_mte3;
            row[7] = f_v;
            row[8] = sub;
            row[9] = acc;
            row[10] = 0xA1F03510LL;
            asc_dcci_entire_out();
        }
    }
}

// Probe 1B: Mix(1,2) Mode 4 pipe-targeted 1:1 sync latency (US11900113B2 + Arch 3510 ID 0-15 / 16-31)
// Separate 512B-aligned rows: slot 0 = AIC, slot 1 = AIV0, slot 2 = AIV1
__global__ __mix__(1, 2) void k_mix_sync_probe(int iters, __gm__ int64_t* out) {
    if ASC_IS_AIC {
        if (block_idx == 0) {
            // Warmup
            asc_sync_intra_arrive(PIPE_S, 0);
            asc_sync_intra_arrive(PIPE_S, 16);
            asc_sync_intra_wait(PIPE_S, 1);
            asc_sync_intra_wait(PIPE_S, 17);

            // 1:1 ping-pong with AIV0 (AIC ID 0 -> AIV0 local 0; AIV0 local 1 -> AIC ID 1)
            int64_t c0 = asc_get_system_cycle();
            for (int i = 0; i < iters; ++i) {
                asc_sync_intra_arrive(PIPE_S, 0);
                asc_sync_intra_wait(PIPE_S, 1);
            }
            int64_t c1 = asc_get_system_cycle();

            // 1:2 ping-pong with AIV0 (ID 0/1) AND AIV1 (ID 16/17 -> AIV1 local 0/1)
            int64_t c2 = asc_get_system_cycle();
            for (int i = 0; i < iters; ++i) {
                asc_sync_intra_arrive(PIPE_S, 0);
                asc_sync_intra_arrive(PIPE_S, 16);
                asc_sync_intra_wait(PIPE_S, 1);
                asc_sync_intra_wait(PIPE_S, 17);
            }
            int64_t c3 = asc_get_system_cycle();

            // Test 4-bit counter depth (max 15 unconsumed signals!)
            int64_t c4 = asc_get_system_cycle();
            for (int k = 0; k < 15; ++k) asc_sync_intra_arrive(PIPE_S, 2);
            for (int k = 0; k < 15; ++k) asc_sync_intra_wait(PIPE_S, 3);
            int64_t c5 = asc_get_system_cycle();

            __gm__ int64_t* r = out + 0 * STRIDE_I64;
            r[0] = c1 - c0;
            r[1] = c3 - c2;
            r[2] = asc_get_core_id();
            r[3] = 0xCAFEBABELL;
            r[4] = c5 - c4;
            asc_dcci_entire_out();
        }
    }
    if ASC_IS_AIV {
        if (block_idx == 0) {
            int64_t sub = asc_get_sub_block_id();
            asc_sync_intra_wait(PIPE_S, 0);
            asc_sync_intra_arrive(PIPE_S, 1);

            if (sub == 0) {
                for (int i = 0; i < iters; ++i) {
                    asc_sync_intra_wait(PIPE_S, 0);
                    asc_sync_intra_arrive(PIPE_S, 1);
                }
            }
            for (int i = 0; i < iters; ++i) {
                asc_sync_intra_wait(PIPE_S, 0);
                asc_sync_intra_arrive(PIPE_S, 1);
            }
            if (sub == 0) {
                for (int k = 0; k < 15; ++k) asc_sync_intra_wait(PIPE_S, 2);
                for (int k = 0; k < 15; ++k) asc_sync_intra_arrive(PIPE_S, 3);
            }
            __gm__ int64_t* r = out + (1 + sub) * STRIDE_I64;
            r[0] = asc_get_core_id();
            r[1] = 0xA1F00000LL + sub;
            asc_dcci_entire_out();
        }
    }
}

// Probe 1C: Measure cross-core Mode 0 (all-AIC / all-AIV global barrier) latency across 32 AICs & 64 AIVs!
__global__ __mix__(1, 2) void k_global_sync_probe(int iters, __gm__ int64_t* out) {
    if ASC_IS_AIC {
        // Warmup
        asc_sync_inter_arrive(PIPE_S, 0);
        asc_sync_inter_wait(PIPE_S, 0);
        int64_t c0 = asc_get_system_cycle();
        for (int i = 0; i < iters; ++i) {
            asc_sync_inter_arrive(PIPE_S, 0);
            asc_sync_inter_wait(PIPE_S, 0);
        }
        int64_t c1 = asc_get_system_cycle();
        if (block_idx == 0) {
            out[0 * STRIDE_I64] = c1 - c0;
            asc_dcci_entire_out();
        }
    }
    if ASC_IS_AIV {
        asc_sync_inter_arrive(PIPE_S, 1);
        asc_sync_inter_wait(PIPE_S, 1);
        int64_t c0 = asc_get_system_cycle();
        for (int i = 0; i < iters; ++i) {
            asc_sync_inter_arrive(PIPE_S, 1);
            asc_sync_inter_wait(PIPE_S, 1);
        }
        int64_t c1 = asc_get_system_cycle();
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            out[1 * STRIDE_I64] = c1 - c0;
            asc_dcci_entire_out();
        }
    }
}

#define CHECK_ACL(expr) do { aclError e = (expr); if (e != ACL_SUCCESS) { printf("ACL ERR %d at line %d\n", (int)e, __LINE__); } } while (0)

int main() {
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream s = nullptr;
    CHECK_ACL(aclrtCreateStream(&s));

    size_t sz_aic  = 32 * STRIDE_I64 * sizeof(int64_t);
    size_t sz_aiv  = 64 * STRIDE_I64 * sizeof(int64_t);
    size_t sz_sync = 8  * STRIDE_I64 * sizeof(int64_t);
    int64_t *d_aic = nullptr, *d_aiv = nullptr, *d_sync = nullptr;
    CHECK_ACL(aclrtMalloc((void**)&d_aic,  sz_aic,  ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void**)&d_aiv,  sz_aiv,  ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void**)&d_sync, sz_sync, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemset(d_aic,  sz_aic,  0, sz_aic));
    CHECK_ACL(aclrtMemset(d_aiv,  sz_aiv,  0, sz_aiv));
    CHECK_ACL(aclrtMemset(d_sync, sz_sync, 0, sz_sync));

    k_arch_and_fifos<<<32, nullptr, s>>>(d_aic, d_aiv);
    CHECK_ACL(aclrtSynchronizeStream(s));

    int64_t* h_aic  = new int64_t[32 * STRIDE_I64]();
    int64_t* h_aiv  = new int64_t[64 * STRIDE_I64]();
    int64_t* h_sync = new int64_t[8  * STRIDE_I64]();
    CHECK_ACL(aclrtMemcpy(h_aic, sz_aic, d_aic, sz_aic, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(h_aiv, sz_aiv, d_aiv, sz_aiv, ACL_MEMCPY_DEVICE_TO_HOST));

    printf("=== Probe 1A: Ascend 950DT (dav-3510) Arch & Hardware Pipe FIFO Depths (512B-aligned) ===\n");
    int aic_ok = 0, aiv_ok = 0;
    for (int i = 0; i < 32; ++i) if (h_aic[i * STRIDE_I64 + 10] == 0xA1C03510LL) aic_ok++;
    for (int i = 0; i < 64; ++i) if (h_aiv[i * STRIDE_I64 + 10] == 0xA1F03510LL) aiv_ok++;
    printf("  Cores verified (magic ok): AIC=%d/32, AIV=%d/64\n", aic_ok, aiv_ok);
    printf("  AIC0: d_cyc=%ld d_sysclk=%ld ratio=%.2f arch_ver=0x%lx (%ld) core_id=%ld vf_len=%ld\n",
           h_aic[0], h_aic[1], h_aic[1] > 0 ? (double)h_aic[0] / h_aic[1] : 0.0,
           h_aic[2], h_aic[2], h_aic[3], h_aic[4]);
    printf("  AIC0 Idle Pipe FIFO Depths: MTE2=%ld  MTE1=%ld  CUBE(M)=%ld  FIX=%ld\n",
           h_aic[5], h_aic[6], h_aic[7], h_aic[8]);
    printf("  AIV0: d_cyc=%ld d_sysclk=%ld ratio=%.2f arch_ver=0x%lx (%ld) core_id=%ld vf_len=%ld\n",
           h_aiv[0], h_aiv[1], h_aiv[1] > 0 ? (double)h_aiv[0] / h_aiv[1] : 0.0,
           h_aiv[2], h_aiv[2], h_aiv[3], h_aiv[4]);
    printf("  AIV0 Idle Pipe FIFO Depths: MTE2=%ld  MTE3=%ld  VEC(V)=%ld\n",
           h_aiv[5], h_aiv[6], h_aiv[7]);
    printf("  AIC core_ids (0..15):");
    for (int i = 0; i < 16; ++i) printf(" %ld", h_aic[i * STRIDE_I64 + 3]);
    printf("\n  AIV core_ids (0..15):");
    for (int i = 0; i < 16; ++i) printf(" %ld", h_aiv[i * STRIDE_I64 + 3]);
    printf("\n");

    const int iters = 2000;
    k_mix_sync_probe<<<1, nullptr, s>>>(iters, d_sync);
    CHECK_ACL(aclrtSynchronizeStream(s));
    CHECK_ACL(aclrtMemcpy(h_sync, sz_sync, d_sync, sz_sync, ACL_MEMCPY_DEVICE_TO_HOST));
    printf("\n=== Probe 1B: Mix(1,2) Mode 4 Intra-Group Sync (US11900113B2 + Arch 3510) ===\n");
    printf("  magic=0x%lx aic_id=%ld aiv0_id=%ld(0x%lx) aiv1_id=%ld(0x%lx)\n",
           h_sync[3], h_sync[2],
           h_sync[1 * STRIDE_I64], h_sync[1 * STRIDE_I64 + 1],
           h_sync[2 * STRIDE_I64], h_sync[2 * STRIDE_I64 + 1]);
    printf("  AIC <-> AIV0 1:1 round-trip  : %.2f cycles/rt\n", (double)h_sync[0] / iters);
    printf("  AIC <-> AIV0+AIV1 round-trip : %.2f cycles/rt\n", (double)h_sync[1] / iters);
    printf("  15-deep burst arrive+wait    : %ld cycles total (%.2f cyc/op)\n", h_sync[4], (double)h_sync[4] / 15.0);

    CHECK_ACL(aclrtMemset(d_sync, sz_sync, 0, sz_sync));
    k_global_sync_probe<<<32, nullptr, s>>>(1000, d_sync);
    CHECK_ACL(aclrtSynchronizeStream(s));
    CHECK_ACL(aclrtMemcpy(h_sync, sz_sync, d_sync, sz_sync, ACL_MEMCPY_DEVICE_TO_HOST));
    printf("\n=== Probe 1C: Mode 0 Global Inter-Core Sync (32 AICs / 64 AIVs) ===\n");
    printf("  All-32-AIC inter-core barrier : %.2f cycles/barrier\n", (double)h_sync[0] / 1000.0);
    printf("  All-64-AIV inter-core barrier : %.2f cycles/barrier\n", (double)h_sync[1 * STRIDE_I64] / 1000.0);

    delete[] h_aic; delete[] h_aiv; delete[] h_sync;
    aclrtFree(d_aic); aclrtFree(d_aiv); aclrtFree(d_sync);
    aclrtDestroyStream(s);
    aclFinalize();
    return 0;
}
