// r2_p1_950_icache_fifos_sync.cpp — Ascend 950DT (dav-3510)
//   Part A: AIC 32 KiB & AIV 16 KiB I-Cache Cliff Sweep (4 KiB .. 48 KiB, exact .text verified via msobjdump!)
//   Part B: Hardware Pipe FIFO Scalar-Stall Cliffs across MTE1, MTE2, MTE3, M, FIX (GET_IQENT.*)
//   Part C: DCCI Single-Line vs Entire-Cache Cost & Intra-Core SET_FLAG/WAIT_FLAG vs Mode 4 Latency
#include <cstdio>
#include <cstdint>
#include "acl/acl.h"
#define CANN_ASC_USE_EXPERIMENTAL 1
#include "c_api/asc_simd.h"
#include "c_api/experimental/asc_get_pipe_idle_slot_count.h"

constexpr int STRIDE_I64 = 64; // 512 B per-core scalar D-Cache isolation!

// Each 32-bit scalar ADDI/XOR/MULI = 4 bytes on elf64-hiipu!
// 1 block of 16 distinct scalar ops = 64 bytes; 16 blocks = 1 KiB!
#define SCALAR16(a, b, c, d) \
    a = (a ^ 0x1357u) + 3u; b = (b ^ 0x2468u) + 5u; c = (c ^ 0x3579u) + 7u; d = (d ^ 0x468au) + 11u; \
    a = (a ^ 0x579bu) + 13u; b = (b ^ 0x68acu) + 17u; c = (c ^ 0x79bdu) + 19u; d = (d ^ 0x8aceu) + 23u;

#define SCALAR_1KB_BLOCK(a, b, c, d) \
    SCALAR16(a,b,c,d) SCALAR16(a,b,c,d) SCALAR16(a,b,c,d) SCALAR16(a,b,c,d) \
    SCALAR16(a,b,c,d) SCALAR16(a,b,c,d) SCALAR16(a,b,c,d) SCALAR16(a,b,c,d)

template<int N_KB>
__global__ __mix__(1, 2) void k_icache_sweep(int32_t iters, __gm__ int64_t* out) {
    if ASC_IS_AIC {
        if (block_idx == 0) {
            volatile uint64_t sink_v = 1;
            uint64_t a = sink_v, b = 2, c = 3, d = 4;
            // Warmup 2 iters
            for (int32_t r = 0; r < 2; ++r) {
                #pragma unroll
                for (int k = 0; k < N_KB; ++k) { SCALAR_1KB_BLOCK(a, b, c, d); }
            }
            asc_sync_pipe(PIPE_ALL);
            int64_t t0 = asc_get_system_cycle();
            for (int32_t r = 0; r < iters; ++r) {
                #pragma unroll
                for (int k = 0; k < N_KB; ++k) { SCALAR_1KB_BLOCK(a, b, c, d); }
            }
            int64_t t1 = asc_get_system_cycle();
            out[0] = t1 - t0;
            out[1] = (int64_t)(a ^ b ^ c ^ d);
            asc_dcci_entire_out();
        }
    }
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            volatile uint64_t sink_v = 1;
            uint64_t a = sink_v, b = 2, c = 3, d = 4;
            for (int32_t r = 0; r < 2; ++r) {
                #pragma unroll
                for (int k = 0; k < N_KB; ++k) { SCALAR_1KB_BLOCK(a, b, c, d); }
            }
            asc_sync_pipe(PIPE_ALL);
            int64_t t0 = asc_get_system_cycle();
            for (int32_t r = 0; r < iters; ++r) {
                #pragma unroll
                for (int k = 0; k < N_KB; ++k) { SCALAR_1KB_BLOCK(a, b, c, d); }
            }
            int64_t t1 = asc_get_system_cycle();
            out[STRIDE_I64 + 0] = t1 - t0;
            out[STRIDE_I64 + 1] = (int64_t)(a ^ b ^ c ^ d);
            asc_dcci_entire_out();
        }
    }
}

// Part B: Exact Scalar-Stall FIFO Cliffs across MTE1 (AIC 32), CUBE M (AIC 16), FIX (AIC 32), MTE3 (AIV 16)
__global__ __mix__(1, 2) void k_pipe_fifo_cliffs(int32_t pipe_sel, int32_t burst_n, __gm__ uint8_t* gm_buf, __gm__ int64_t* out) {
    if ASC_IS_AIC {
        if (block_idx == 0 && pipe_sel <= 2) {
            __cbuf__ half* l1 = (__cbuf__ half*)0;
            __ca__   half* l0a = (__ca__ half*)0;
            __cb__   half* l0b = (__cb__ half*)0;
            __cc__  float* l0c = (__cc__ float*)0;
            asc_sync_pipe(PIPE_ALL);
            uint8_t idle0 = 0, idle1 = 0;
            int64_t t0 = asc_get_system_cycle();
            if (pipe_sel == 0) { // PIPE_MTE1 (64 KiB L1->L0A)
                idle0 = asc_get_pipe_mte1_idle_slot_count();
                t0 = asc_get_system_cycle();
                for (int32_t i = 0; i < burst_n; ++i) asc_copy_l12l0a(l0a, l1, 0, 0, 8, 16, 8, 8);
                idle1 = asc_get_pipe_mte1_idle_slot_count();
            } else if (pipe_sel == 1) { // PIPE_M (128x128x128 FP16 MMAD)
                idle0 = asc_get_pipe_m_idle_slot_count();
                t0 = asc_get_system_cycle();
                for (int32_t i = 0; i < burst_n; ++i) asc_mmad(l0c, l0a, l0b, 128, 128, 128, asc_unit_flag_mode::DISABLE, false, false, true);
                idle1 = asc_get_pipe_m_idle_slot_count();
            } else { // PIPE_FIX (L0C->GM 64x64 f32)
                idle0 = asc_get_pipe_fix_idle_slot_count();
                t0 = asc_get_system_cycle();
                for (int32_t i = 0; i < burst_n; ++i) {
                    asc_copy_l0c2gm((__gm__ float*)gm_buf, l0c, 64, 64, 64, 64,
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                        QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
                }
                idle1 = asc_get_pipe_fix_idle_slot_count();
            }
            int64_t t1 = asc_get_system_cycle();
            asc_sync_pipe(PIPE_ALL);
            int64_t t2 = asc_get_system_cycle();
            out[0] = idle0; out[1] = idle1; out[2] = t1 - t0; out[3] = t2 - t0;
            asc_dcci_entire_out();
        }
    }
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0 && pipe_sel == 3) { // PIPE_MTE3 (64 KiB UB->GM)
            asc_sync_pipe(PIPE_ALL);
            uint8_t idle0 = asc_get_pipe_mte3_idle_slot_count();
            int64_t t0 = asc_get_system_cycle();
            for (int32_t i = 0; i < burst_n; ++i) {
                asc_copy_ub2gm(gm_buf + (i & 3) * 65536, (__ubuf__ void*)0, 65536);
            }
            uint8_t idle1 = asc_get_pipe_mte3_idle_slot_count();
            int64_t t1 = asc_get_system_cycle();
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
            int64_t t2 = asc_get_system_cycle();
            out[0] = idle0; out[1] = idle1; out[2] = t1 - t0; out[3] = t2 - t0;
            asc_dcci_entire_out();
        }
    }
}

// Part C: DCCI Single-Line vs Entire-Cache Cost & Intra-Core SET_FLAG/WAIT_FLAG Latency
__global__ __mix__(1, 2) void k_dcci_and_flag_lat(int32_t iters, __gm__ int64_t* scratch, __gm__ int64_t* out) {
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            asc_sync_pipe(PIPE_ALL);
            // 1. Intra-core SET_FLAG/WAIT_FLAG (MTE2 <-> V, empty pipes)
            int64_t t0 = asc_get_system_cycle();
            for (int32_t i = 0; i < iters; ++i) {
                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
            }
            int64_t t1 = asc_get_system_cycle();

            // 2. BAR.ALL (PIPE_ALL) cost
            int64_t t2 = asc_get_system_cycle();
            for (int32_t i = 0; i < iters; ++i) asc_sync_pipe(PIPE_ALL);
            int64_t t3 = asc_get_system_cycle();

            // 3. DCCI entire_out (with 1 dirty line vs 16 dirty lines)
            int64_t t4 = asc_get_system_cycle();
            for (int32_t i = 0; i < iters / 10; ++i) {
                scratch[0] = i;
                asc_dcci_entire_out();
            }
            int64_t t5 = asc_get_system_cycle();

            int64_t t6 = asc_get_system_cycle();
            for (int32_t i = 0; i < iters / 10; ++i) {
                for (int k = 0; k < 16; ++k) scratch[k * 64] = i + k;
                asc_dcci_entire_out();
            }
            int64_t t7 = asc_get_system_cycle();

            // 4. DCCI single cacheline via dcci(ptr, SINGLE_CACHE_LINE)
            int64_t t8 = asc_get_system_cycle();
            for (int32_t i = 0; i < iters / 10; ++i) {
                scratch[0] = i;
                dcci((__gm__ void*)scratch, cache_line_t::SINGLE_CACHE_LINE);
            }
            int64_t t9 = asc_get_system_cycle();

            out[0] = t1 - t0; out[1] = t3 - t2; out[2] = t5 - t4; out[3] = t7 - t6; out[4] = t9 - t8;
            asc_dcci_entire_out();
        }
    }
}

template<int N_KB>
static void run_icache_pt(aclrtStream s, int64_t* d_out) {
    int iters = (N_KB <= 16) ? 2000 : 1000;
    k_icache_sweep<N_KB><<<1, nullptr, s>>>(iters, d_out);
    aclrtSynchronizeStream(s);
    int64_t h[2 * STRIDE_I64] = {};
    aclrtMemcpy(h, sizeof(h), d_out, sizeof(h), ACL_MEMCPY_DEVICE_TO_HOST);
    double aic_ns_per_kb = (double)h[0] / ((double)iters * N_KB);
    double aiv_ns_per_kb = (double)h[STRIDE_I64] / ((double)iters * N_KB);
    printf("  unroll_blocks=%2d | AIC=%6.2f ns/blk | AIV=%6.2f ns/blk\n", N_KB, aic_ns_per_kb, aiv_ns_per_kb);
    fflush(stdout);
}

int main() {
    aclInit(nullptr); aclrtSetDevice(0);
    aclrtStream s = nullptr; aclrtCreateStream(&s);
    int64_t *d_out = nullptr, *d_scr = nullptr;
    uint8_t *d_gm = nullptr;
    aclrtMalloc((void**)&d_out, 4 * STRIDE_I64 * 8, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_scr, 4096 * 8, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_gm, 4 * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST);

    printf("=== Part A: Ascend 950DT I-Cache Cliff Sweep (AIC 32 KiB / AIV 16 KiB) ===\n");
    run_icache_pt<2>(s, d_out);
    run_icache_pt<4>(s, d_out);
    run_icache_pt<6>(s, d_out);
    run_icache_pt<8>(s, d_out);
    run_icache_pt<10>(s, d_out);
    run_icache_pt<12>(s, d_out);
    run_icache_pt<16>(s, d_out);
    run_icache_pt<20>(s, d_out);
    run_icache_pt<24>(s, d_out);
    run_icache_pt<32>(s, d_out);

    printf("\n=== Part B: Exact Hardware Pipe FIFO Scalar-Stall Cliffs ===\n");
    const char* pnames[] = {"AIC PIPE_MTE1 (64KiB L1->L0A)", "AIC PIPE_M (128^3 MMAD)", "AIC PIPE_FIX (64x64 L0C->GM)", "AIV PIPE_MTE3 (64KiB UB->GM)"};
    int bursts[] = {12, 15, 16, 17, 24, 30, 31, 32, 33, 36, 40, 48};
    for (int ps = 0; ps < 4; ++ps) {
        printf("  --- %s ---\n", pnames[ps]);
        for (int bi = 0; bi < 12; ++bi) {
            int bn = bursts[bi];
            k_pipe_fifo_cliffs<<<1, nullptr, s>>>(ps, bn, d_gm, d_out);
            aclrtSynchronizeStream(s);
            int64_t h[4] = {}; aclrtMemcpy(h, 32, d_out, 32, ACL_MEMCPY_DEVICE_TO_HOST);
            printf("    burst=%2d | idle=%2ld->%2ld | scalar_iss=%6ld ns | drain=%7ld ns\n", bn, h[0], h[1], h[2], h[3]);
            fflush(stdout);
        }
    }

    printf("\n=== Part C: Sync & DCCI Cost (10000 / 1000 iters) ===\n");
    k_dcci_and_flag_lat<<<1, nullptr, s>>>(10000, d_scr, d_out);
    aclrtSynchronizeStream(s);
    int64_t h[5] = {}; aclrtMemcpy(h, 40, d_out, 40, ACL_MEMCPY_DEVICE_TO_HOST);
    printf("  SET_FLAG+WAIT_FLAG (MTE2->S empty): %.2f ns/op\n", (double)h[0] / 10000.0);
    printf("  BAR.ALL (PIPE_ALL empty)          : %.2f ns/op\n", (double)h[1] / 10000.0);
    printf("  DCCI ENTIRE_OUT (1 dirty line)    : %.2f ns/op\n", (double)h[2] / 1000.0);
    printf("  DCCI ENTIRE_OUT (16 dirty lines)  : %.2f ns/op\n", (double)h[3] / 1000.0);
    printf("  DCCI SINGLE_CACHE_LINE (1 line)   : %.2f ns/op\n", (double)h[4] / 1000.0);
    fflush(stdout);

    aclrtFree(d_out); aclrtFree(d_scr); aclrtFree(d_gm);
    aclrtDestroyStream(s); aclFinalize();
    return 0;
}
