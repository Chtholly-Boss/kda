// p2_950_hbm_l2_modes.cpp — Ascend 950DT (dav-3510) Exact SYS_CNT Calibration, True MTE2->S HBM BW,
// 128 MiB L2 Capacity Cliff, NOTALLOC_KEEP L2 Protection (CN118871890A), Cold-Start Latency (WO2026248402A1),
// and Live GET_IQENT 16-Slot MTE2 FIFO Saturation Cliff (WO2024131170A1)
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#define CANN_ASC_USE_EXPERIMENTAL 1
#include "c_api/asc_simd.h"
#include "c_api/experimental/asc_get_pipe_idle_slot_count.h"

constexpr int STRIDE_I64 = 64; // 512B per core (non-coherent scalar D-Cache isolation)

__aicore__ inline void wait_mte2_on_scalar() {
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

// 1. Calibrate SYS_CNT tick frequency vs host steady_clock (confirmed 1.000 GHz = 1 ns/tick!)
__global__ __mix__(1, 2) void k_clock_cal(int64_t spin_iters, __gm__ int64_t* out) {
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            int64_t c0 = asc_get_system_cycle();
            volatile int64_t x = 1;
            for (int64_t i = 0; i < spin_iters; ++i) x = x * 3 + 1;
            int64_t c1 = asc_get_system_cycle();
            out[0] = c1 - c0;
            out[1] = x;
            asc_dcci_entire_out();
        }
    }
}

// 2. All-64-AIV streaming read kernel with TRUE MTE2 -> PIPE_S completion wait!
__global__ __mix__(1, 2) void k_stream_read(
    __gm__ uint8_t* buf,
    int64_t total_bytes,
    int32_t chunk_bytes,
    int32_t mode_int,
    int32_t reps,
    __gm__ int64_t* out_ns)
{
    if ASC_IS_AIV {
        int64_t tid = block_idx * 2 + asc_get_sub_block_id(); // 0..63
        int64_t per_core = (total_bytes / 64) & ~((int64_t)chunk_bytes - 1);
        __gm__ uint8_t* base = buf + tid * per_core;
        __ubuf__ uint8_t* ub0 = (__ubuf__ uint8_t*)0;
        __ubuf__ uint8_t* ub1 = (__ubuf__ uint8_t*)(112 * 1024);

        asc_load_l2_cache_mode mode = static_cast<asc_load_l2_cache_mode>(mode_int);
        int64_t n_chunks = per_core / chunk_bytes;

        asc_sync_pipe(PIPE_ALL);
        int64_t t0 = asc_get_system_cycle();

        for (int32_t r = 0; r < reps; ++r) {
            for (int64_t k = 0; k < n_chunks; ++k) {
                __ubuf__ uint8_t* dst = (k & 1) ? ub1 : ub0;
                asc_copy_gm2ub_align(
                    dst, base + k * chunk_bytes,
                    1, (uint32_t)chunk_bytes,
                    0, 0, false, mode, 0, 0);
            }
        }
        // CRITICAL: pipe_barrier(PIPE_MTE2) does NOT stall PIPE_S! Must sync MTE2 -> S!
        wait_mte2_on_scalar();
        int64_t t1 = asc_get_system_cycle();

        out_ns[tid * STRIDE_I64] = t1 - t0;
        asc_dcci_entire_out();
    }
}

// 3. Single-AIV true cold-start first-chunk latency vs chunk size (WO2026248402A1)
__global__ __mix__(1, 2) void k_cold_chunk(
    __gm__ uint8_t* buf, int32_t chunk_bytes, int32_t n_chunks, __gm__ int64_t* out)
{
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            __ubuf__ uint8_t* ub0 = (__ubuf__ uint8_t*)0;
            asc_sync_pipe(PIPE_ALL);

            int64_t t0 = asc_get_system_cycle();
            asc_copy_gm2ub_align(ub0, buf, 1, (uint32_t)chunk_bytes, 0, 0, false,
                                 asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
            wait_mte2_on_scalar();
            int64_t t1 = asc_get_system_cycle();

            int64_t t2 = asc_get_system_cycle();
            for (int32_t k = 0; k < n_chunks; ++k) {
                asc_copy_gm2ub_align(ub0, buf + (int64_t)(k + 1) * chunk_bytes,
                                     1, (uint32_t)chunk_bytes, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
            }
            wait_mte2_on_scalar();
            int64_t t3 = asc_get_system_cycle();

            out[0] = t1 - t0;
            out[1] = t3 - t2;
            asc_dcci_entire_out();
        }
    }
}

// 4. Hardware 16-Slot MTE2 FIFO Queue Saturation Cliff (WO2024131170A1 + GET_IQENT.MTE2!)
// Issues `burst_n` back-to-back 64 KiB MTE2 loads and times ONLY Scalar issue time (before waiting) + reads GET_IQENT!
__global__ __mix__(1, 2) void k_fifo_cliff(
    __gm__ uint8_t* buf, int32_t burst_n, __gm__ int64_t* out)
{
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            __ubuf__ uint8_t* ub0 = (__ubuf__ uint8_t*)0;
            asc_sync_pipe(PIPE_ALL);
            int64_t idle_before = asc_get_pipe_mte2_idle_slot_count();

            int64_t t0 = asc_get_system_cycle();
            for (int32_t k = 0; k < burst_n; ++k) {
                asc_copy_gm2ub_align(ub0, buf + (int64_t)k * 65536, 1, 65536, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
            }
            int64_t t1 = asc_get_system_cycle(); // Scalar-only issue time (stalls ONLY if 16-slot FIFO fills!)
            int64_t idle_after = asc_get_pipe_mte2_idle_slot_count();

            wait_mte2_on_scalar();
            int64_t t2 = asc_get_system_cycle(); // Full MTE2 drain time
            int64_t idle_drained = asc_get_pipe_mte2_idle_slot_count();

            out[0] = idle_before;
            out[1] = idle_after;
            out[2] = idle_drained;
            out[3] = t1 - t0; // scalar issue ns
            out[4] = t2 - t0; // total drain ns
            asc_dcci_entire_out();
        }
    }
}

#define CHECK_ACL(expr) do { aclError e = (expr); if (e != ACL_SUCCESS) { printf("ACL ERR %d at line %d\n", (int)e, __LINE__); return 1; } } while (0)

static double run_stream(aclrtStream s, uint8_t* d_buf, int64_t bytes, int32_t chunk,
                         asc_load_l2_cache_mode mode, int32_t reps, int64_t* d_ns,
                         double tick_ghz, double* out_wall_us, double* out_dev_us) {
    auto t0 = std::chrono::steady_clock::now();
    k_stream_read<<<32, nullptr, s>>>(d_buf, bytes, chunk, (int32_t)mode, reps, d_ns);
    aclrtSynchronizeStream(s);
    auto t1 = std::chrono::steady_clock::now();
    double wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    int64_t h_ns[64 * STRIDE_I64];
    aclrtMemcpy(h_ns, sizeof(h_ns), d_ns, sizeof(h_ns), ACL_MEMCPY_DEVICE_TO_HOST);
    int64_t max_t = 0;
    for (int i = 0; i < 64; ++i) {
        if (h_ns[i * STRIDE_I64] > max_t) max_t = h_ns[i * STRIDE_I64];
    }
    double dev_us = (double)max_t / (tick_ghz * 1000.0);
    if (out_wall_us) *out_wall_us = wall_us;
    if (out_dev_us) *out_dev_us = dev_us;
    double total_gb = (double)bytes * reps / 1e9;
    return total_gb / (dev_us * 1e-6);
}

int main() {
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream s = nullptr;
    CHECK_ACL(aclrtCreateStream(&s));

    int64_t* d_ns = nullptr;
    CHECK_ACL(aclrtMalloc((void**)&d_ns, 64 * STRIDE_I64 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));

    k_clock_cal<<<1, nullptr, s>>>(1000000LL, d_ns);
    CHECK_ACL(aclrtSynchronizeStream(s));
    auto t0 = std::chrono::steady_clock::now();
    k_clock_cal<<<1, nullptr, s>>>(20000000LL, d_ns);
    CHECK_ACL(aclrtSynchronizeStream(s));
    auto t1 = std::chrono::steady_clock::now();
    int64_t h_cal[4] = {};
    CHECK_ACL(aclrtMemcpy(h_cal, sizeof(h_cal), d_ns, sizeof(h_cal), ACL_MEMCPY_DEVICE_TO_HOST));
    double cal_s = std::chrono::duration<double>(t1 - t0).count();
    double tick_ghz = (double)h_cal[0] / (cal_s * 1e9);
    printf("=== Part 1: SYS_CNT Calibration ===\n");
    printf("  d_ticks = %ld, wall = %.4f s -> SYS_CNT rate = %.4f GHz (1 tick = %.3f ns)\n",
           h_cal[0], cal_s, tick_ghz, 1.0 / tick_ghz);

    const int64_t SZ_BIG = 512LL * 1024 * 1024;
    const int64_t SZ_HOT = 64LL * 1024 * 1024;
    const int64_t SZ_STREAM = 256LL * 1024 * 1024;
    uint8_t *d_big = nullptr, *d_hot = nullptr, *d_stream = nullptr;
    CHECK_ACL(aclrtMalloc((void**)&d_big, SZ_BIG, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void**)&d_hot, SZ_HOT, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void**)&d_stream, SZ_STREAM, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemset(d_big, SZ_BIG, 1, SZ_BIG));
    CHECK_ACL(aclrtMemset(d_hot, SZ_HOT, 2, SZ_HOT));
    CHECK_ACL(aclrtMemset(d_stream, SZ_STREAM, 3, SZ_STREAM));
    CHECK_ACL(aclrtSynchronizeStream(s));

    // --- Part 2: True MTE2->S HiZQ 2.0 HBM Read BW vs Chunk Size ---
    printf("\n=== Part 2: True 64-AIV HiZQ 2.0 HBM Read BW vs MTE2 Chunk Size (512 MiB, MTE2->S synced) ===\n");
    printf("  %-10s  %-10s  %-10s  %-10s\n", "chunk_B", "dev_us", "wall_us", "BW_GB/s");
    int chunks[] = {512, 2048, 8192, 32768, 65536, 98304};
    for (int ch : chunks) {
        double wus = 0, dus = 0;
        double gbps = run_stream(s, d_big, SZ_BIG, ch, asc_load_l2_cache_mode::NOTALLOC_KEEP, 1, d_ns, tick_ghz, &wus, &dus);
        printf("  %-10d  %-10.1f  %-10.1f  %-10.1f\n", ch, dus, wus, gbps);
    }

    // --- Part 3: True 128 MiB L2 Cache Capacity Cliff ---
    printf("\n=== Part 3: True L2 Cache Capacity Cliff (64 AIVs, 64KiB chunk, NORMAL_PERSISTENT, 4 reps) ===\n");
    printf("  %-10s  %-10s  %-10s\n", "size_MiB", "dev_us", "BW_GB/s");
    int64_t sizes_mb[] = {32, 64, 96, 112, 128, 160, 192, 256};
    for (int64_t mb : sizes_mb) {
        int64_t sz = mb * 1024 * 1024;
        run_stream(s, d_big, sz, 65536, asc_load_l2_cache_mode::NORMAL_PERSISTENT, 1, d_ns, tick_ghz, nullptr, nullptr);
        double wus = 0, dus = 0;
        double gbps = run_stream(s, d_big, sz, 65536, asc_load_l2_cache_mode::NORMAL_PERSISTENT, 4, d_ns, tick_ghz, &wus, &dus);
        printf("  %-10ld  %-10.1f  %-10.1f\n", mb, dus, gbps);
    }

    // --- Part 4: True L2 Eviction Protection (CN118871890A + CN119292962B) ---
    printf("\n=== Part 4: True L2 Eviction Protection — Hot 64 MiB + 256 MiB Stream Thrasher ===\n");
    run_stream(s, d_hot, SZ_HOT, 65536, asc_load_l2_cache_mode::NORMAL_PERSISTENT, 2, d_ns, tick_ghz, nullptr, nullptr);
    double dus_base = 0;
    double bw_base = run_stream(s, d_hot, SZ_HOT, 65536, asc_load_l2_cache_mode::NORMAL_PERSISTENT, 1, d_ns, tick_ghz, nullptr, &dus_base);
    printf("  Baseline hot 64 MiB (L2-hot)                 : %6.1f us  (%7.1f GB/s)\n", dus_base, bw_base);

    const char* mnames[] = {"NORMAL_FIRST_VICTIM (default)", "NORMAL_LAST_VICTIM", "NORMAL_PERSISTENT", "NOTALLOC_KEEP (bypass!)", "NOTALLOC_DROP"};
    asc_load_l2_cache_mode modes[] = {
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
        asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
        asc_load_l2_cache_mode::NORMAL_PERSISTENT,
        asc_load_l2_cache_mode::NOTALLOC_KEEP,
        asc_load_l2_cache_mode::NOTALLOC_DROP,
    };
    for (int i = 0; i < 5; ++i) {
        run_stream(s, d_hot, SZ_HOT, 65536, asc_load_l2_cache_mode::NORMAL_PERSISTENT, 2, d_ns, tick_ghz, nullptr, nullptr);
        double dus_str = 0;
        double bw_str = run_stream(s, d_stream, SZ_STREAM, 65536, modes[i], 1, d_ns, tick_ghz, nullptr, &dus_str);
        double dus_re = 0;
        double bw_re = run_stream(s, d_hot, SZ_HOT, 65536, asc_load_l2_cache_mode::NORMAL_PERSISTENT, 1, d_ns, tick_ghz, nullptr, &dus_re);
        printf("  Thrash %-30s -> hot re-read: %6.1f us (%7.1f GB/s) | stream: %6.1f GB/s\n",
               mnames[i], dus_re, bw_re, bw_str);
    }

    // --- Part 5: Single-AIV True Cold-Start First-Chunk Latency (WO2026248402A1) ---
    printf("\n=== Part 5: Single-AIV True Cold-Start First-Chunk Latency (WO2026248402A1) ===\n");
    printf("  %-10s  %-14s  %-14s  %-12s\n", "chunk_B", "first_cold_ns", "steady_ns/chk", "steady_GB/s");
    int cchunks[] = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
    for (int ch : cchunks) {
        run_stream(s, d_stream, SZ_STREAM, 65536, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 1, d_ns, tick_ghz, nullptr, nullptr);
        int n_ch = 16;
        k_cold_chunk<<<1, nullptr, s>>>(d_big + (int64_t)ch * 64, ch, n_ch, d_ns);
        CHECK_ACL(aclrtSynchronizeStream(s));
        int64_t r[2] = {};
        CHECK_ACL(aclrtMemcpy(r, sizeof(r), d_ns, sizeof(r), ACL_MEMCPY_DEVICE_TO_HOST));
        double steady = (double)r[1] / n_ch;
        printf("  %-10d  %-14ld  %-14.1f  %-12.2f\n", ch, r[0], steady, (double)ch / steady);
    }

    // --- Part 6: Hardware 16-Slot MTE2 FIFO Saturation Cliff (WO2024131170A1 + GET_IQENT) ---
    printf("\n=== Part 6: Hardware 16-Slot MTE2 FIFO Saturation Cliff (64 KiB chunks, GET_IQENT.MTE2) ===\n");
    printf("  %-8s  %-12s  %-12s  %-12s  %-14s  %-14s\n", "burst_N", "idle_before", "idle_after", "idle_drain", "scalar_iss_ns", "total_drain_ns");
    int bursts[] = {1, 4, 8, 12, 15, 16, 17, 18, 20, 24};
    for (int bn : bursts) {
        run_stream(s, d_stream, SZ_STREAM, 65536, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 1, d_ns, tick_ghz, nullptr, nullptr);
        k_fifo_cliff<<<1, nullptr, s>>>(d_big, bn, d_ns);
        CHECK_ACL(aclrtSynchronizeStream(s));
        int64_t r[5] = {};
        CHECK_ACL(aclrtMemcpy(r, sizeof(r), d_ns, sizeof(r), ACL_MEMCPY_DEVICE_TO_HOST));
        printf("  %-8d  %-12ld  %-12ld  %-12ld  %-14ld  %-14ld\n", bn, r[0], r[1], r[2], r[3], r[4]);
    }

    aclrtFree(d_big); aclrtFree(d_hot); aclrtFree(d_stream); aclrtFree(d_ns);
    aclrtDestroyStream(s);
    aclFinalize();
    return 0;
}
