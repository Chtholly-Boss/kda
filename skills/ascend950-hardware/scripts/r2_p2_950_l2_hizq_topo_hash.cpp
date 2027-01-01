// r2_p2_950_l2_hizq_topo_hash.cpp — Ascend 950DT (dav-3510)
//   Part A: L2 & HiZQ 2.0 Power-of-2 Stride / Hash Collapse Sweep (128 B .. 1 MiB -> tests PA[10] & slice/channel hash!)
//   Part B: 64-AIV & 32-AIC Spatial NUMA/HBM Affinity + `quad28` (4-HBM-Stack) vs Contiguous 28-Core Test
//   Part C: Full-Chip HiZQ 2.0 Read vs Write vs R+W Duplex BW + `NORMAL_PERSISTENT` Way-Pinning Cap (50%/75%/90% of 128 MiB)
//   Part D: SIMT Pointer-Chase Latency Ladder (4 KiB .. 256 MiB -> SIMT DCache hit, L2 hit, HiZQ 2.0 cold miss!)
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
#include "acl/acl.h"
#include "c_api/asc_simd.h"
#include "simt_api/asc_simt.h"

constexpr int STRIDE_I64 = 64; // 512 B per-core scalar D-Cache isolation

// Flush 256 MiB L2 (all 64 AIVs writing 256 MiB)
__global__ __mix__(1, 2) void k_flush_l2(__gm__ uint8_t* flush_buf, int64_t bytes) {
    if ASC_IS_AIV {
        int64_t aiv = block_idx * 2 + asc_get_sub_block_id();
        int64_t per = bytes / 64;
        int64_t base = aiv * per;
        for (int64_t off = 0; off < per; off += 65536) {
            asc_copy_ub2gm(flush_buf + base + off, (__ubuf__ void*)0, 65536);
        }
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
}

// Part A: All 64 AIVs reading 512 B chunks at stride `stride_b` (tests PA[10]=1024B & slice/channel camping!)
__global__ __mix__(1, 2) void k_stride_hash_sweep(
    __gm__ uint8_t* src, int64_t buf_mask, int64_t stride_b, int32_t iters, int32_t l2_mode, __gm__ int64_t* out)
{
    if ASC_IS_AIV {
        int64_t aiv = block_idx * 2 + asc_get_sub_block_id();
        asc_load_l2_cache_mode mode = (l2_mode == 0)
            ? asc_load_l2_cache_mode::NORMAL_PERSISTENT
            : asc_load_l2_cache_mode::NOTALLOC_KEEP;
        asc_sync_pipe(PIPE_ALL);
        int64_t t0 = asc_get_system_cycle();
        int64_t off = (aiv * stride_b) & buf_mask;
        int64_t step = 64 * stride_b;
        for (int32_t i = 0; i < iters; ++i) {
            __ubuf__ uint8_t* dst = (__ubuf__ uint8_t*)((i & 15) * 512);
            asc_copy_gm2ub_align(dst, src + off, 1, 512, 0, 0, false, mode, 0, 0);
            off = (off + step) & buf_mask;
        }
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        int64_t t1 = asc_get_system_cycle();
        out[aiv * STRIDE_I64] = t1 - t0;
        asc_dcci_entire_out();
    }
}

// Part B: `quad28` (skipping blocks 7,15,23,31) vs contiguous `0..27` vs all 32 blocks (64 AIVs)
__global__ __mix__(1, 2) void k_quad28_vs_contig(
    __gm__ uint8_t* src, int64_t bytes_per_blk, int32_t mode, __gm__ int64_t* out)
{
    if ASC_IS_AIV {
        int64_t blk = block_idx;
        int64_t sub = asc_get_sub_block_id();
        bool active = true;
        int64_t logical_blk = blk;
        if (mode == 0) { // contiguous 0..27
            active = (blk < 28);
            logical_blk = blk;
        } else if (mode == 1) { // quad28: 7 of every 8 AICs (skip 7, 15, 23, 31)
            active = ((blk & 7) != 7);
            logical_blk = (blk >> 3) * 7 + (blk & 7);
        }
        if (!active) return;
        int64_t aiv_logical = logical_blk * 2 + sub;
        int64_t per_aiv = bytes_per_blk / 2;
        int64_t base = aiv_logical * per_aiv;
        asc_sync_pipe(PIPE_ALL);
        int64_t t0 = asc_get_system_cycle();
        for (int64_t off = 0; off < per_aiv; off += 65536) {
            __ubuf__ uint8_t* dst = (__ubuf__ uint8_t*)(((off >> 16) & 1) * 65536);
            asc_copy_gm2ub_align(dst, src + base + off, 1, 65536, 0, 0, false,
                                 asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        int64_t t1 = asc_get_system_cycle();
        out[(blk * 2 + sub) * STRIDE_I64] = t1 - t0;
        asc_dcci_entire_out();
    }
}

// Part C1: Full-Chip HiZQ 2.0 Read vs Write vs R+W Duplex (64 AIVs, 512 MiB)
__global__ __mix__(1, 2) void k_hizq_rw_duplex(
    __gm__ uint8_t* src, __gm__ uint8_t* dst, int64_t total_bytes, int32_t rw_mode, __gm__ int64_t* out)
{
    if ASC_IS_AIV {
        int64_t aiv = block_idx * 2 + asc_get_sub_block_id();
        int64_t per = (total_bytes / 64) & ~65535LL;
        int64_t base = aiv * per;
        asc_sync_pipe(PIPE_ALL);
        int64_t t0 = asc_get_system_cycle();
        if (rw_mode == 0) { // Read only (GM->UB)
            for (int64_t off = 0; off < per; off += 65536) {
                asc_copy_gm2ub_align((__ubuf__ uint8_t*)(((off >> 16) & 1) * 65536), src + base + off, 1, 65536,
                                     0, 0, false, asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        } else if (rw_mode == 1) { // Write only (UB->GM)
            for (int64_t off = 0; off < per; off += 65536) {
                asc_copy_ub2gm(dst + base + off, (__ubuf__ void*)(((off >> 16) & 1) * 65536), 65536);
            }
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        } else { // Concurrent Read + Write (MTE2 + MTE3 on disjoint UB halves!)
            for (int64_t off = 0; off < per; off += 65536) {
                int64_t s_off = ((off >> 16) & 1) * 65536;
                asc_copy_gm2ub_align((__ubuf__ uint8_t*)s_off, src + base + off, 1, 65536,
                                     0, 0, false, asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
                asc_copy_ub2gm(dst + base + off, (__ubuf__ void*)(131072 + s_off), 65536);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID1);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID1);
        }
        int64_t t1 = asc_get_system_cycle();
        out[aiv * STRIDE_I64] = t1 - t0;
        asc_dcci_entire_out();
    }
}

// Part C2: NORMAL_PERSISTENT L2 Way-Pinning Cap (prime hot_mb with PERSISTENT, thrash 256 MiB with FIRST_VICTIM, re-read hot)
__global__ __mix__(1, 2) void k_l2_stream_mode(
    __gm__ uint8_t* buf, int64_t bytes, int32_t mode_id, int32_t reps, __gm__ int64_t* out)
{
    if ASC_IS_AIV {
        int64_t aiv = block_idx * 2 + asc_get_sub_block_id();
        int64_t per = (bytes / 64) & ~65535LL;
        int64_t base = aiv * per;
        asc_load_l2_cache_mode m = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
        if (mode_id == 1) m = asc_load_l2_cache_mode::NORMAL_PERSISTENT;
        else if (mode_id == 2) m = asc_load_l2_cache_mode::NOTALLOC_KEEP;
        asc_sync_pipe(PIPE_ALL);
        int64_t t0 = asc_get_system_cycle();
        for (int32_t r = 0; r < reps; ++r) {
            for (int64_t off = 0; off < per; off += 65536) {
                asc_copy_gm2ub_align((__ubuf__ uint8_t*)(((off >> 16) & 1) * 65536), buf + base + off, 1, 65536, 0, 0, false, m, 0, 0);
            }
        }
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        int64_t t1 = asc_get_system_cycle();
        out[aiv * STRIDE_I64] = t1 - t0;
        asc_dcci_entire_out();
    }
}

// Part D: SIMT Pointer-Chase Latency Ladder (4 KiB .. 256 MiB -> SIMT DCache, L2, HiZQ 2.0!)
__simt_vf__ void vf_simt_pchase(__gm__ uint64_t* arr, __gm__ uint64_t* sink, int32_t warmup, int32_t steps) {
    if (threadIdx.x == 0) {
        uint64_t idx = 0;
        for (int32_t i = 0; i < warmup; ++i) idx = arr[idx];
        for (int32_t i = 0; i < steps; ++i) idx = arr[idx];
        sink[0] = idx;
    }
}

__global__ __mix__(1, 2) void k_simt_pchase_wrap(
    __gm__ uint64_t* arr, __gm__ uint64_t* sink, int32_t warmup, int32_t steps, __gm__ int64_t* out)
{
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            asc_sync_pipe(PIPE_ALL);
            asc_vf_call<vf_simt_pchase>(dim3(32, 1, 1), arr, sink, warmup, 0);
            asc_sync_pipe(PIPE_ALL);
            int64_t t0 = asc_get_system_cycle();
            asc_vf_call<vf_simt_pchase>(dim3(32, 1, 1), arr, sink, 0, steps);
            asc_sync_pipe(PIPE_ALL);
            int64_t t1 = asc_get_system_cycle();
            out[0] = t1 - t0;
            asc_dcci_entire_out();
        }
    }
}

static void build_sattolo(std::vector<uint64_t>& arr, size_t n_nodes, size_t stride_u64) {
    std::vector<size_t> perm(n_nodes);
    for (size_t i = 0; i < n_nodes; ++i) perm[i] = i;
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ n_nodes;
    for (size_t i = n_nodes; i > 1; --i) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        size_t j = (rng * 2685821657736338717ULL) % (i - 1);
        std::swap(perm[i - 1], perm[j]);
    }
    for (size_t i = 0; i < n_nodes; ++i) arr[perm[i] * stride_u64] = perm[(i + 1) % n_nodes] * stride_u64;
}

static double max_ns_64(int64_t* d_out, int count = 64) {
    int64_t h[64 * STRIDE_I64] = {};
    aclrtMemcpy(h, sizeof(h), d_out, sizeof(h), ACL_MEMCPY_DEVICE_TO_HOST);
    int64_t mx = 0;
    for (int i = 0; i < count; ++i) if (h[i * STRIDE_I64] > mx) mx = h[i * STRIDE_I64];
    return (double)mx;
}

int main() {
    aclInit(nullptr); aclrtSetDevice(0);
    aclrtStream s = nullptr; aclrtCreateStream(&s);
    int64_t *d_out = nullptr;
    uint8_t *d_src = nullptr, *d_dst = nullptr, *d_flush = nullptr;
    uint64_t *d_sink = nullptr;
    aclrtMalloc((void**)&d_out, 64 * STRIDE_I64 * 8, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_src, 512ULL * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_dst, 512ULL * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_flush, 256ULL * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&d_sink, 512, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(d_src, 512ULL * 1024 * 1024, 1, 512ULL * 1024 * 1024);

    // --- PART A: L2 & HiZQ 2.0 Stride / Hash Collapse Sweep (PA[10] = 1024 B!) ---
    printf("=== Part A: 64-AIV Stride / Hash Collapse Sweep (512 B chunks, 256 MiB cold HBM vs 64 MiB warm L2) ===\n");
    int64_t strides[] = {512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576};
    int iters_a = 1024;
    double bytes_a = 64.0 * iters_a * 512.0; // 32 MiB
    int64_t mask_cold = (256ULL * 1024 * 1024) - 512;
    int64_t mask_warm = (64ULL * 1024 * 1024) - 512;
    for (int i = 0; i < 12; ++i) {
        int64_t st = strides[i];
        k_flush_l2<<<32, nullptr, s>>>(d_flush, 256ULL * 1024 * 1024);
        k_stride_hash_sweep<<<32, nullptr, s>>>(d_src, mask_cold, st, iters_a, 1, d_out);
        aclrtSynchronizeStream(s);
        double ns_cold = max_ns_64(d_out);

        // Warm 64 MiB first
        k_l2_stream_mode<<<32, nullptr, s>>>(d_src, 64ULL * 1024 * 1024, 1, 2, d_out);
        k_stride_hash_sweep<<<32, nullptr, s>>>(d_src, mask_warm, st, iters_a, 0, d_out);
        aclrtSynchronizeStream(s);
        double ns_warm = max_ns_64(d_out);

        printf("  stride=%7ld B | Cold_HBM=%6.1f GB/s (%5.1f us) | Warm_L2=%6.1f GB/s (%5.1f us)\n",
               st, bytes_a / ns_cold, ns_cold / 1000.0, bytes_a / ns_warm, ns_warm / 1000.0);
        fflush(stdout);
    }

    // --- PART B: quad28 (4 HBM stacks x 7/8) vs contiguous 28 cores vs full 32 cores ---
    printf("\n=== Part B: `quad28` (4-HBM-Stack Balanced) vs Contiguous 0..27 vs Full 32 AICs (Cold HBM) ===\n");
    const char* qnames[] = {"Contiguous 28 AICs (0..27)", "quad28 (7 of every 8 AICs)", "All 32 AICs (0..31)"};
    int64_t bytes_per_blk = 16ULL * 1024 * 1024; // 16 MiB/AIC -> 448 MiB (28) / 512 MiB (32)
    for (int m = 0; m < 3; ++m) {
        aclrtMemset(d_out, 64 * STRIDE_I64 * 8, 0, 64 * STRIDE_I64 * 8);
        k_flush_l2<<<32, nullptr, s>>>(d_flush, 256ULL * 1024 * 1024);
        k_quad28_vs_contig<<<32, nullptr, s>>>(d_src, bytes_per_blk, m, d_out);
        aclrtSynchronizeStream(s);
        int64_t h[64 * STRIDE_I64] = {};
        aclrtMemcpy(h, sizeof(h), d_out, sizeof(h), ACL_MEMCPY_DEVICE_TO_HOST);
        int64_t mx = 0, mn = 1LL << 60, sum = 0; int cnt = 0;
        for (int i = 0; i < 64; ++i) {
            int64_t v = h[i * STRIDE_I64];
            if (v > 0) { mx = std::max(mx, v); mn = std::min(mn, v); sum += v; cnt++; }
        }
        double tot_b = (double)(cnt / 2) * (double)bytes_per_blk;
        printf("  %-28s (%2d AIVs): min=%5.1f avg=%5.1f max=%5.1f us | agg_BW=%6.1f GB/s\n",
               qnames[m], cnt, mn / 1000.0, (double)sum / (cnt * 1000.0), mx / 1000.0, tot_b / (double)mx);
        fflush(stdout);
    }

    // --- PART C1: HiZQ 2.0 Read vs Write vs R+W Duplex ---
    printf("\n=== Part C1: Full-Chip HiZQ 2.0 Read vs Write vs R+W Duplex (64 AIVs, 512 MiB) ===\n");
    const char* rwn[] = {"Read Only  (512 MiB)", "Write Only (512 MiB)", "Read+Write (512+512 MiB)"};
    double rwb[] = {512.0 * 1048576.0, 512.0 * 1048576.0, 1024.0 * 1048576.0};
    for (int m = 0; m < 3; ++m) {
        k_flush_l2<<<32, nullptr, s>>>(d_flush, 256ULL * 1024 * 1024);
        k_hizq_rw_duplex<<<32, nullptr, s>>>(d_src, d_dst, 512ULL * 1024 * 1024, m, d_out);
        aclrtSynchronizeStream(s);
        double ns = max_ns_64(d_out);
        printf("  %-26s: %6.1f us -> %6.1f GB/s\n", rwn[m], ns / 1000.0, rwb[m] / ns);
        fflush(stdout);
    }

    // --- PART C2: NORMAL_PERSISTENT Way-Pinning Cap (64 / 96 / 112 MiB hot + 256 MiB FIRST_VICTIM thrasher) ---
    printf("\n=== Part C2: NORMAL_PERSISTENT Way-Pinning Cap (Hot 64/96/112 MiB vs 256 MiB Thrasher) ===\n");
    int hot_mbs[] = {64, 96, 112};
    for (int hi = 0; hi < 3; ++hi) {
        int64_t hb = (int64_t)hot_mbs[hi] * 1024 * 1024;
        // Prime with NORMAL_PERSISTENT
        k_l2_stream_mode<<<32, nullptr, s>>>(d_src, hb, 1, 2, d_out);
        aclrtSynchronizeStream(s);
        double base_ns = max_ns_64(d_out) / 2.0;
        // Thrash with NORMAL_FIRST_VICTIM (256 MiB)
        k_l2_stream_mode<<<32, nullptr, s>>>(d_dst, 256ULL * 1024 * 1024, 0, 1, d_out);
        // Re-read hot
        k_l2_stream_mode<<<32, nullptr, s>>>(d_src, hb, 1, 1, d_out);
        aclrtSynchronizeStream(s);
        double after_fv = max_ns_64(d_out);
        // Re-prime, thrash with NOTALLOC_KEEP, re-read hot
        k_l2_stream_mode<<<32, nullptr, s>>>(d_src, hb, 1, 2, d_out);
        k_l2_stream_mode<<<32, nullptr, s>>>(d_dst, 256ULL * 1024 * 1024, 2, 1, d_out);
        k_l2_stream_mode<<<32, nullptr, s>>>(d_src, hb, 1, 1, d_out);
        aclrtSynchronizeStream(s);
        double after_na = max_ns_64(d_out);
        printf("  Hot=%3d MiB | Base=%.1f GB/s | After FIRST_VICTIM=%.1f GB/s | After NOTALLOC_KEEP=%.1f GB/s\n",
               hot_mbs[hi], (double)hb / base_ns, (double)hb / after_fv, (double)hb / after_na);
        fflush(stdout);
    }

    // --- PART D: SIMT Pointer-Chase Latency Ladder (4 KiB .. 256 MiB) ---
    printf("\n=== Part D: SIMT Pointer-Chase Latency Ladder (128 B / 1024 B stride -> DCache, L2, HiZQ 2.0) ===\n");
    int pchase_kbs[] = {4, 16, 32, 48, 64, 96, 128, 256, 1024, 16384, 65536, 114688, 131072, 196608, 262144};
    for (int i = 0; i < 15; ++i) {
        size_t kb = (size_t)pchase_kbs[i];
        size_t stride_b = (kb >= 16384) ? 1024 : 128;
        size_t n_u64 = kb * 1024 / 8;
        size_t n_nodes = kb * 1024 / stride_b;
        std::vector<uint64_t> h(n_u64, 0);
        build_sattolo(h, n_nodes, stride_b / 8);
        aclrtMemcpy(d_src, n_u64 * 8, h.data(), n_u64 * 8, ACL_MEMCPY_HOST_TO_DEVICE);
        int steps = (kb >= 65536) ? 4096 : 8192;
        int warm  = (kb <= 131072) ? std::min((int)n_nodes * 2, 16384) : 1024;
        k_simt_pchase_wrap<<<1, nullptr, s>>>((uint64_t*)d_src, d_sink, warm, steps, d_out);
        aclrtSynchronizeStream(s);
        int64_t cyc = 0; aclrtMemcpy(&cyc, 8, d_out, 8, ACL_MEMCPY_DEVICE_TO_HOST);
        printf("  size=%7zu KiB (%6.2f MiB) | %.2f ns/load (%.1f cyc @1.649GHz)\n",
               kb, kb / 1024.0, (double)cyc / steps, ((double)cyc / steps) * 1.649);
        fflush(stdout);
    }

    aclrtFree(d_out); aclrtFree(d_src); aclrtFree(d_dst); aclrtFree(d_flush); aclrtFree(d_sink);
    aclrtDestroyStream(s); aclFinalize();
    return 0;
}
