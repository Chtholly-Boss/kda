# Measured Numbers — Ascend 950DT (`ascend-node-05-21`, `dav-3510`, CANN `9.3.0-beta.1`)

Hardware: `Ascend950DT_9582` (32 AIC / 64 AIV active, 128 MiB L2, HiZQ 2.0 4.0 TB/s spec, FP16 Cube 432 TFLOPS spec),
compiled with `bisheng -O3 -std=c++17 --npu-arch=dav-3510 --asc-aicore-lang`.
Calibrated timers: **`SYS_CNT = 0.9998 GHz` (`1.000 ns/tick`)**; **AIC/AIV core clock = `1.649 GHz`**.

## 1. Hardware Pipe FIFO Depths (`GET_IQENT.*`) & Mode 4 Sync (`p1_950_arch_and_sync`)

| Core | Pipe / Metric | Measured Hardware Value | Disassembly Opcode |
|---|---|---:|---|
| AIC (`32/32` ok) | `MTE2` / `MTE1` / `CUBE(M)` / `FIX` idle slots | **`16` / `32` / `16` / `32`** | `GET_IQENT.{MTE2,MTE1,M,F}` |
| AIV (`64/64` ok) | `MTE2` / `MTE3` / `VEC(V)` idle slots | **`16` / `16` / `32`** | `GET_IQENT.{MTE2,MTE3,V}` |
| Mix(1,2) Mode 4 | `AIC ↔ AIV0` 1:1 round-trip | **`10.31 ns/rt`** | `SET_INTRA_BLOCK.S` / `WAIT_INTRA_BLOCK.S` |
| Mix(1,2) Mode 4 | `AIC ↔ AIV0+AIV1` (`0/1` + `16/17`) round-trip | **`10.91 ns/rt`** | `SET_INTRA_BLOCK.S` / `WAIT_INTRA_BLOCK.S` |
| Mix(1,2) Mode 4 | 15-deep unconsumed burst (`15× arrive + 15× wait`) | **`45 ns`** (`3.00 ns/op`) | 4-bit counter cap = 15 |

## 2. HiZQ 2.0 HBM Bandwidth & 128 MiB L2 Cache (`p2_950_hbm_l2_modes`, `MTE2 → S` synced)

### 2A. 64-AIV HBM Read Bandwidth vs `MTE2` Chunk Size (`512 MiB`, `NOTALLOC_KEEP`)
| Chunk Size (B) | Device Time (µs) | Wall Time (µs) | Measured BW (GB/s) | % of 4.0 TB/s Spec |
|---:|---:|---:|---:|---:|
| 512 | 375.4 | 396.1 | 1,430.2 | 35.8% |
| 2,048 | 149.4 | 166.5 | 3,594.5 | 89.9% |
| **8,192** | **133.3** | **147.5** | **4,027.9** | **100.7%** |
| **32,768** | **132.8** | **150.7** | **4,043.8** | **101.1%** |
| 65,536 | 133.2 | 147.4 | 4,031.0 | 100.8% |
| 98,304 | 133.3 | 148.4 | 4,026.6 | 100.7% |

### 2B. L2 Cache Capacity Cliff (64 AIVs, `64 KiB` chunk, `NORMAL_PERSISTENT`, 4 reps)
| Footprint (MiB) | 32 | 64 | 96 | 112 | **128** | **160** | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Device time (µs) | 25.5 | 51.0 | 77.1 | 89.8 | **102.7** | **136.5** | 158.0 | 215.3 |
| Measured BW (GB/s) | 5,256.8 | **5,267.9** | 5,220.0 | 5,233.5 | **5,227.1** | **4,914.7** | 5,096.8 | 4,988.2 |

### 2C. L2 Eviction Protection (`CN118871890A` — Hot `64 MiB` + `256 MiB` Thrasher)
| Thrasher `asc_load_l2_cache_mode` | Hot 64 MiB Re-read (µs) | Hot Re-read BW (GB/s) | Thrasher BW (GB/s) | Effect |
|---|---:|---:|---:|---|
| Baseline (no thrasher, L2-hot) | 13.4 | 5,017.4 | — | L2-resident |
| `NORMAL_FIRST_VICTIM` (default) | 17.1 | 3,917.4 | 2,721.6 | Evicted (−22%) |
| `NORMAL_LAST_VICTIM` | 17.1 | 3,930.5 | 2,977.1 | Evicted (−22%) |
| `NORMAL_PERSISTENT` | 15.7 | 4,282.7 | 4,244.6 | Partial eviction (−15%) |
| **`NOTALLOC_KEEP`** | **13.3** | **5,063.6** | 2,540.4 | **100% shielded (`1.29×`)** |
| **`NOTALLOC_DROP`** | **13.3** | **5,043.4** | 2,448.0 | **100% shielded (`1.29×`)** |

### 2D. Single-AIV Cold-Start First-Chunk Latency (`WO2026248402A1`)
| Chunk Size (B) | 256 | 512 | 1,024 | 2,048 | 4,096 | **8,192** | **16,384** | 32,768 | **65,536** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First cold chunk (ns) | 285 | 308 | 308 | 314 | 315 | **332** | **577** | 499 | **807** |
| Steady per chunk (ns) | 21.0 | 22.0 | 24.5 | 30.7 | 42.9 | 67.1 | 117.8 | 233.1 | 414.9 |
| Steady BW (GB/s, 1 AIV) | 12.19 | 23.27 | 41.80 | 66.74 | 95.53 | 122.04 | 139.14 | 140.56 | 157.94 |

## 3. Hardware `MTE2` FIFO Scalar-Stall Cliff (`WO2024131170A1`, `p2` & `p3`, `64 KiB` chunks)

| `burst_N` | `GET_IQENT.MTE2` after | Scalar Issue (ns) | Total Drain (ns) | State |
|---:|---:|---:|---:|---|
| 1 | 16 | 11 | 706 | Absorbed in front-end |
| 15 | 16 | 36 | 6,257 | Front-end full (15 slots) |
| 16 | 15 | 38 | 13,146 | Queueing in 16-slot FIFO |
| 24 | 7 | 45 | 15,288 | Non-blocking |
| 30 | 1 | 55 | 17,679 | 1 FIFO slot left |
| **31** | **0** | **58** | **18,137** | **Last non-blocking issue** |
| **32** | **0** | **372** | **18,401** | **`6.4×` scalar stall cliff!** |
| 33 | 0 | 1,363 | 18,700 | Full MTE2 backpressure |
| 36 | 0 | 4,082 | 19,579 | ~1,000 ns stall / extra op |
| 40 | 0 | 8,581 | 21,192 | ~1,000 ns stall / extra op |

## 4. 1C:2V Direct On-Chip Data Paths & Cube Compute (`p3_950_cv_direct_and_cube`)

| Path / Operation | Measured Performance | Implied Per-Clock (@ `1.649 GHz`) | Patent / Spec Comparison |
|---|---:|---:|---|
| `UB → L1` (`PIPE_MTE3`, 1 AIV, 64 KiB × 500) | **`211.1 GB/s`** | **`128.02 B/clk`** | `100.0%` of `128 B/clk` spec |
| `UB → L1` (`PIPE_MTE3`, **2 AIVs → split L1 halves**) | **`422.3 GB/s`** | **`256.09 B/clk`** | **Exact `2.00×`** (`155,169` vs `155,171 ns`) |
| `L1 → L0A` (`PIPE_MTE1`, 64 KiB × 400) | **`417.5 GB/s`** | `253.2 B/clk` | `98.9%` of `256 B/clk` spec |
| `L1 → L0B` (`PIPE_MTE1`, 64 KiB × 400) | **`417.5 GB/s`** | `253.2 B/clk` | `98.9%` of `256 B/clk` spec |
| Cube FP16 `MMAD.f162f32` (`128×128×128`) | **`310.4 ns/MMAD`** | `13.51 TFLOPS/AIC` | **`432.4 TFLOPS`** (32 AIC = `100.1%` spec) |
| `US11334648B2` `L0A` stationary (`64×64×64`, 400 tiles) | **`56,671 ns`** vs `63,333 ns` | — | **`1.12×` faster** than reload `L0A+L0B` |
| Direct `Fixpipe L0C → UB` (`DUAL_DST_SPLIT_N`) | **`13.9 ns/handoff`** | — | **`9.46×` faster** vs `L0C→GM→UB` (`132.0 ns`) |

## 5. AIV Built-in SIMT Engine: Warp Schedulers, 128 KiB RF Tier & UB 16×16 B Banks (`p4`, `p4c`)

### 5A. 4 Warp Schedulers & 128 KiB RF Tier A/B Proof (`US11397580B2`, 1 AIV)
| Threads (Warps) | `p4` `vf_simt_fma_scale` (**24 regs**, `R0..R23`) | Speedup vs 1w | `p4c` `vf_simt_lowreg` (**10 regs**, `R0..R9`) |
|---:|---:|---:|---:|
| 32 (1w) | `21,796 ns` (`11.75 GFMA/s`, `err=0`) | 1.00× | — |
| 64 (2w) | `20,769 ns` (`24.65 GFMA/s`, `err=0`) | 2.10× | — |
| **128 (4w)** | **`21,984 ns` (`46.58 GFMA/s`, `err=0`)** | **3.96×** | — |
| 256 (8w) | `26,221 ns` (`78.11 GFMA/s`, `err=0`) | 6.65× | `39,259 ns` (`26.08 GFMA/s`, `err=0`) |
| 512 (16w) | `49,252 ns` (`83.16 GFMA/s`, `err=0`) | 7.08× | `58,345 ns` (`35.10 GFMA/s`, `err=0`) |
| **1,024 (32w)** | **`89,930 ns` (`91.09 GFMA/s`, `err=0`)** | **7.75×** | `116,516 ns` (`35.15 GFMA/s`, `err=0`) |
| **2,048 (64w)** | **HUNG / TIMED OUT (`24 > 16` reg tier!)** | — | **`205,797 ns` (`39.81 GFMA/s`, `err=0`)** |

### 5B. SIMT `static __ubuf__` UB Bank-Conflict Stride (`p4c` Test A, 32t, `LDS.b32`, 4 loads × 10,000 iters)
| Stride (`u32`) | Stride (B) | Total Time (ns) | `ns / 4 loads` | Delta vs `stride=1` | Hardware Bank Behavior (`16 × 16 B` banks, 16-lane half-warp) |
|---:|---:|---:|---:|---:|---|
| 1 | 4 | 512,088 | **51.21** | +0.00 | Conflict-free (4 banks/half-warp) |
| 2 | 8 | 511,505 | **51.15** | −0.06 | Conflict-free (8 banks/half-warp) |
| 4 | 16 | 523,653 | **52.37** | +1.16 | Conflict-free (16 banks/half-warp) |
| **8** | **32** | **602,406** | **60.24** | **+9.03** | **2-way bank conflict (+1 pass)** |
| **16** | **64** | **796,350** | **79.64** | **+28.43** | **4-way bank conflict (+3 passes = `3.15×`)** |
| **32** | **128** | **1,184,191** | **118.42** | **+67.21** | **8-way bank conflict (+7 passes = `7.44×`, `2.31×` slower)** |


---

## Round 2 Full-Hierarchy, Arbitration & Native MXFP4 Measurements (`ascend-node-05-21`, `dav-3510`, `r2_p1`–`r2_p5`)

### R2-1. AIC 32 KiB vs AIV 16 KiB I-Cache, Pipe FIFO Cliffs & Sync/DCCI (`r2_p1`)
- **I-Cache Cliff (`unroll_blocks = 2..32`):** `2..24 blocks`: AIC & AIV identical `38.87–39.55 ns/blk`; **`32 blocks`: AIC stays flat `38.84 ns/blk` (32 KiB I$), while AIV jumps `+40.4%` to `54.61 ns/blk` (16 KiB I$ overflow!)**.
- **FIFO Scalar-Stall Cliffs (`GET_IQENT`):**
  - AIC `PIPE_MTE1` (`idle=32`): flat `66–73 ns` up to `burst=36` → **`burst=40: idle=0, 171 ns`** → `burst=48: 1,423 ns`.
  - AIC `PIPE_M` (`idle=16`): flat `35–39 ns` up to `burst=17` → **`burst=24: idle=0, 986 ns`** → `burst=48: 8,436 ns` (`drain = 311.7 ns / 128³ MMAD`).
- **Sync & `DCCI` Costs:** `SET_FLAG+WAIT_FLAG (MTE2→S empty) = 4.24 ns`, `BAR.ALL (empty) = 3.64 ns`, `DCCI ENTIRE_OUT (1 dirty) = 2.42 ns`, **`DCCI ENTIRE_OUT (16 dirty) = 625.38 ns`**, `DCCI SINGLE_CACHE_LINE (1 line) = 197.21 ns`.

### R2-2. Latency Ladder, Stride Hash Collapse, `quad28`, HiZQ 2.0 R/W/Duplex & L2 Pinning (`r2_p2` & `r2_p5`)
- **SIMT Pointer-Chase Latency Ladder (`r2_p2` D, `@1.649 GHz`):**
  - **SIMT L1 D-Cache (`4–96 KiB`):** **`39.41 ns` (`65.0 cyc`)** → **`128 KiB = 74.18 ns` (`122.3 cyc`)** (proves `96 KiB` effective SIMT DCache!).
  - **Shared L2 (`256 KiB – 128.0 MiB`):** **`128.45–130.09 ns` (`211.8–214.5 cyc`)**.
  - **HiZQ 2.0 Main Memory (`192–256 MiB`):** **`255.27–256.64 ns` (`420.9–423.2 cyc`)**.
- **64-AIV Stride / Hash Collapse (`512 B` chunks, `r2_p2` A):**
  - Cold HBM: `512 B = 1,389`, **`1024 B = 1,736 GB/s` (peak, `PA[10]`!)**, `2K = 1,549`, **`4K = 1,080 GB/s` (−38%!)**, `8K–32K = 1,530–1,655`, **`1 MiB = 668.1 GB/s` (2.6× drop!)**.
  - Warm L2: `512 B = 1,829`, `2K = 3,344`, **`4K = 2,583`**, **`64–128 KiB = 4,127–4,128 GB/s`**, `512 KiB = 1,947`, **`1 MiB = 1,009.5 GB/s` (4.1× drop!)**.
- **`quad28` (4-HBM-Stack) vs Contiguous 28 vs All 32 AICs (`r2_p2` B, Cold HBM):**
  - Contiguous `0..27` (`56 AIVs`): `min=102.2, avg=109.8, max=111.8 µs` → **`4,203.5 GB/s`**.
  - **`quad28` (7 of every 8 AICs, `56 AIVs`):** `min=101.5, avg=107.0, max=109.2 µs` → **`4,301.5 GB/s`** (beats BOTH!).
  - All `32 AICs` (`64 AIVs`): `min=103.6, avg=122.9, max=128.9 µs` → **`4,164.2 GB/s`**.
- **Verified 64-AIV HiZQ 2.0 R / W / R+W Duplex (`512 MiB`, `32 KiB` `asc_copy_ub2gm_align`, `tail_byte=0x5A`, `r2_p5` A):**
  - **Read Only:** `133.7 µs` → **`4,014.1 GB/s`**; **Write Only:** `141.6 µs` → **`3,791.5 GB/s`** (`94.5%`); **Read+Write Duplex (`1 GiB`):** `317.0 µs` → **`3,386.7 GB/s` (−15.6% turnaround penalty!)**.
- **`NORMAL_PERSISTENT` + `NOTALLOC_KEEP` L2 Pinning (`r2_p2` C2):** `Hot = 64 / 96 / 112 MiB` under `256 MiB` thrash: `FIRST_VICTIM = 3,897 / 3,911 / 3,706 GB/s` vs **`NOTALLOC_KEEP = 5,052 / 5,169 / 5,184 GB/s` (+39.9% at 112 MiB = 87.5% of L2!)**.

### R2-3. Bit-Exact SIMT UB Subbanks, L1 Dual-AIV & 1C:2V Multi-Master Bus Matrix (`r2_p3` & `r2_p5`, `err=0`)
- **SIMT UB Subbank Matrix (`32t LDS.b32`, `r2_p3` A):** `0 B=47.84`, `4 B=48.34`, `8 B=48.34` (1-way) → `16 B=50.76` (2-way) → `32 B=57.43` (4-way) → `64 B=76.83` (8-way) → **`128 B=115.60`, `256 B=115.61`, `512 B=115.61 ns / 4-loads` (16-way half-warp MAX — proves `256 B` SIMD/SIMT reversal!)**.
- **Dual-AIV `UB→L1` across `L1_delta = 0 B..256 KiB` (`r2_p3` B):** Rock-solid **`421.9–422.3 GB/s` (`256.0 B/clk @ 1.649 GHz`)**.
- **1C:2V Multi-Master Arbitration (`iters=400`, `r2_p3` C + `r2_p5` B/C, all `err=0`):**
  - Solo `AIC MTE2 (64K)` = `159.4 µs` (`164.5 GB/s`); Solo `AIV0 MTE2 (64K)` = `159.2 µs` (`164.6 GB/s`).
  - **Conc `AIC + AIV0 + AIV1 MTE2`:** **`AIC = 476.7 µs (2.991×)`, `AIV0/1 = 397.1 µs (2.49×)`** → **`165.0 GB/s` TOTAL SHARED BIU READ!**
  - Solo `AIV0 MTE2 (32K)` = `80.3 µs` (`163.2 GB/s`); Solo `AIV0 MTE3 (32K, ub2gm_align)` = `62.2 µs` (**`210.8 GB/s = 127.8 B/c`**).
  - **Conc `AIV0 MTE2 + MTE3` (`0x20000`, `0x10000`, `0x10000+256B`):** **`79.94–79.98 µs` (`0.995×`, `327.8 GB/s` full-duplex!)**.
  - Solo `AIC MTE1 L1→L0A` = `62.9 µs` (`416.9 GB/s`); `L1→L0A + L1→L0B` interleaved = **`125.7 µs` (`2.000×` serialized!)**.
  - **Conc `AIC MTE2 + MTE1`:** **`159.0 µs` (`0.998×`, 100% overlap!)**.
  - Solo `Fixpipe L0C→UB SINGLE (16K / 64K)` = `31.6 µs (207.2 GB/s)` / `124.7 µs (210.2 GB/s = 127.5 B/c)`; **`DUAL_DST_SPLIT_N (16K)` = `16.1 µs` (`406.4 GB/s = 246.5 B/c`, `1.963×` faster!)**; `L0C→GM (16K)` = `37.7 µs` (`173.7 GB/s`).
  - **Conc `Fixpipe L0C→UB` + `AIV0 UB→L1`:** **`AIC = 31.6 µs (1.000×)`, `AIV0 = 31.1 µs (1.000×)` (`418.2 GB/s` full-duplex!)**.
  - **Conc `MMAD(128×64×128) + MTE1(pong) + Fixpipe L0C→GM(pong)`:** **`62.21 µs` (`1.0015×` = 99.85% 3-engine overlap!)**.

### R2-4. SIMT Launch, Wave Cliff, Divergence & Native MXFP4 (`r2_p4`)
- **Empty `asc_vf_call<SIMT> + PIPE_V`:** **`121.01 ns/call`** (~200 cyc).
- **SIMT Fine Thread-Tier Sweep (`10 regs`):** `32t=4.20`, `128t=15.02`, `256t=26.29`, `512t=35.09`, **`1024t (32w) = 41.24 GFMA/s` (peak)** → **`1056t (33w) = 32.60 GFMA/s` (−21% partial-wave cliff!)** → `1536t=39.01`, `2048t=38.85 GFMA/s` (all `err=0`).
- **Nested Divergence (`START_DVG`/`END_DVG`, 1 warp):** `depth 0=73.45`, `1=84.88`, `2=103.05`, **`3..5=116.99–117.01 ns/iter`**.
- **Native MXFP4 (`MMAD_MX.e2m1e2m1`, 32 AICs, `err=0`):**
  - **`FP16 asc_mmad (128³)`:** `310.6 ns/op` → **`432.2 TFLOPS`** (`13.51 TF/AIC`, `100.0%`).
  - **`MXFP4 asc_mmad_mx (128×256×128)`:** **`155.3 ns/op` → `1,728.5 TFLOPS` (`4.000×` EXACT FP16!!)**.
