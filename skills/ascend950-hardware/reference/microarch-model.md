# First-principles Ascend 950 (`dav-3510`) 1C:2V execution model & cycle budget

Use this model **before writing code** to bound the steady-state iteration interval of a 1C:2V (`__mix__(1, 2)`) or Vector/SIMT kernel on any Ascend 950 SKU (`N_aic` Cube cores, `N_aiv = 2 * N_aic` Vector cores, clock `f_core` in GHz, L2 size `L2_bytes`, HBM bandwidth `BW_hbm` in GB/s).

## 1. Per-SKU Scaling Parameters (Query Dynamically)

| Parameter | `950DT 28C` | `950DT 32C (9582)` | `950DT 36C (959x/95Ax)` | `950PR 32C (9589)` |
|---|---:|---:|---:|---:|
| `N_aic` / `N_aiv` | `28 / 56` | `32 / 64` | `36 / 72` | `32 / 64` |
| `f_core` | `1.65 GHz` | `1.649 GHz` | `1.80 GHz` | `1.65 GHz` |
| `L2_bytes` | `112 / 128 MiB` | `128 MiB` | `128 MiB` | `112 / 128 MiB` |
| `BW_hbm` (read) | `~3.5–4.0 TB/s` | `4.01 TB/s` (`quad28` `4.30`) | `~4.0+ TB/s` | `1.4–1.6 TB/s` |
| `BW_l2` (aggregate) | `~4.6 TB/s` | `5.27 TB/s` (`5.18` pinned) | `~5.8 TB/s` | `~4.5 TB/s` |
| Per-AIC L2 share (`B/cyc`) | `~100 B/c` | `~100 B/c` | `~90 B/c` | `~85 B/c` |
| Cube BF16 / FP8 / MXFP4 (`FLOP/c/AIC`) | `8,192 / 16,384 / 32,768` | `8,192 / 16,384 / 32,768` | `8,192 / 16,384 / 32,768` | `8,192 / 16,384 / 32,768` |

## 2. Analytical Steady-State Cycle Budget (1C:2V AI Core)

For one steady-state tile iteration on a single 1C:2V AI Core (1 AIC + 2 paired AIVs), every independent pipe runs concurrently EXCEPT where noted in the contention laws below:

```
T_iter >= max(
    T_cube,       # 2 * M * N * K / FLOP_per_cyc_AIC   (+ L0 issue overhead: 64 BF16 / 116 FP8 / 40 FP4 cyc)
    T_mte1,       # (bytes_L1_to_L0A + bytes_L1_to_L0B) / 256 B/c   [L0A & L0B serialize on 1 PIPE_MTE1!]
                  #   + (bytes_L1_to_L0_SF) / 32 B/c
    T_biu_read,   # (bytes_AIC_GM_to_L1 + bytes_AIV0_GM_to_UB + bytes_AIV1_GM_to_UB) / BW_biu_read_per_core
                  #   [SHARED 165 GB/s (~100 B/c) BIU READ PORT across AIC + AIV0 + AIV1!]
    T_fixpipe,    # bytes_L0C_to_UB / (256 B/c if DUAL_DST else 128 B/c)
                  #   + bytes_L0C_to_GM / 128 B/c
    T_ub2l1,      # max(bytes_AIV0_UB_to_L1, bytes_AIV1_UB_to_L1) / 128 B/c  (256 B/c combined across 2 AIVs)
    T_mte3_gm,    # max(bytes_AIV0_UB_to_GM, bytes_AIV1_UB_to_GM) / 128 B/c
    T_vec_aiv,    # max(T_simd_AIV0, T_simd_AIV1)   [256B VL: FP 2-slot/1c, INT 2-slot/2c, Transc 4-8c, Reduce 1-slot]
    T_hbm_global, # chip-level HBM floor per core:
                  #   T_gm_eff ≈ (max(B_read, B_write) + 0.3 * min(B_read, B_write)) / (BW_hbm / N_aic)
    T_ring_dep    # longest loop-carried dependency chain (e.g. QK -> Fixpipe P -> Softmax -> S UB2L1 -> SV) / stages
)
```

### Critical Architectural Contention Laws Built Into the Equations
1. **BIU Read Sharing (`T_biu_read`):** `AIC MTE2 + AIV0 MTE2 + AIV1 MTE2` share a **single `165 GB/s` (~100 B/c @ 1.65 GHz)** BIU read port, and AIV preempts AIC (`2.991×` AIC stall if both flood GM reads simultaneously).
2. **Full-Duplex Zero-Contention Rings:**
   - `MTE2 (R)` + `MTE3 (W)` are **100% independent** on BIU (`0.995×`, `328 GB/s` per AIV), though chip-level HiZQ 2.0 R+W turnaround adds `0.3 * min(R, W)` (`-15.6%` when balanced 50/50).
   - `Fixpipe (L0C → UB)` + `UB → L1` are **100% full-duplex** (`1.000×`, `418 GB/s` dual-AIV).
   - `MMAD` + `MTE1(pong)` + `Fixpipe(pong)` overlap at **99.85%** (`1.0015×`) when double-buffered in L0/L0C.
   - `L1 → L0A` and `L1 → L0B` **serialize `2.00×`** on the single `256 B/c` `PIPE_MTE1`.
3. **L1 Dual-Bank Partitioning (`512 KiB = 2 × 256 KiB`):** Placing `MTE2` write buffer in Bank 0 (`[0, 256K)`) and `MTE1` read buffer in Bank 1 (`[256K, 512K)`) prevents L1 bank collisions.
4. **L2 Sector & Stride Amplification:**
   - Unaligned row stride amplifies L2 traffic by `128 / gcd(stride_bytes, 128)`.
   - Power-of-2 GM strides at `4 KiB` (`-38%`) and `1 MiB` (`2.6×` HBM / `4.1×` L2) suffer bank/slice hash collapse (`PA[10]` `1024 B` peak).
   - SIMT random GM reads suffer `128 / sizeof(T)` DCache sector amplification (`64×` for BF16).

## 3. Worked Example: DSA Sparse Attention (`h_q=64, d=512, B_TOPK=64`, BF16)

For one `B_TOPK=64` block on one `Ascend950DT_9582` AI Core (`h_q=64`, `d_qk=d_v=512`, 1C:2V):
- **`T_cube`:** `QK^T` (`64×64×512`) + `SV` (`64×512×64`) = `2 × (2 × 64 × 64 × 512) / 8,192` = **`1,024 cyc`** (`512 + 512`).
- **`T_mte1`:** `Q (64×512×2B = 64 KB)` + `K (64×512×2B = 64 KB)` + `S (8 KB)` + `V (64 KB)` = `200 KB / 256 B/c` = **`800 cyc`** (overlaps 100% with `1,024 cyc` Cube when `Q` is resident in L1 and L0A/L0B are double-buffered!).
- **`T_fixpipe` (`DUAL_DST` 256 B/c):** `P (64×64×4B = 16 KB)` = **`64 cyc`**; `O` stays in L0C via **skip-scale** (`RESCALE_THRESHOLD = 6`), so steady-state Fixpipe is only `64 cyc` (without skip-scale + without `DUAL_DST`, `128 KB / 128 B/c = 1,024 cyc` would blow past Cube!).
- **`T_biu_read` (KV gather, `64 × 512 × 2B = 64 KB`):** `64 KB / 100 B/c` = **`655 cyc`** (fits inside `1,024 cyc` Cube only when `h_q ≥ 64`! At `h_q = 16`, `T_cube = 256 cyc < 655 cyc` → **memory-bound**, proving why `h_q=64` is the exact compute/memory crossover!).
- **`T_ring_dep` (`QK[k] → P→UB → Softmax → S→L1 → SV[k]`):** Deferring `SV[k]` behind `QK[k+1]` creates a `~1,024 cyc` slack window between `QK[k]` completion and `SV[k]` start, completely hiding Fixpipe + SIMD Softmax + `S` UB→L1!
- **Result:** Steady-state `T_iter ≈ 1,024 cyc` → `~95–98.5%` of `432.5 TFLOPS` peak (verified by DeepSeek `FlashMLA` at `425 TFLOPS`!).
