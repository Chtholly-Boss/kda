# Cases: Ascend NPU measurement & profiling evidence

## 1. `npu.Event` 17×–30× inflation vs MSPTI hardware timestamps (`Ascend950DT_9582`, CANN 9.3)
- **Measured on live 950DT:**
  - `2048×2048×2048` BF16 MatMul (`17.18 GFLOP`, `0.0398 ms` theoretical @ 432.5 TF):
    - `mspti.KernelMonitor` (cold L2): **`0.0455–0.0458 ms`** (87% peak, `<0.5%` jitter across 10 iters).
    - Single-call `torch.npu.Event.elapsed_time()`: **`0.765 ms` (eager) / `1.378 ms` (graph)** — **17×–30× inflated** by ACL/runtime dispatch!
    - 50× tight `NPUGraph.replay()` averaged by `npu.Event`: **`0.0683 ms`** — still `+47%` inflated.
  - Tiny `64×64` BF16 add:
    - `mspti.KernelMonitor`: **`0.00120 ms` (`1.20 µs`)**.
    - `torch.npu.Event`: **`0.029 ms` (`29 µs`)** — **24× inflated**.
- **Rule:** Never evaluate Ascend kernels with bare `npu.Event`; use `mspti.KernelMonitor` (or `msprof` / `ffts_profile.data` hardware timestamps).

## 2. Cold-L2 flush: `aclrtDeviceL2CacheFlush` vs read-flush vs `zero_()` write-flush
- **Measured (`Ascend950DT_9582`, 128 MiB L2):**
  - `libascendcl.so:aclrtDeviceL2CacheFlush(NULL)`: host-synchronous hardware flush (`emits_kernel=False`), zero kernel records in MSPTI, zero dirty lines left in L2.
  - `256 MiB` `float32` `buf.sum()` (clean read-flush): evicts 128 MiB L2 cleanly in ~0.25–0.5 ms with zero dirty writeback.
  - `zero_()` write-flush: fills L2 with dirty lines that later write back during the timed kernel's HBM reads, triggering the `-15.6%` HiZQ 2.0 R+W turnaround penalty (`3,387` vs `4,014 GB/s`).

## 3. `msprof` CANN 9.0 silent empty CSV past 540 launches & dual-CANN skew
- **Incident (`cannbot-skills`):** In CANN 9.0.0, profiling sessions with `>540` relevant kernel launches (`720` flaky, `840` 100% failure) printed `"Data is saved"` and exited `0` while writing an **empty `op_summary.csv`**. Keeping sessions `≤500` launches eliminated it.
- **Version skew:** Identical kernels measured `1.3×–1.5×` faster on CANN 9.1 vs 9.0; always record `cann_version` (`$ASCEND_HOME_PATH`) alongside every timing table.

## 4. `SCALAR_BOUND` vs `SCALARLDST_BOUND` sign flip (`cannbot-skills` A5 FA)
- **Incident:** On an Ascend 950 FlashAttention kernel reporting `SCALAR% > 80%`, hoisting loop expressions into precomputed struct members **regressed** total cycles because `SCALARLDST%` was already `≥95%` (scalar load/store pipe saturated, not scalar ALU). Checking `SCALARLDST` first separated ALU-bound (hoist) from load-bound (recompute / enable `asc_set_ctrl(1ull<<49)` / batch `GetValue`).
