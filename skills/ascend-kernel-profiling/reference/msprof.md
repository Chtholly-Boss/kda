# Reference: `msprof`, `ffts_profile.data`, `npu-check`, and `msaicerr` on Ascend 950

## 1. Collecting pipe utilization (`torch_npu.profiler` & `msprof`)

### In-process PyTorch (`torch_npu.profiler`)
```python
import torch, torch_npu, torch_npu.profiler as npu_prof

with npu_prof.profile(
    activities=[npu_prof.ProfilerActivity.NPU],
    schedule=npu_prof.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=0),
    on_trace_ready=npu_prof.tensorboard_trace_handler("./prof_out"),
    experimental_config=npu_prof._ExperimentalConfig(
        profiler_level=npu_prof.ProfilerLevel.Level1,
        aic_metrics=npu_prof.AiCMetrics.PipeUtilization,
    ),
) as prof:
    fn()
    torch.npu.synchronize()
    prof.step()
```
Output: `./prof_out/**/ASCEND_PROFILER_OUTPUT/kernel_details.csv` containing `Name`, `Duration(us)`, `aic_total_cycles`, `aic_mac_ratio`, `aic_scalar_ratio`, `aic_mte1_ratio`, `aic_mte2_ratio`, `aic_mte3_ratio`, `aic_fixpipe_ratio`, `aiv_total_cycles`, `aiv_vec_ratio`, `aiv_scalar_ratio`, `aiv_mte2_ratio`, `aiv_mte3_ratio`.

### CLI (`msprof`)
```bash
msprof --output=./prof_cli --aic-mode=task-based --aic-metrics=PipeUtilization \
       --application="python3 bench_probe.py"
```
- Keep relevant launches `≤ 500` per session (CANN 9.0 silently drops `op_summary.csv` past ~540–840 launches).
- For per-core cycle skew & real effective frequency (`freq = max_cycles / aicore_time`): run `--aic-mode=sample-based` and query `device_0/sqlite/aicore.db` (`AICoreOriginalData.task_cyc`).
- For `fork()` / multi-rank collectives (MC²): never use `msprof op`; use `msprof --aic-mode=task-based --task-time=on` and take cross-rank `max`.

## 2. Raw `ffts_profile.data` binary layout (CANN v15 / Ascend 950)
When skipping CSV export (`on_trace_ready=lambda _: None`), each 128-byte PMU record in `ffts_profile.data.*` unpacks as `<4HQ2BH2B3HL12Q` (see `DeepGEMM-Ascend/deep_gemm/testing/bench.py`):
- `task_id = task_id_low | (task_id_high << 16)`, `is_aiv = bool(core_type & 1)`
- Counters: `total_cycles`, `vec`, `mad`, `scalar`, `mte1`, `mte2`, `mte3`, `fixpipe`, `start_ns`, `end_ns`
- Correlated to kernel names via `*hash_dic.slice_*` (`signed_u64_hash:name`) and `*task_track.slice_*` (`<HHIIIQHHHHQQ16B`).

## 3. Sanitizers (`npu-check`, Ascend 950 / `dav-3510`)
- Standalone executable check: `npu-check --tool memcheck|synccheck|initcheck|racecheck ./repro_bin`
- **Mandatory:** Always call `aclrtSynchronizeStream` after kernel launch in the repro binary; otherwise detection records are never flushed.
- Coverage: `memcheck` (GM 32B alignment, L1/L0/UB bounds, SIMT UB writes), `synccheck` (`SET/WAIT_FLAG`, `GET/RLS_BUF`, cross-core), `initcheck` (uninitialized regs/mem, non-SIMT), `racecheck` (intra-launch, non-SIMT).

## 4. Fault PC & `msaicerr` decoding (Ascend 950 "David" vs 910B "Stars")
- **David (950) absolute decimal bit IDs (187-bit error map):**
  - `0–63`: **CUBE**, `64–127`: **MTE**, `128–191`: **L1**, `192–255`: **SC (Scalar)**, `256–319`: **SU**, `320+`: **VEC**.
- **Fault instruction byte-PC formulas (`* 4`):**
  - CCU: `((ERR_INFO[30:23] << 8) | ERR_INFO[7:0]) * 4`
  - MTE / VEC: `((ERR_INFO[39:32] << 8) | ERR_INFO[7:0]) * 4`
  - CUBE: `((ERR_INFO[31:24] << 8) | ERR_INFO[7:0]) * 4`
  - IFU: `IFU_ERR_INFO` directly.
- Disassemble matching `_mix_aic` or `_mix_aiv` ELF with `msobjdump --sass` (or CANN's `llvm-objdump` if `msobjdump` lacks `--sass`).
