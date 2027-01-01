# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the hardware-model-agnostic Ascend NPU runtime and measurement layer."""

from __future__ import annotations

import asyncio
import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from kda import accelerator, gpu_clocks, gpu_locks
from kda.backends.executor import ExecHooks, ExecRequest
from kda.backends.native import NativeExecutor
from kda.harness import npu_timer
from kda.judge import gpu_lease
from kda.tasks.languages import LANGUAGES, get_language

_SAMPLE_NPU_SMI_950 = """\
+------------------------------------------------------------------------------------------------------------------+
| npu-smi 25.1.rc3                                 Version: 25.1.rc3                                               |
+--------+------------------+---------------+----------------------------------------------------------------------+
| NPU ID | Name             | Health        | Power(W)              Temp(C)                  Hugepages-Usage(page) |
|        |                  | Bus-Id        | NPU Util(%)           Memory-Usage(MB)         HBM-Usage(MB)         |
+========+==================+===============+======================================================================+
| 0      | Ascend950DT      | OK            | 425.1                 49                       0     / 0             |
|        |                  | NA            | 0                     0     / 0                5139  / 98304         |
+===========================+===============+======================================================================+
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU ID                    | Process id    | Process name       | Process memory(MB)    | Process id in container |
+===========================+===============+======================================================================+
| 0                         | 96159         |                    | 66                    | 297                     |
+===========================+===============+======================================================================+
| No running processes found in NPU 1                                                                              |
+===========================+===============+======================================================================+
"""

_SAMPLE_NPU_SMI_910 = """\
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU ID                    | Process id    | Process name       | Process memory(MB)    |
+===========================+===============+======================================================================+
| 0  0                      | 42100         | python3            | 1200                  |
| 1  0                      | 42101         | python3            | 800                   |
+===========================+===============+======================================================================+
"""

_SAMPLE_NPU_SMI_LIST = """\
\tTotal Count                    : 4

\tNPU ID                         : 0

\tNPU ID                         : 1

\tNPU ID                         : 2

\tNPU ID                         : 3
"""

_SAMPLE_BOARD = """\
\tNPU ID                         : 0
\tProduct Name                   : IT23HMDB_D2
\tNPU Name                       : 9582
\tChip Name                      : Ascend950DT
\tSoftware Version               : 25.1.rc3
\tFirmware Version               : 9.2.0.101.235
"""


def test_parse_npu_smi_device_ids_and_kv():
    assert accelerator.parse_npu_smi_device_ids(_SAMPLE_NPU_SMI_LIST) == [0, 1, 2, 3]
    kv = accelerator.parse_npu_smi_kv(_SAMPLE_BOARD)
    assert kv["Chip Name"] == "Ascend950DT"
    assert kv["NPU Name"] == "9582"
    assert kv["Software Version"] == "25.1.rc3"


def test_parse_npu_smi_processes_handles_container_and_bare_metal(tmp_path: Path):
    # Container PID exists in proc_root -> prefer container PID 297.
    (tmp_path / "297").mkdir()
    assert accelerator.parse_npu_smi_processes(
        _SAMPLE_NPU_SMI_950, 0, proc_root=tmp_path
    ) == [297]
    assert accelerator.parse_npu_smi_processes(
        _SAMPLE_NPU_SMI_950, 1, proc_root=tmp_path
    ) == []

    # Host view (container PID absent in proc_root) -> fall back to host PID 96159.
    empty_proc = tmp_path / "empty_proc"
    empty_proc.mkdir()
    assert accelerator.parse_npu_smi_processes(
        _SAMPLE_NPU_SMI_950, 0, proc_root=empty_proc
    ) == [96159]

    # 4-column multi-chip Ascend 910 table.
    assert accelerator.parse_npu_smi_processes(
        _SAMPLE_NPU_SMI_910, 0, proc_root=empty_proc
    ) == [42100]
    assert accelerator.parse_npu_smi_processes(
        _SAMPLE_NPU_SMI_910, 1, proc_root=empty_proc
    ) == [42101]


def test_query_cann_version_from_install_info(tmp_path: Path):
    info = tmp_path / "aarch64-linux" / "ascend_toolkit_install.info"
    info.parent.mkdir(parents=True)
    info.write_text("package_name=Ascend-cann-toolkit\nversion=9.3.0-beta.1\n")
    assert accelerator.query_cann_version(env={"ASCEND_HOME_PATH": str(tmp_path)}) == (
        "CANN 9.3.0-beta.1"
    )


def test_cold_l2_flush_bytes_scales_dynamically_with_reported_l2():
    for reported_l2, expected in [
        (16 << 20, 64 << 20),   # small SKU floors at MIN_L2_FLUSH_BYTES (64 MiB)
        (96 << 20, 192 << 20),  # 96 MiB L2 -> 192 MiB flush
        (112 << 20, 224 << 20), # 112 MiB L2 -> 224 MiB flush
        (128 << 20, 256 << 20), # 128 MiB L2 -> 256 MiB flush
        (256 << 20, 512 << 20), # future 256 MiB L2 -> 512 MiB flush
    ]:
        fake_torch = SimpleNamespace(
            npu=SimpleNamespace(
                get_device_properties=lambda _d, sz=reported_l2: SimpleNamespace(
                    L2_cache_size=sz
                ),
                is_available=lambda: True,
            ),
            cuda=SimpleNamespace(is_available=lambda: False),
        )
        assert npu_timer.npu_cold_l2_flush_bytes(fake_torch, "npu:0") == expected


def test_trusted_npu_timer_mspti_spans_multi_kernel_and_rejects_zero_kernels(
    monkeypatch,
):
    callbacks = []
    emitted_batches = [
        # L2 flush iter 0
        [(1_000_000, 1_400_000)],
        # target iter 0 (two kernels spanning 2.5 ms)
        [(2_000_000, 3_000_000), (3_200_000, 4_500_000)],
        # L2 flush iter 1
        [(5_000_000, 5_400_000)],
        # target iter 1 (single kernel spanning 1.25 ms)
        [(6_000_000, 7_250_000)],
    ]
    call_idx = {"i": 0}

    class FakeKernelMonitor:
        def start(self, cb):
            callbacks.append(cb)
            return fake_mspti.MsptiResult.MSPTI_SUCCESS

        def flush_all(self):
            return fake_mspti.MsptiResult.MSPTI_SUCCESS

        def stop(self):
            return fake_mspti.MsptiResult.MSPTI_SUCCESS

    fake_mspti = types.ModuleType("mspti")
    fake_mspti.KernelMonitor = FakeKernelMonitor
    fake_mspti.MsptiResult = SimpleNamespace(MSPTI_SUCCESS=0)
    monkeypatch.setitem(sys.modules, "mspti", fake_mspti)
    monkeypatch.setenv("KDA_NPU_L2_FLUSH", "read")
    monkeypatch.setattr(npu_timer, "_DRAIN_SETTLE_S", 0.0)
    monkeypatch.setattr(npu_timer, "_DRAIN_POLL_S", 0.0)

    def emit_next():
        i = call_idx["i"]
        call_idx["i"] += 1
        if i < len(emitted_batches):
            for s, e in emitted_batches[i]:
                callbacks[-1](SimpleNamespace(start=s, end=e))

    class FakeBuf:
        def sum(self):
            emit_next()
            return 0.0

    fake_torch = SimpleNamespace(
        float32="f32",
        ones=lambda *_a, **_kw: FakeBuf(),
        npu=SimpleNamespace(
            is_available=lambda: True,
            synchronize=lambda *_a: None,
            get_device_properties=lambda _d: SimpleNamespace(L2_cache_size=64 << 20),
        ),
        cuda=SimpleNamespace(is_available=lambda: False),
    )

    timer = npu_timer.TrustedNpuTimer("npu:0", torch_mod=fake_torch, mode="mspti")
    assert timer.timer_name == "mspti"
    assert timer.estimation_calls == 0

    warmups = {"n": 0}

    def invoke():
        if warmups["n"] < 2:
            warmups["n"] += 1
            return
        emit_next()

    times = timer.measure(invoke, warmup=2, iters=2)
    assert times == pytest.approx([2.5, 1.25])

    # Anti-cheat: zero kernels emitted must fail closed.
    with pytest.raises(RuntimeError, match="no NPU kernel execution"):
        npu_timer.span_ms_from_records([])


def test_trusted_npu_timer_forbids_silent_fallback_when_mspti_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "mspti", None)
    monkeypatch.delenv("KDA_NPU_TIMER", raising=False)
    fake_torch = SimpleNamespace(
        float32="f32",
        ones=lambda *_a, **_kw: SimpleNamespace(sum=lambda: 0.0),
        npu=SimpleNamespace(
            is_available=lambda: True,
            synchronize=lambda *_a: None,
            get_device_properties=lambda _d: SimpleNamespace(L2_cache_size=64 << 20),
        ),
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    with pytest.raises(RuntimeError, match="silent timer fallback is forbidden"):
        npu_timer.TrustedNpuTimer("npu:0", torch_mod=fake_torch)


def test_npu_lease_clocks_and_native_executor_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("KDA_ACCELERATOR", "npu")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,5")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    assert gpu_lease.visible_gpu_indices() == [2, 5]
    assert gpu_lease.cuda_visible_devices([2, 5]) == "2,5"
    with pytest.raises(gpu_clocks.ClockLockDenied, match="Ascend NPU"):
        gpu_clocks.lock_sm_clock(2, 1650)

    monkeypatch.setattr(gpu_locks, "foreign_pids", lambda *_a, **_k: [])
    monkeypatch.setattr(
        "kda.backends.local.query_npu_smi_summary",
        lambda _gpu, **_k: ("Ascend950DT_9582", "25.1.rc3"),
    )
    monkeypatch.setattr(
        "kda.backends.native.query_cann_version",
        lambda **_k: "CANN 9.3.0-beta.1",
    )

    executor = NativeExecutor(
        sys.executable,
        gpu_indices=(2,),
        lock_dir=tmp_path / "locks",
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    script = work_dir / "check.py"
    script.write_text(
        "import os\n"
        "print('ASCEND=' + os.environ.get('ASCEND_RT_VISIBLE_DEVICES', ''))\n"
        "print('CUDA=' + os.environ.get('CUDA_VISIBLE_DEVICES', ''))\n"
    )
    out: list[str] = []

    async def _run():
        try:
            req = ExecRequest(
                exec_id="npu-native-1",
                work_dir=work_dir,
                argv=(sys.executable, str(script)),
            )
            return await executor.execute(
                req, ExecHooks(on_output=lambda s, d: out.append(d) if s == "out" else None)
            )
        finally:
            await executor.aclose()

    res = asyncio.run(_run())
    assert res.exit_code == 0
    assert res.provenance is not None
    assert res.provenance.gpu_model == "Ascend950DT_9582"
    assert res.provenance.driver_version == "25.1.rc3"
    assert res.provenance.cuda_version == "CANN 9.3.0-beta.1"
    joined = "".join(out)
    assert "ASCEND=2\n" in joined
    assert "CUDA=\n" in joined


def test_ascend_language_profiles_registered():
    for name in ("ascendc", "triton_ascend", "tilelang_ascend", "pypto"):
        assert name in LANGUAGES
        prof = get_language(name)
        assert prof.name == name
        assert prof.title
        assert prof.language_rule


def test_candidate_worker_time_batch_respects_zero_estimation_calls(monkeypatch):
    from kda.harness import candidate_worker as worker

    sent = []

    def messages():
        for i in range(4):  # 1 warmup + 3 iters, 0 estimation calls (MSPTI)
            k = i - 1
            step = {"call_index": i, "timed_index": k if k >= 0 else None}
            yield dict(status="need_input", **step)
            yield dict(status="iteration_complete", call_wall_ms=1.5, **step)
        yield dict(status="timed_batch", measured_ms=[0.5, 1.0, 1.5], call_count=4)
        yield dict(status="ok", output="npu_checked")

    stream = messages()
    client = SimpleNamespace(
        _estimation_calls=0,
        _timer_name="mspti",
        _assert_no_child_processes=lambda: None,
        _send=lambda *a, **kw: 1,
        _receive=lambda request: next(stream),
        _connection=SimpleNamespace(send=sent.append),
        _load_output=lambda request, data: data,
    )
    mean_ms, timer_name, _wall, output, ctx, values, count = (
        worker.CandidateWorker.time_batch(
            client,
            lambda i, k: ((i,), k),
            warmup=1,
            iters=3,
            capture_index=2,
        )
    )
    assert mean_ms == pytest.approx(1.0)
    assert timer_name == "mspti"
    assert output == "npu_checked"
    assert ctx == 2
    assert values == [0.5, 1.0, 1.5]
    assert count == 4
