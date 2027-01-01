# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the hardware-model-agnostic Ascend NPU runtime and measurement layer."""

from __future__ import annotations

import asyncio
import errno
import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from kda import gpu_clocks, gpu_locks
from kda.backends.executor import ExecHooks, ExecRequest
from kda.backends.native import NativeExecutor
from kda.harness import accelerator, fence, npu_timer
from kda.judge import evaluator, gpu_lease, report
from kda.judge.snapshot import task_snapshot
from kda.tasks import Task, load_task_toml, resolve_task
from kda.tasks.languages import LANGUAGES, get_language
from kda.tasks.workspace import stage_task_workspace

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

_SAMPLE_NPU_SMI_910B2 = """\
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| 0       0                 | 201412        | python3                  | 48120                   |
| 0       1                 | 201499        | python3                  | 32000                   |
| 7       0                 | 309111        | vllm                     | 61000                   |
+===========================+===============+====================================================+
"""

_SAMPLE_NPU_SMI_LIST = """\
\tTotal Count                    : 4

\tNPU ID                         : 0

\tNPU ID                         : 1

\tNPU ID                         : 2

\tNPU ID                         : 3
"""

_SAMPLE_NPU_SMI_MAP_CONTAINER = """\
NPU ID                         Chip ID                        Chip Logic ID                  Chip Name
7                              0                              0                              Ascend 910B3
7                              1                              -                              Mcu
"""

_SAMPLE_NPU_SMI_MAP_DUAL_CHIP = """\
NPU ID                         Chip ID                        Chip Logic ID                  Chip Name
0                              0                              0                              Ascend 910C
0                              1                              1                              Ascend 910C
0                              2                              -                              Mcu
"""

_SAMPLE_BOARD = """\
\tNPU ID                         : 0
\tProduct Name                   : IT23HMDB_D2
\tNPU Name                       : 9582
\tChip Name                      : Ascend950DT
\tSoftware Version               : 25.1.rc3
\tFirmware Version               : 9.2.0.101.235
"""


def test_parse_npu_smi_device_ids_mapping_and_kv():
    assert accelerator.parse_npu_smi_device_ids(_SAMPLE_NPU_SMI_LIST) == [0, 1, 2, 3]
    dual = accelerator.parse_npu_smi_mapping(_SAMPLE_NPU_SMI_MAP_DUAL_CHIP)
    assert [(c.npu_id, c.chip_id, c.logic_id) for c in dual] == [
        (0, 0, 0),
        (0, 1, 1),
    ]
    assert accelerator.parse_npu_smi_device_ids(_SAMPLE_NPU_SMI_MAP_DUAL_CHIP) == [0, 1]

    remapped = accelerator.parse_npu_smi_mapping(_SAMPLE_NPU_SMI_MAP_CONTAINER)
    assert len(remapped) == 1
    assert remapped[0].npu_id == 7
    assert remapped[0].chip_id == 0
    assert remapped[0].logic_id == 0
    assert remapped[0].lock_key == "gpu-7"
    assert dual[0].lock_key == "gpu-0"
    assert dual[1].lock_key == "gpu-0-chip-1"
    assert accelerator.parse_npu_smi_device_ids(_SAMPLE_NPU_SMI_MAP_CONTAINER) == [0]

    kv = accelerator.parse_npu_smi_kv(_SAMPLE_BOARD)
    assert kv["Chip Name"] == "Ascend950DT"
    assert kv["NPU Name"] == "9582"
    assert kv["Software Version"] == "25.1.rc3"


def test_parse_npu_smi_processes_handles_950_910b_and_unrecognized(tmp_path: Path):
    (tmp_path / "297").mkdir()
    assert accelerator.parse_npu_smi_processes(
        _SAMPLE_NPU_SMI_950, 0, proc_root=tmp_path
    ) == [297]
    assert (
        accelerator.parse_npu_smi_processes(_SAMPLE_NPU_SMI_950, 1, proc_root=tmp_path)
        == []
    )

    empty_proc = tmp_path / "empty_proc"
    empty_proc.mkdir()
    assert accelerator.parse_npu_smi_processes(
        _SAMPLE_NPU_SMI_950, 0, proc_root=empty_proc
    ) == [96159]

    assert accelerator.parse_npu_smi_processes(
        _SAMPLE_NPU_SMI_910B2, 0, chip_id=0, proc_root=empty_proc
    ) == [201412]
    assert accelerator.parse_npu_smi_processes(
        _SAMPLE_NPU_SMI_910B2, 0, chip_id=1, proc_root=empty_proc
    ) == [201499]
    assert accelerator.parse_npu_smi_processes(
        _SAMPLE_NPU_SMI_910B2, 7, chip_id=0, proc_root=empty_proc
    ) == [309111]
    assert (
        accelerator.parse_npu_smi_processes(
            _SAMPLE_NPU_SMI_910B2, 1, chip_id=0, proc_root=empty_proc
        )
        == []
    )

    with pytest.raises(ValueError, match="unrecognized npu-smi info process table"):
        accelerator.parse_npu_smi_processes("unexpected garbage output\n", 0)


def test_physical_mapping_drives_occupancy_locks_and_logical_visibility(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("KDA_ACCELERATOR", "npu")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def fake_run(cmd, **_kwargs):
        if cmd == ["npu-smi", "info", "-m"]:
            return SimpleNamespace(returncode=0, stdout=_SAMPLE_NPU_SMI_MAP_CONTAINER)
        if cmd == ["npu-smi", "info"]:
            return SimpleNamespace(returncode=0, stdout=_SAMPLE_NPU_SMI_910B2)
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(accelerator.subprocess, "run", fake_run)

    # Logical device 0 maps to physical NPU 7, Chip 0 -> busy PID 309111, lock gpu-7.lock,
    # while ASCEND_RT_VISIBLE_DEVICES still exports logical ID "0".
    assert gpu_lease.visible_gpu_indices() == [0]
    assert gpu_lease.cuda_visible_devices([0]) == "0"
    assert gpu_locks.card_lock_path(0, tmp_path) == tmp_path / "gpu-7.lock"
    assert gpu_locks.foreign_pids(0) == [309111]


def test_foreign_pids_fails_closed_on_npu_smi_parse_error(monkeypatch):
    monkeypatch.setenv("KDA_ACCELERATOR", "npu")
    monkeypatch.setattr(
        gpu_locks, "query_npu_smi_processes", lambda _gpu: None
    )
    assert gpu_locks.foreign_pids(0) == [-1]
    assert gpu_locks.foreign_pids(0, container_id="some-container") == [-1]


def test_npu_device_environment_queries_board_once_and_reuses_props(monkeypatch):
    queries: list[tuple[int | str, str, int | None]] = []

    def fake_kv(npu_id, info_type, *, chip_id=None, timeout=60):
        queries.append((npu_id, info_type, chip_id))
        if info_type == "board":
            return {
                "Chip Name": "Ascend950DT",
                "NPU Name": "9582",
                "Software Version": "25.1.rc3",
                "Firmware Version": "9.2.0",
                "Serial Number": "SN123",
            }
        if info_type == "common":
            return {"Aicore Count": "32", "Aicore Freq(MHZ)": "1650"}
        if info_type == "memory":
            return {"HBM Capacity(MB)": "98304", "HBM Clock Speed(MHz)": "4000"}
        return {}

    monkeypatch.setattr(accelerator, "query_npu_smi_kv", fake_kv)
    monkeypatch.setattr(
        accelerator,
        "resolve_npu_chip",
        lambda logic_id, **_k: accelerator.NpuChipInfo(7, 0, int(logic_id), "Ascend950DT"),
    )
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    def fail_get_props(_dev):
        raise AssertionError("should reuse provided props instead of re-querying")

    fake_torch = SimpleNamespace(
        npu=SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            get_device_properties=fail_get_props,
        ),
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    props = SimpleNamespace(uuid="NPU-UUID-7", cube_core_num=32, vector_core_num=64)
    env = accelerator.npu_device_environment(
        fake_torch, SimpleNamespace(type="npu", index=0), props=props
    )
    assert queries == [(7, "board", 0), (7, "common", 0), (7, "memory", 0)]
    assert env["npu_logic_id"] == "0"
    assert env["npu_physical_id"] == "7"
    assert env["npu_chip_id"] == "0"
    assert env["npu_smi_name"] == "Ascend950DT_9582"
    assert env["driver_version"] == "25.1.rc3"
    assert env["npu_uuid"] == "NPU-UUID-7"


def test_query_cann_version_from_install_info(tmp_path: Path):
    info = tmp_path / "aarch64-linux" / "ascend_toolkit_install.info"
    info.parent.mkdir(parents=True)
    info.write_text("package_name=Ascend-cann-toolkit\nversion=9.3.0-beta.1\n")
    assert accelerator.query_cann_version(env={"ASCEND_HOME_PATH": str(tmp_path)}) == (
        "CANN 9.3.0-beta.1"
    )


def test_cold_l2_flush_bytes_scales_dynamically_with_reported_l2():
    for reported_l2, expected in [
        (16 << 20, 64 << 20),
        (96 << 20, 192 << 20),
        (112 << 20, 224 << 20),
        (128 << 20, 256 << 20),
        (256 << 20, 512 << 20),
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


def _make_fake_mspti_env(monkeypatch, emitted_batches):
    callbacks = []
    call_idx = {"i": 0}
    events: list[str] = []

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
    monkeypatch.setattr(npu_timer, "_DRAIN_TIMEOUT_S", 0.0)

    def emit_next():
        i = call_idx["i"]
        call_idx["i"] += 1
        if i < len(emitted_batches):
            for s, e in emitted_batches[i]:
                callbacks[-1](SimpleNamespace(start=s, end=e))

    class FakeBuf:
        def sum(self):
            events.append("flush")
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
    return fake_torch, emit_next, events


def test_trusted_npu_timer_mspti_spans_multi_kernel_and_rejects_zero_kernels(
    monkeypatch,
):
    emitted_batches = [
        [(1_000_000, 1_400_000)],
        [(2_000_000, 3_000_000), (3_200_000, 4_500_000)],
        [(5_000_000, 5_400_000)],
        [(6_000_000, 7_250_000)],
    ]
    fake_torch, emit_next, _events = _make_fake_mspti_env(monkeypatch, emitted_batches)
    timer = npu_timer.TrustedNpuTimer("npu:0", torch_mod=fake_torch, mode="mspti")
    assert timer.timer_name == "mspti"
    assert timer.verifies_kernel_launch is True
    assert timer.estimation_calls == 0

    warmups = {"n": 0}

    def invoke():
        if warmups["n"] < 2:
            warmups["n"] += 1
            return
        emit_next()

    times = timer.measure(invoke, warmup=2, iters=2)
    assert times == pytest.approx([2.5, 1.25])

    # Run measure() end-to-end when the timed call emits no kernel records.
    fake_torch_zero, _emit_zero, _ = _make_fake_mspti_env(
        monkeypatch, [[(1_000_000, 1_200_000)], []]
    )
    timer_zero = npu_timer.TrustedNpuTimer("npu:0", torch_mod=fake_torch_zero, mode="mspti")
    with pytest.raises(RuntimeError, match="no NPU kernel execution"):
        timer_zero.measure(lambda: None, warmup=0, iters=1)


def test_eager_timer_flushes_l2_after_input_prepare_in_mspti_and_event_modes(
    monkeypatch,
):
    fake_torch, emit_next, events = _make_fake_mspti_env(
        monkeypatch,
        [[(1_000_000, 1_200_000)], [(2_000_000, 3_000_000)]],
    )
    timer = npu_timer.TrustedNpuTimer("npu:0", torch_mod=fake_torch, mode="mspti")

    def prepare():
        events.append("prepare")
        return "in"

    def invoke(arg):
        assert arg == "in"
        events.append("invoke")
        emit_next()
        return "out"

    def finalize(arg, out, wall_ms):
        assert arg == "in" and out == "out" and wall_ms >= 0.0
        events.append("finalize")

    times = timer.measure(
        invoke, warmup=0, iters=1, prepare=prepare, finalize=finalize
    )
    assert times == pytest.approx([1.0])
    assert events == ["prepare", "flush", "invoke", "finalize"]

    ev_log: list[str] = []

    class FakeEvent:
        _next_tag = 0

        def __init__(self, enable_timing=False):
            self.tag = FakeEvent._next_tag
            FakeEvent._next_tag += 1

        def record(self):
            ev_log.append("e0" if self.tag % 2 == 0 else "e1")

        def elapsed_time(self, _other):
            return 0.75

    class FakeBuf:
        def sum(self):
            ev_log.append("flush")
            return 0.0

    monkeypatch.setenv("KDA_NPU_L2_FLUSH", "read")
    fake_torch_ev = SimpleNamespace(
        float32="f32",
        ones=lambda *_a, **_kw: FakeBuf(),
        npu=SimpleNamespace(
            Event=FakeEvent,
            is_available=lambda: True,
            synchronize=lambda *_a: None,
            get_device_properties=lambda _d: SimpleNamespace(L2_cache_size=64 << 20),
        ),
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    ev_timer = npu_timer.TrustedNpuTimer("npu:0", torch_mod=fake_torch_ev, mode="event")
    assert ev_timer.verifies_kernel_launch is False
    ev_times = ev_timer.measure(
        lambda arg: (ev_log.append("invoke"), arg)[1],
        warmup=0,
        iters=1,
        prepare=lambda: (ev_log.append("prepare"), "x")[1],
        finalize=lambda _a, _o, _w: ev_log.append("finalize"),
    )
    assert ev_times == pytest.approx([0.75])
    assert ev_log == ["prepare", "flush", "e0", "invoke", "e1", "finalize"]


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


def test_snapshot_and_workspace_artifacts_import_harness_without_repo_src(tmp_path: Path):
    spec = resolve_task("moe")
    probe = (
        "import kda.harness.accelerator, kda.harness.pipeline, "
        "kda.harness.bench_common, kda.harness.candidate_worker, "
        "kda.harness.trace_judge"
    )
    # Minimal check works even without torch installed by verifying accelerator
    # import directly, and checks full pipeline imports when torch is present.
    has_torch = importlib.util.find_spec("torch") is not None
    code = probe if has_torch else "import kda.harness.accelerator"

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    with task_snapshot(spec.task_dir, tmp_path / "snaps") as snap:
        done = subprocess.run(
            [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(snap)!r}); {code}"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert done.returncode == 0, done.stderr

    ws = tmp_path / "workspace"
    stage_task_workspace(spec, ws)
    dataset_root = ws / "repo" / "dataset"
    done = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(dataset_root)!r}); {code}",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_ascend_languages_load_in_task_toml_and_render_task_md(tmp_path: Path):
    ascend_langs = ("ascendc", "triton_ascend", "tilelang_ascend", "pypto")
    for name in ascend_langs:
        assert name in LANGUAGES
        prof = get_language(name)
        assert prof.name == name
        assert prof.title
        assert prof.language_rule

    task_dir = tmp_path / "demo_ascend_op"
    task_dir.mkdir()
    (task_dir / "TASK.md").write_text(
        "# Demo ({language.title})\n\n{language.objective}\n{language.authoring_scope}\n{language.language_rule}\n",
        encoding="utf-8",
    )
    (task_dir / "baseline.py").write_text("def run(x): return x\n", encoding="utf-8")
    (task_dir / "eval.py").write_text("pass\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        'schema_version = 1\n'
        'name = "demo_ascend_op"\n'
        'languages = ["ascendc", "triton_ascend", "tilelang_ascend", "pypto"]\n'
        '[eval]\nrunner = "script"\nentry = "eval.py"\n'
        '[size_policy]\nall_large = true\n',
        encoding="utf-8",
    )

    spec = load_task_toml(task_dir)
    assert spec.languages == ascend_langs
    for lang in ascend_langs:
        task = Task.load(task_dir, language=lang)
        rendered = (task.task_dir / "TASK.md").read_text().format_map({"language": task.language})
        assert "{language." not in rendered
        assert task.language.title in rendered


def test_submit_kernel_and_evaluator_accept_asc_files(tmp_path: Path):
    submit_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "kda"
        / "resources"
        / "agent_workspace"
        / "scripts"
        / "submit_kernel.py"
    )
    mod_spec = importlib.util.spec_from_file_location("kda_submit_kernel_test", submit_path)
    assert mod_spec is not None and mod_spec.loader is not None
    submit_mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(submit_mod)

    assert ".asc" in submit_mod.ALLOWED_SUFFIXES
    assert set(submit_mod.ALLOWED_SUFFIXES) == set(evaluator.DEFAULT_ALLOWED_SUFFIXES)

    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "kernel.py").write_text("def run(x): return x\n", encoding="utf-8")
    (sol / "mm.asc").write_text("__global__ void mm() {}\n", encoding="utf-8")

    tar_path = tmp_path / "submission.tar.gz"
    packed = submit_mod.pack_solution(sol, tar_path)
    assert packed == ["solution/kernel.py", "solution/mm.asc"]

    extracted = evaluator.extract_archive(tar_path, tmp_path / "out")
    assert sorted(extracted) == ["solution/kernel.py", "solution/mm.asc"]


def test_report_accepts_npu_graph_timing_mode():
    for mode in ("cuda_graph", "npu_graph", "eager"):
        rep = report.build_report(
            submission_id="sub-1",
            kernel="demo_op",
            created_at_utc="2027-01-01T00:00:00Z",
            provenance=report.Provenance(
                benchmarks_sha="deadbeef",
                artifact_digest="sha256:art",
                judge_image_digest="sha256:img",
                gpu_model="Ascend950DT_9582",
                driver_version="25.1.rc3",
                cuda_version="CANN 9.3.0-beta.1",
                timing_mode=mode,
            ),
            workloads=(
                report.WorkloadResult(
                    workload_id="w0",
                    size_class="large",
                    passed=True,
                    status="ok",
                    baseline_ms=1.0,
                    kernel_ms=0.5,
                    speedup=2.0,
                ),
            ),
        )
        assert rep.provenance.timing_mode == mode
        report.validate_report(rep)


def test_landlock_fallback_only_catches_unsupported_kernel_errnos(tmp_path: Path):
    assert fence.is_landlock_unsupported(OSError(errno.ENOSYS, "not implemented"))
    assert fence.is_landlock_unsupported(OSError(errno.EOPNOTSUPP, "not supported"))
    assert not fence.is_landlock_unsupported(OSError(errno.EACCES, "denied"))
    assert not fence.is_landlock_unsupported(OSError(errno.EINVAL, "invalid"))

    pytest.importorskip("torch")

    cand = tmp_path / "kernel.py"
    cand.write_text("def run(x): return x\n", encoding="utf-8")
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    # Run _confine in an isolated subprocess so HOME/TMPDIR/tempfile/sys.path
    # mutations never leak into the pytest process.
    probe = (
        "import errno, os, pathlib, sys\n"
        "os.environ['KDA_ALLOW_NO_LANDLOCK'] = '1'\n"
        "from kda.harness import candidate_worker as worker, fence\n"
        "cand = pathlib.Path(sys.argv[1])\n"
        "scratch = pathlib.Path(sys.argv[2])\n"
        "fence.confine = lambda **_kw: (_ for _ in ()).throw("
        "OSError(errno.EACCES, 'permission denied'))\n"
        "try:\n"
        "    worker._confine(cand, scratch)\n"
        "    raise AssertionError('expected EACCES')\n"
        "except OSError as exc:\n"
        "    assert exc.errno == errno.EACCES, exc\n"
        "called = {'nnp': False}\n"
        "fence.confine = lambda **_kw: (_ for _ in ()).throw("
        "OSError(errno.ENOSYS, 'no landlock'))\n"
        "fence.set_no_new_privs = lambda: called.__setitem__('nnp', True)\n"
        "worker._confine(cand, scratch)\n"
        "assert called['nnp'] is True\n"
    )
    src_root = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_root}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else src_root
    )
    done = subprocess.run(
        [sys.executable, "-c", probe, str(cand), str(scratch)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_npu_lease_clocks_and_native_executor_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("KDA_ACCELERATOR", "npu")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,5")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    assert gpu_lease.visible_gpu_indices() == [2, 5]
    assert gpu_lease.cuda_visible_devices([2, 5]) == "2,5"
    with pytest.raises(gpu_clocks.ClockLockDenied, match="Ascend NPU"):
        gpu_clocks.lock_sm_clock(2, 1650)

    chips = [
        accelerator.NpuChipInfo(2, 0, 2, "Ascend950DT_9582"),
        accelerator.NpuChipInfo(5, 0, 5, "Ascend950DT_9582"),
    ]
    monkeypatch.setattr(gpu_locks, "foreign_pids", lambda *_a, **_k: [])
    monkeypatch.setattr(
        "kda.backends.local.query_npu_smi_summary",
        lambda _gpu, **_k: ("Ascend950DT_9582", "25.1.rc3"),
    )
    monkeypatch.setattr(
        "kda.backends.local.query_npu_smi_mapping",
        lambda **_k: chips,
    )
    monkeypatch.setattr(
        "kda.backends.native.query_cann_version",
        lambda **_k: "CANN 9.3.0-beta.1",
    )
    monkeypatch.setattr(accelerator, "query_npu_smi_mapping", lambda **_k: chips)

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
                req,
                ExecHooks(
                    on_output=lambda s, d: out.append(d) if s == "out" else None
                ),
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


def test_candidate_worker_time_batch_respects_zero_estimation_calls():
    pytest.importorskip("torch")
    from kda.harness import candidate_worker as worker

    sent = []

    def messages():
        for i in range(4):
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


def test_950dt_five_column_mapping_and_idle_card_lease(tmp_path: Path, monkeypatch):
    sample_950dt_5col = """\
NPU ID  Slot ID  Chip ID  Chip Phy-ID  Chip Name
0       0        0        0            Ascend950DT
1       1        0        1            Ascend950DT
2       2        0        2            Ascend950DT
"""
    sample_proc_card0_busy = """\
+---------------------------------------------------------------------------------------------------+
| NPU ID | Process id | Process name | Process memory(MB) | Process id in container |
+========+============+==============+====================+=========================+
| 0      | 424242     | python3      | 8192               | 424242                  |
+---------------------------------------------------------------------------------------------------+
"""
    chips = accelerator.parse_npu_smi_mapping(sample_950dt_5col)
    assert [(c.npu_id, c.chip_id, c.logic_id, c.chip_name) for c in chips] == [
        (0, 0, 0, "Ascend950DT"),
        (1, 0, 1, "Ascend950DT"),
        (2, 0, 2, "Ascend950DT"),
    ]

    monkeypatch.setenv("KDA_ACCELERATOR", "npu")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    def fake_run(cmd, **_kw):
        if cmd == ["npu-smi", "info", "-m"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=sample_950dt_5col, stderr="")
        if cmd == ["npu-smi", "info"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=sample_proc_card0_busy, stderr=""
            )
        raise AssertionError(f"unexpected command {cmd}")

    monkeypatch.setattr(accelerator.subprocess, "run", fake_run)
    assert gpu_lease.visible_gpu_indices() == [0, 1, 2]
    with gpu_lease.exclusive_gpus(gpu_count=1, lock_dir=tmp_path) as leased:
        assert leased == [1]


def test_mapping_timeout_fails_closed_and_never_switches_lock(
    tmp_path: Path, monkeypatch
):
    remapped_table = """\
NPU ID  Chip ID  Chip Logic ID  Chip Name
7       0        0              Ascend950DT_9582
"""
    proc_phys7_busy = """\
+---------------------------------------------------------------------------------------------------+
| NPU ID | Process id | Process name | Process memory(MB) | Process id in container |
+========+============+==============+====================+=========================+
| 7      | 309111     | python3      | 4096               | 309111                  |
+---------------------------------------------------------------------------------------------------+
"""
    monkeypatch.setenv("KDA_ACCELERATOR", "npu")
    timeout_mapping = {"enabled": False, "mapping_calls": 0}

    def fake_run(cmd, **_kw):
        if cmd == ["npu-smi", "info", "-m"]:
            timeout_mapping["mapping_calls"] += 1
            if timeout_mapping["enabled"]:
                raise subprocess.TimeoutExpired(cmd, 60)
            return subprocess.CompletedProcess(cmd, 0, stdout=remapped_table, stderr="")
        if cmd == ["npu-smi", "info"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=proc_phys7_busy, stderr="")
        raise AssertionError(f"unexpected command {cmd}")

    monkeypatch.setattr(accelerator.subprocess, "run", fake_run)

    # First hold the true physical lock gpu-7.lock as another process/owner.
    held_fd = gpu_locks.try_lock_card(0, tmp_path)
    assert held_fd is not None
    assert (tmp_path / "gpu-7.lock").exists()
    assert not (tmp_path / "gpu-0.lock").exists()
    assert gpu_locks.foreign_pids(0) == [309111]

    try:
        # When npu-smi info -m times out, occupancy fails closed ([-1]), lock
        # refuses to fall back to gpu-0.lock, and exclusive_gpus rejects.
        timeout_mapping["enabled"] = True
        assert gpu_locks.foreign_pids(0) == [-1]
        assert gpu_locks.try_lock_card(0, tmp_path) is None
        assert not (tmp_path / "gpu-0.lock").exists()
        with pytest.raises(gpu_lease.NoGpuAvailable):
            with gpu_lease.exclusive_gpus(gpu_indices=[0], lock_dir=tmp_path):
                pass
        assert not (tmp_path / "gpu-0.lock").exists()
    finally:
        gpu_locks.unlock_card(held_fd)

    # Verify one successful lease attempt shares a single npu-smi info -m snapshot
    # across both lock acquisition and occupancy checking.
    timeout_mapping["enabled"] = False
    timeout_mapping["mapping_calls"] = 0

    def fake_run_idle(cmd, **_kw):
        if cmd == ["npu-smi", "info", "-m"]:
            timeout_mapping["mapping_calls"] += 1
            return subprocess.CompletedProcess(cmd, 0, stdout=remapped_table, stderr="")
        if cmd == ["npu-smi", "info"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="| No running processes found in NPU 7 |", stderr=""
            )
        raise AssertionError(f"unexpected command {cmd}")

    monkeypatch.setattr(accelerator.subprocess, "run", fake_run_idle)
    with gpu_lease.exclusive_gpus(gpu_indices=[0], lock_dir=tmp_path) as leased:
        assert leased == [0]
    assert timeout_mapping["mapping_calls"] == 1


def test_run_benchmark_rejects_npu_event_and_records_npu_graph_default(monkeypatch):
    pytest.importorskip("torch")
    import torch
    from kda.harness import bench_common, pipeline
    from kda.harness.size_policy import SizePolicy

    policy = SizePolicy(all_large=True)

    class _FakeNpuWorker:
        isolated_candidate = True

        def __init__(self, timer_name: str, verifies: bool):
            self._timer_name = timer_name
            self.verifies_kernel_launch = verifies

        def __call__(self, x):
            return x + 1

        def assert_quiescent(self):
            return None

        def close(self):
            return None

        def respawn(self):
            return None

    fake_dev = SimpleNamespace(type="npu", index=0)
    monkeypatch.setattr(bench_common, "capture_environment", lambda _d: {"device": "npu"})
    monkeypatch.setattr(bench_common, "_emit_output_jsonl", lambda *_a, **_k: None)
    monkeypatch.setattr(bench_common, "summarize", lambda *_a, **_k: None)
    monkeypatch.setattr(
        bench_common,
        "time_fn",
        lambda *_a, **_k: (0.2, "mspti"),
    )
    monkeypatch.setattr(pipeline, "synchronize", lambda *_a, **_k: None)

    wl = [{"suite": "official", "id": "w1", "axes": {"M": 64}, "raw": None}]
    mk_in = lambda _e, _d: (torch.ones(4),)
    base = lambda x: x + 1

    # 1. Authoritative scoring refuses diagnostic npu_event timer.
    ev_worker = _FakeNpuWorker("npu_event", verifies=False)
    with pytest.raises(RuntimeError, match="diagnostic-only"):
        bench_common.run_benchmark(
            name="test_op",
            workloads=wl,
            make_inputs=mk_in,
            baseline_fn=base,
            candidate_fn=ev_worker,
            device=fake_dev,
            warmup=0,
            iters=1,
            trials=1,
            atol=1e-3,
            rtol=1e-3,
            required_matched_ratio=None,
            group_axis="M",
            size_policy=policy,
        )

    # 2. Even if a mocked worker omits verifies_kernel_launch, returning timer='npu_event'
    # during Stage 4 is still rejected on the authoritative path.
    sneaky_worker = _FakeNpuWorker("mspti", verifies=True)
    monkeypatch.setattr(
        bench_common,
        "_time_isolated_candidate",
        lambda **_kw: (0.1, "npu_event", (True, 0.0, 0.0, 1.0, "ok")),
    )
    with pytest.raises(RuntimeError, match="diagnostic-only"):
        bench_common.run_benchmark(
            name="test_op",
            workloads=wl,
            make_inputs=mk_in,
            baseline_fn=base,
            candidate_fn=sneaky_worker,
            device=fake_dev,
            warmup=0,
            iters=1,
            trials=1,
            atol=1e-3,
            rtol=1e-3,
            required_matched_ratio=None,
            group_axis="M",
            size_policy=policy,
        )

    # 3. Default timing_mode='cuda_graph' resolves to 'npu_graph' on NPU devices.
    mspti_worker = _FakeNpuWorker("mspti", verifies=True)
    monkeypatch.setattr(
        bench_common,
        "_time_isolated_candidate",
        lambda **_kw: (0.1, "mspti", (True, 0.0, 0.0, 1.0, "ok")),
    )
    rows = bench_common.run_benchmark(
        name="test_op",
        workloads=wl,
        make_inputs=mk_in,
        baseline_fn=base,
        candidate_fn=mspti_worker,
        device=fake_dev,
        warmup=0,
        iters=1,
        trials=1,
        atol=1e-3,
        rtol=1e-3,
        required_matched_ratio=None,
        group_axis="M",
        size_policy=policy,
    )
    assert len(rows) == 1
    assert rows[0]["timing_mode"] == "npu_graph"
    assert rows[0]["speedup"] == pytest.approx(2.0)

    # 4. Explicit diagnostic opt-in still works when callers request it directly.
    diag_rows = pipeline.run_layered_benchmark(
        name="test_op",
        workloads=wl,
        make_inputs=mk_in,
        baseline_fn=base,
        candidate_fn=ev_worker,
        device=fake_dev,
        warmup=0,
        iters=1,
        trials=1,
        atol=1e-3,
        rtol=1e-3,
        required_matched_ratio=None,
        group_axis="M",
        size_policy=policy,
        allow_diagnostic_timer=True,
    )
    assert len(diag_rows) == 1
    assert diag_rows[0]["timing_mode"] == "npu_graph"


def test_spec_valid_languages_tracks_registry_and_workspace_docs_cover_ascend():
    from kda.tasks import languages, spec

    assert spec.VALID_LANGUAGES == tuple(languages.LANGUAGES)
    agents_md = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "kda"
        / "resources"
        / "agent_workspace"
        / "AGENTS.md"
    ).read_text(encoding="utf-8")
    assert "NPU Graph" in agents_md
    assert ".asc" in agents_md


def test_bench_record_gpu_name_works_on_npu_without_nvidia_smi(monkeypatch):
    import importlib.util

    script = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "kda"
        / "resources"
        / "agent_workspace"
        / "scripts"
        / "bench_record.py"
    )
    spec = importlib.util.spec_from_file_location("_test_bench_record", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setenv("KDA_ACCELERATOR", "npu")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3")
    monkeypatch.setattr(
        accelerator,
        "query_npu_smi_summary",
        lambda idx, **_k: (f"Ascend950DT_9582_{idx}", "25.1.rc3"),
    )
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError("nvidia-smi")),
    )
    assert mod.gpu_name() == "Ascend950DT_9582_3 (driver 25.1.rc3)"

    # When neither nvidia-smi nor npu-smi yields a model, returns 'unknown' instead of crashing.
    monkeypatch.setenv("KDA_ACCELERATOR", "cuda")
    assert mod.gpu_name() == "unknown"
