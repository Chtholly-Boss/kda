# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hardware-model-agnostic authoritative timing for Ascend NPUs (MSPTI + cold L2).

Mirrors KDA's CUPTI timing discipline on NVIDIA GPUs:
  - Uses ``mspti.KernelMonitor`` to capture device-side hardware kernel start/end
    timestamps directly from the NPU (spanning ``[min(start), max(end)]`` across
    all kernels launched by one call, including multi-kernel dispatch gaps) and
    rejects zero-kernel calls.
  - Rejects silent fallback to inflated host/event timers unless explicitly opted
    in via ``KDA_NPU_TIMER=event`` for diagnostic use on legacy toolchains lacking
    MSPTI. Event mode cannot prove an NPU kernel executed and is diagnostic-only.
  - Flushes L2 strictly *after* per-iteration input preparation (so host/parent
    input generation never re-warms L2 before the timed kernel), using hardware
    ``aclrtDeviceL2CacheFlush`` when available or a dynamically sized clean
    read-only reduction (``max(2 * L2_cache_size, 64 MiB)``).
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata
import math
import os
import statistics
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from .accelerator import (
    WARMUP_MIN_S,
    ensure_torch_npu,
    graph_api,
    keep_card_busy,
    l2_cache_size_bytes,
    synchronize,
)

# Floor for cold-L2 eviction when a driver does not report L2_cache_size.
DEFAULT_L2_CACHE_BYTES = 128 << 20
MIN_L2_FLUSH_BYTES = 64 << 20
# MSPTI activity buffer drain bounds (seconds).
_DRAIN_POLL_S = 0.001
_DRAIN_SETTLE_S = 0.002
_DRAIN_TIMEOUT_S = 1.0

_event_fallback_warned = False


def mspti_version() -> str:
    """Installed ``mspti`` package version, or ``"missing"``."""
    for dist in ("mspti", "mindstudio-mspti"):
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
    try:
        mod = importlib.import_module("mspti")
        return str(getattr(mod, "__version__", "installed"))
    except (ImportError, OSError):
        return "missing"


def require_mspti() -> Any:
    """Import and return ``mspti``; fail closed if unavailable."""
    try:
        mod = importlib.import_module("mspti")
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "MSPTI Python bindings are unavailable; silent timer fallback is forbidden "
            "(set KDA_NPU_TIMER=event only for diagnostics on legacy CANN without MSPTI)"
        ) from exc
    if not hasattr(mod, "KernelMonitor"):
        raise RuntimeError("mspti module does not expose KernelMonitor")
    return mod


def npu_cold_l2_flush_bytes(torch_mod: Any, device: Any) -> int:
    """Compute cold-L2 flush size dynamically as ``max(2 * L2_cache_size, 64 MiB)``."""
    l2_bytes = l2_cache_size_bytes(torch_mod, device)
    if l2_bytes is None:
        l2_bytes = DEFAULT_L2_CACHE_BYTES
    return max(2 * l2_bytes, MIN_L2_FLUSH_BYTES)


keep_npu_busy = keep_card_busy


class _AclHardwareL2Flusher:
    """Hardware-native L2 flush via ``libascendcl.so:aclrtDeviceL2CacheFlush``.

    Flushes device L2 without launching extra NPU kernels into MSPTI or leaving
    dirty write-back lines. Callers synchronize the stream before calling flush.
    """

    emits_kernel: bool = False

    def __init__(self, lib_name: str = "libascendcl.so") -> None:
        lib = ctypes.CDLL(lib_name, mode=ctypes.RTLD_GLOBAL)
        fn = getattr(lib, "aclrtDeviceL2CacheFlush")
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_int
        self._fn = fn

    def flush(self) -> None:
        rc = self._fn(None)
        if rc != 0:
            raise RuntimeError(f"aclrtDeviceL2CacheFlush failed with {rc}")


class L2ReadFlusher:
    """Clean read-only L2 cache flusher (single float32 reduction, zero dirty writeback)."""

    emits_kernel: bool = True

    def __init__(
        self, torch_mod: Any, device: Any, *, flush_bytes: int | None = None
    ) -> None:
        self._torch = torch_mod
        self._device = device
        self.flush_bytes = (
            flush_bytes
            if flush_bytes is not None
            else npu_cold_l2_flush_bytes(torch_mod, device)
        )
        n_elems = max(1, self.flush_bytes // 4)
        self._buf = torch_mod.ones(n_elems, dtype=torch_mod.float32, device=device)

    def flush(self) -> None:
        _ = self._buf.sum()


def make_l2_flusher(torch_mod: Any, device: Any) -> Any:
    """Return hardware ``aclrtDeviceL2CacheFlush`` flusher when available, else clean read-flush."""
    if os.environ.get("KDA_NPU_L2_FLUSH", "").strip().lower() != "read":
        try:
            return _AclHardwareL2Flusher()
        except (OSError, AttributeError):
            pass
    return L2ReadFlusher(torch_mod, device)


def _drain_records(
    mon: Any,
    lock: threading.Lock,
    bucket: list[tuple[int, int]],
    *,
    expect_nonempty: bool,
    timeout_s: float = _DRAIN_TIMEOUT_S,
) -> list[tuple[int, int]]:
    """Flush MSPTI's async buffer and collect ``(start_ns, end_ns)`` records."""
    got: list[tuple[int, int]] = []
    deadline = time.perf_counter() + timeout_s
    while True:
        mon.flush_all()
        with lock:
            if bucket:
                got.extend(bucket)
                bucket.clear()
        if got or not expect_nonempty or time.perf_counter() >= deadline:
            break
        time.sleep(_DRAIN_POLL_S)
    time.sleep(_DRAIN_SETTLE_S)
    mon.flush_all()
    with lock:
        if bucket:
            got.extend(bucket)
            bucket.clear()
    return got


def span_ms_from_records(records: list[tuple[int, int]]) -> float:
    """Compute wall span in milliseconds from hardware ``(start_ns, end_ns)`` kernel pairs."""
    valid = [(s, e) for s, e in records if e > s]
    if not valid:
        raise RuntimeError("MSPTI recorded no NPU kernel execution for timed call")
    t_start = min(s for s, _ in valid)
    t_end = max(e for _, e in valid)
    elapsed_ms = (t_end - t_start) / 1_000_000.0
    if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
        raise RuntimeError(f"MSPTI returned invalid kernel span: {elapsed_ms!r}")
    return elapsed_ms


class TrustedNpuTimer:
    """Authoritative NPU timer bound before any untrusted candidate code is imported."""

    estimation_calls: int = 0

    def __init__(
        self,
        device: Any,
        *,
        torch_mod: Any = None,
        mode: str | None = None,
        cold_l2_cache: bool = True,
    ) -> None:
        global _event_fallback_warned
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        ensure_torch_npu(torch_mod)
        self._torch = torch_mod
        self._device = device
        self._cold_l2_cache = cold_l2_cache
        requested = (mode or os.environ.get("KDA_NPU_TIMER", "mspti")).strip().lower()
        if requested not in ("mspti", "event"):
            raise ValueError(
                f"unsupported KDA_NPU_TIMER={requested!r}, expected 'mspti' or 'event'"
            )
        self.timer_name = requested if requested == "mspti" else "npu_event"
        self.verifies_kernel_launch = requested == "mspti"
        if requested == "event" and not _event_fallback_warned:
            _event_fallback_warned = True
            sys.stderr.write(
                "kda: KDA_NPU_TIMER=event is diagnostic-only and cannot verify NPU "
                "kernel launches (use MSPTI for authoritative scoring)\n"
            )
        self._mspti = require_mspti() if requested == "mspti" else None
        self._npu = torch_mod.npu
        self._sync_fn = lambda: synchronize(self._torch, self._device)
        self._flusher = (
            make_l2_flusher(self._torch, self._device) if cold_l2_cache else None
        )
        self._keep_busy = keep_card_busy
        self._warmup_min_s = WARMUP_MIN_S
        self._clock = time.perf_counter
        self._sleep = time.sleep
        self._float = float
        self._isfinite = math.isfinite

    def reset_persisting_l2(self) -> None:
        """No-op hook matching CUDA's persisting L2 reset interface."""

    def synchronize(self) -> None:
        self._sync_fn()

    def _run_step(
        self,
        invoke: Callable[..., Any],
        prepared: Any,
        has_prepare: bool,
    ) -> Any:
        return invoke(prepared) if has_prepare else invoke()

    def _measure_mspti(
        self,
        invoke: Callable[..., Any],
        *,
        warmup: int,
        iters: int,
        cold_l2: bool,
        prepare: Callable[[], Any] | None = None,
        finalize: Callable[[Any, Any, float], None] | None = None,
    ) -> list[float]:
        has_prepare = prepare is not None
        for _ in range(warmup):
            prepared = prepare() if has_prepare else None
            t_start = time.monotonic_ns()
            outcome = self._run_step(invoke, prepared, has_prepare)
            self.synchronize()
            call_wall_ms = (time.monotonic_ns() - t_start) / 1_000_000.0
            if finalize is not None:
                finalize(prepared, outcome, call_wall_ms)
        self.synchronize()

        lock = threading.Lock()
        bucket: list[tuple[int, int]] = []

        def on_kernel(data: Any) -> None:
            start = int(getattr(data, "start", 0))
            end = int(getattr(data, "end", 0))
            with lock:
                bucket.append((start, end))

        mon = self._mspti.KernelMonitor()
        rc = mon.start(on_kernel)
        ok_code = self._mspti.MsptiResult.MSPTI_SUCCESS
        if rc != ok_code:
            raise RuntimeError(f"MSPTI KernelMonitor.start failed: {rc!r}")
        try:
            _drain_records(mon, lock, bucket, expect_nonempty=False)
            times: list[float] = []
            for _ in range(iters):
                # Prepare inputs first so input generation/IPC cannot re-warm L2
                # before the cold-L2 flush or pollute the kernel record bucket.
                prepared = prepare() if has_prepare else None
                if has_prepare:
                    self.synchronize()
                    _drain_records(mon, lock, bucket, expect_nonempty=False)
                if cold_l2 and self._flusher is not None:
                    self.synchronize()
                    self._flusher.flush()
                    if getattr(self._flusher, "emits_kernel", True):
                        self.synchronize()
                        _drain_records(mon, lock, bucket, expect_nonempty=True)
                t_start = time.monotonic_ns()
                outcome = self._run_step(invoke, prepared, has_prepare)
                self.synchronize()
                call_wall_ms = (time.monotonic_ns() - t_start) / 1_000_000.0
                got = _drain_records(mon, lock, bucket, expect_nonempty=True)
                times.append(self._float(span_ms_from_records(got)))
                if finalize is not None:
                    finalize(prepared, outcome, call_wall_ms)
            return times
        finally:
            mon.stop()

    def _measure_event(
        self,
        invoke: Callable[..., Any],
        *,
        warmup: int,
        iters: int,
        cold_l2: bool,
        prepare: Callable[[], Any] | None = None,
        finalize: Callable[[Any, Any, float], None] | None = None,
    ) -> list[float]:
        event_cls = self._npu.Event
        has_prepare = prepare is not None
        for _ in range(warmup):
            prepared = prepare() if has_prepare else None
            t_start = time.monotonic_ns()
            outcome = self._run_step(invoke, prepared, has_prepare)
            self.synchronize()
            call_wall_ms = (time.monotonic_ns() - t_start) / 1_000_000.0
            if finalize is not None:
                finalize(prepared, outcome, call_wall_ms)
        self.synchronize()
        times: list[float] = []
        for _ in range(iters):
            prepared = prepare() if has_prepare else None
            if cold_l2 and self._flusher is not None:
                self.synchronize()
                self._flusher.flush()
                if getattr(self._flusher, "emits_kernel", True):
                    self.synchronize()
            e0 = event_cls(enable_timing=True)
            e1 = event_cls(enable_timing=True)
            t_start = time.monotonic_ns()
            e0.record()
            outcome = self._run_step(invoke, prepared, has_prepare)
            e1.record()
            self.synchronize()
            call_wall_ms = (time.monotonic_ns() - t_start) / 1_000_000.0
            ms = self._float(e0.elapsed_time(e1))
            if not self._isfinite(ms) or ms <= 0:
                raise RuntimeError(f"NPU Event returned invalid timing: {ms!r}")
            times.append(ms)
            if finalize is not None:
                finalize(prepared, outcome, call_wall_ms)
        return times

    def measure(
        self,
        invoke: Callable[..., Any],
        *,
        warmup: int,
        iters: int,
        use_cuda_graph: bool = False,
        keep_busy: bool = False,
        prepare: Callable[[], Any] | None = None,
        finalize: Callable[[Any, Any, float], None] | None = None,
    ) -> list[float]:
        del use_cuda_graph
        if keep_busy:
            if prepare is not None:
                raise ValueError("keep_busy is incompatible with stateful prepare()")
            self._keep_busy(
                invoke,
                self._sync_fn,
                self._warmup_min_s,
                self._clock,
                self._sleep,
            )
        if self._mspti is not None:
            times = self._measure_mspti(
                invoke,
                warmup=warmup,
                iters=iters,
                cold_l2=self._cold_l2_cache,
                prepare=prepare,
                finalize=finalize,
            )
        else:
            times = self._measure_event(
                invoke,
                warmup=warmup,
                iters=iters,
                cold_l2=self._cold_l2_cache,
                prepare=prepare,
                finalize=finalize,
            )
        if len(times) != iters or any(not self._isfinite(v) or v <= 0 for v in times):
            raise RuntimeError(f"NPU timer returned invalid timings: {times!r}")
        return times


def time_npu_fn(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    device: Any,
    warmup: int,
    iters: int,
    use_graph: bool = True,
    *,
    aggregate: Callable[[list[float]], float] = statistics.median,
    keep_busy: bool = True,
    cold_l2_cache: bool = True,
    torch_mod: Any = None,
) -> tuple[float, str]:
    """Time ``fn(*args)`` on an Ascend NPU using MSPTI and dynamic cold-L2 eviction."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    ensure_torch_npu(torch_mod)
    timer = TrustedNpuTimer(device, torch_mod=torch_mod, cold_l2_cache=cold_l2_cache)

    def invoke_eager():
        with torch_mod.no_grad():
            return fn(*args)

    if use_graph:
        npu_mod = torch_mod.npu
        side = npu_mod.Stream()
        side.wait_stream(npu_mod.current_stream())
        with npu_mod.stream(side):
            for _ in range(max(3, warmup)):
                invoke_eager()
        npu_mod.current_stream().wait_stream(side)
        synchronize(torch_mod, device)
        graph_cls, graph_ctx = graph_api(torch_mod, device)
        graph = graph_cls()
        with graph_ctx(graph):
            _ = invoke_eager()
        synchronize(torch_mod, device)
        times = timer.measure(
            graph.replay,
            warmup=warmup,
            iters=iters,
            use_cuda_graph=False,
            keep_busy=keep_busy,
        )
    else:
        times = timer.measure(
            invoke_eager,
            warmup=warmup,
            iters=iters,
            use_cuda_graph=False,
            keep_busy=keep_busy,
        )
    return aggregate(times), timer.timer_name


__all__ = [
    "DEFAULT_L2_CACHE_BYTES",
    "MIN_L2_FLUSH_BYTES",
    "WARMUP_MIN_S",
    "L2ReadFlusher",
    "TrustedNpuTimer",
    "keep_npu_busy",
    "make_l2_flusher",
    "mspti_version",
    "npu_cold_l2_flush_bytes",
    "require_mspti",
    "span_ms_from_records",
    "time_npu_fn",
]
