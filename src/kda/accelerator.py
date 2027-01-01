# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hardware-model-agnostic accelerator helpers for CUDA GPUs and Ascend NPUs.

Every runtime query (device count, memory, L2 size, core counts, driver/toolkit
versions, and foreign compute PIDs) is discovered dynamically at runtime without
hardcoding SKU-specific constants.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

AcceleratorKind = Literal["cuda", "npu"]

CUDA_VISIBLE_ENV = "CUDA_VISIBLE_DEVICES"
ASCEND_VISIBLE_ENV = "ASCEND_RT_VISIBLE_DEVICES"

ASCEND_RUNTIME_ENV_KEYS: tuple[str, ...] = (
    "ASCEND_RT_VISIBLE_DEVICES",
    "ASCEND_HOME_PATH",
    "ASCEND_TOOLKIT_HOME",
    "ASCEND_TOOLKIT_LATEST_HOME",
    "ASCEND_OPP_PATH",
    "ASCEND_AICPU_PATH",
    "ASCEND_CACHE_PATH",
    "TOOLCHAIN_HOME",
    "ATB_HOME_PATH",
    "HCCL_WHITELIST_DISABLE",
    "TASK_QUEUE_ENABLE",
    "ACLNN_CACHE_LIMIT",
)

_NPU_LIST_ID_RE = re.compile(r"^\s*NPU\s+ID\s*:\s*(\d+)\s*$")
_NPU_PROC_HEADER_RE = re.compile(r"NPU\s+ID.*Process\s+id", re.IGNORECASE)
_NPU_NO_PROC_RE = re.compile(r"No\s+running\s+processes", re.IGNORECASE)
_CANN_VERSION_RE = re.compile(r"^\s*version\s*=\s*(.+?)\s*$", re.IGNORECASE)


def device_type_of(device: Any) -> str:
    """Return the normalized torch device type (``"cuda"``, ``"npu"``, ``"cpu"``, ...)."""
    if device is None:
        return ""
    dtype = getattr(device, "type", None)
    if isinstance(dtype, str):
        return dtype.lower()
    text = str(device).strip().lower()
    return text.split(":", 1)[0] if text else ""


def ensure_torch_npu(torch_mod: Any = None) -> bool:
    """Ensure ``torch_npu`` is imported when running against a real PyTorch install.

    Leaves synthetic/mocked ``torch`` modules in unit tests untouched.
    """
    if torch_mod is None:
        try:
            import torch as torch_mod  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            return False
    if hasattr(torch_mod, "npu"):
        return True
    # Only attempt to import torch_npu when torch is a real installed package, not a
    # unit-test stub module.
    if not getattr(torch_mod, "__file__", None):
        return False
    try:
        import torch_npu  # noqa: F401, PLC0415
    except Exception:  # noqa: BLE001
        return False
    return hasattr(torch_mod, "npu")


def _module_available(torch_mod: Any, attr: str) -> bool:
    mod = getattr(torch_mod, attr, None)
    is_avail = getattr(mod, "is_available", None)
    if not callable(is_avail):
        return False
    try:
        return bool(is_avail())
    except Exception:  # noqa: BLE001
        return False


def has_accelerator(torch_mod: Any) -> bool:
    """Return True if either CUDA or Ascend NPU is available in ``torch_mod``."""
    if _module_available(torch_mod, "cuda"):
        return True
    if ensure_torch_npu(torch_mod) and _module_available(torch_mod, "npu"):
        return True
    return False


def detect_accelerator(
    device: Any = None,
    *,
    torch_mod: Any = None,
    env: Mapping[str, str] | None = None,
) -> AcceleratorKind:
    """Detect whether the active accelerator backend is ``"cuda"`` or ``"npu"``."""
    kind = device_type_of(device)
    if kind in ("cuda", "npu"):
        return kind  # type: ignore[return-value]

    environ = os.environ if env is None else env
    override = environ.get("KDA_ACCELERATOR", "").strip().lower()
    if override in ("cuda", "npu"):
        return override  # type: ignore[return-value]

    if torch_mod is not None:
        if _module_available(torch_mod, "cuda"):
            return "cuda"
        if ensure_torch_npu(torch_mod) and _module_available(torch_mod, "npu"):
            return "npu"
        # Minimal unit-test stubs that define only `torch.cuda` stay on CUDA even on NPU hosts.
        if hasattr(torch_mod, "cuda") and not hasattr(torch_mod, "npu"):
            return "cuda"

    has_cuda_env = CUDA_VISIBLE_ENV in environ or bool(
        environ.get("NVIDIA_VISIBLE_DEVICES")
    )
    has_ascend_env = ASCEND_VISIBLE_ENV in environ
    if has_cuda_env and not has_ascend_env:
        return "cuda"
    if has_ascend_env and not has_cuda_env:
        return "npu"
    if shutil.which("nvidia-smi"):
        return "cuda"
    if shutil.which("npu-smi"):
        return "npu"
    return "cuda"


def visible_devices_env_var(kind: AcceleratorKind | None = None) -> str:
    """Environment variable controlling visible device indices for ``kind``."""
    resolved = kind or detect_accelerator()
    return ASCEND_VISIBLE_ENV if resolved == "npu" else CUDA_VISIBLE_ENV


def backend_module(torch_mod: Any, device: Any = None) -> Any:
    """Return ``torch.cuda`` or ``torch.npu`` for ``device``."""
    kind = detect_accelerator(device, torch_mod=torch_mod)
    if kind == "npu":
        ensure_torch_npu(torch_mod)
        return torch_mod.npu
    return torch_mod.cuda


def init_device(torch_mod: Any, device: Any = None) -> None:
    """Initialize the active accelerator runtime (``init()`` when supported)."""
    mod = backend_module(torch_mod, device)
    init = getattr(mod, "init", None)
    if callable(init):
        init()


def set_device(torch_mod: Any, device: Any) -> None:
    mod = backend_module(torch_mod, device)
    setter = getattr(mod, "set_device", None)
    if callable(setter):
        setter(device)


def current_device(torch_mod: Any, device: Any = None) -> int:
    mod = backend_module(torch_mod, device)
    getter = getattr(mod, "current_device", None)
    return int(getter()) if callable(getter) else 0


def synchronize(torch_mod: Any, device: Any = None) -> None:
    """Synchronize CUDA or NPU execution, or no-op on CPU."""
    dtype = device_type_of(device)
    if dtype == "cpu":
        return
    mod = backend_module(torch_mod, device)
    sync = getattr(mod, "synchronize", None)
    if not callable(sync):
        return
    if device is None:
        sync()
        return
    try:
        sync(device)
    except TypeError:
        sync()


def graph_api(torch_mod: Any, device: Any = None) -> tuple[Any, Any]:
    """Return ``(GraphClass, graph_context_manager)`` for ``device``."""
    kind = detect_accelerator(device, torch_mod=torch_mod)
    mod = backend_module(torch_mod, device)
    if kind == "npu":
        graph_cls = getattr(mod, "NPUGraph", None)
        graph_ctx = getattr(mod, "graph", None)
        if graph_cls is None or graph_ctx is None:
            raise RuntimeError("torch_npu does not expose NPUGraph / torch.npu.graph")
        return graph_cls, graph_ctx
    return mod.CUDAGraph, mod.graph


def l2_cache_size_bytes(torch_mod: Any, device: Any) -> int | None:
    """Return the device's L2 cache size in bytes when exposed by PyTorch, else None."""
    try:
        props = backend_module(torch_mod, device).get_device_properties(device)
    except Exception:  # noqa: BLE001
        return None
    for attr in ("L2_cache_size", "l2_cache_size"):
        value = getattr(props, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def parse_npu_smi_device_ids(output: str) -> list[int]:
    """Parse physical NPU IDs from ``npu-smi info -l`` or ``npu-smi info -m``."""
    ids: list[int] = []
    for line in output.splitlines():
        m = _NPU_LIST_ID_RE.match(line)
        if m:
            ids.append(int(m.group(1)))
    if ids:
        return list(dict.fromkeys(ids))
    # Fallback for `npu-smi info -m` table rows: `<npu_id> <slot_id> <chip_id> ...`
    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit():
            ids.append(int(parts[0]))
    return list(dict.fromkeys(ids))


def query_npu_smi_device_ids(timeout: int = 60) -> list[int]:
    """Return all NPU indices reported by ``npu-smi info -l`` (empty if unavailable)."""
    for cmd in (["npu-smi", "info", "-l"], ["npu-smi", "info", "-m"]):
        try:
            done = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        ids = parse_npu_smi_device_ids(done.stdout)
        if ids:
            return ids
    return []


def parse_npu_smi_kv(output: str) -> dict[str, str]:
    """Parse ``Key : Value`` lines produced by ``npu-smi info -t <type>``."""
    parsed: dict[str, str] = {}
    for line in output.splitlines():
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        k = " ".join(key.strip().split())
        v = val.strip()
        if k and v:
            parsed[k] = v
    return parsed


def query_npu_smi_kv(
    npu_id: int | str, info_type: str, *, timeout: int = 60
) -> dict[str, str]:
    """Query ``npu-smi info -t <info_type>`` across single-chip and multi-chip Ascend models.

    Some Ascend generations reject ``-c 0`` (e.g. Ascend 950DT) while others require it
    (e.g. Ascend 910B/910C). Try without ``-c`` first, then retry with ``-c 0``.
    """
    for extra in ((), ("-c", "0")):
        try:
            done = subprocess.run(
                ["npu-smi", "info", "-t", info_type, "-i", str(npu_id), *extra],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return {}
        if done.returncode == 0:
            kv = parse_npu_smi_kv(done.stdout)
            if kv:
                return kv
    return {}


def parse_npu_smi_processes(
    output: str,
    npu_id: int | str,
    *,
    proc_root: Path | None = Path("/proc"),
) -> list[int]:
    """Extract running compute PIDs on ``npu_id`` from ``npu-smi info`` output.

    Supports both 4-column tables (bare-metal / 910) and 5-column tables with a
    ``Process id in container`` column (950 / containerized drivers). When both a
    host PID and a container PID appear, prefers the PID visible in ``proc_root``
    so namespace checks match the caller's ``/proc``.
    """
    target = str(int(npu_id))
    in_proc_section = False
    pids: list[int] = []
    for line in output.splitlines():
        if not in_proc_section:
            if _NPU_PROC_HEADER_RE.search(line):
                in_proc_section = True
            continue
        if not line.startswith("|") or _NPU_NO_PROC_RE.search(line):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        # First column may be `<npu_id>` or `<npu_id> <chip_id>` on multi-chip boards.
        first_tokens = cells[0].split()
        if not first_tokens or first_tokens[0] != target:
            continue
        # Second column holds host PID (possibly followed by spaces on older tables).
        host_tokens = cells[1].split()
        host_pid = int(host_tokens[0]) if host_tokens and host_tokens[0].isdigit() else None
        container_pid = None
        if len(cells) >= 5:
            ctok = cells[4].split()
            if ctok and ctok[0].isdigit():
                container_pid = int(ctok[0])
        if container_pid is not None and (
            proc_root is None or (proc_root / str(container_pid)).exists()
        ):
            chosen = container_pid
        elif host_pid is not None:
            chosen = host_pid
        else:
            continue
        if chosen not in pids:
            pids.append(chosen)
    return pids


def query_npu_smi_processes(npu_id: int | str, *, timeout: int = 60) -> list[int]:
    """Return active compute PIDs on ``npu_id`` via ``npu-smi info``."""
    try:
        done = subprocess.run(
            ["npu-smi", "info"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if done.returncode != 0:
        return []
    return parse_npu_smi_processes(done.stdout, npu_id)


def query_npu_smi_summary(npu_id: int | str, *, timeout: int = 60) -> tuple[str, str]:
    """Return ``(model, driver_version)`` for one NPU, or ``("unknown", "unknown")``."""
    board = query_npu_smi_kv(npu_id, "board", timeout=timeout)
    chip = board.get("Chip Name", "").strip()
    npu_name = board.get("NPU Name", "").strip()
    if chip and npu_name and npu_name not in chip:
        model = f"{chip}_{npu_name}"
    else:
        model = chip or npu_name or "unknown"
    driver = (
        board.get("Software Version")
        or board.get("Firmware Version")
        or "unknown"
    ).strip() or "unknown"
    return model, driver


def query_cann_version(
    *, env: Mapping[str, str] | None = None, timeout: int = 60
) -> str:
    """Discover the installed CANN toolkit version dynamically."""
    environ = os.environ if env is None else env
    roots: list[Path] = []
    for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_TOOLKIT_LATEST_HOME"):
        raw = environ.get(key, "").strip()
        if raw:
            roots.append(Path(raw))
    roots.append(Path("/usr/local/Ascend/ascend-toolkit/latest"))

    for root in roots:
        candidates = (
            root / "aarch64-linux" / "ascend_toolkit_install.info",
            root / "x86_64-linux" / "ascend_toolkit_install.info",
            root / "version.cfg",
        )
        for path in candidates:
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for line in text.splitlines():
                m = _CANN_VERSION_RE.match(line)
                if m:
                    return f"CANN {m.group(1).strip()}"
            first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
            if first:
                return f"CANN {first}"

    # Fallback: `bisheng --version`
    try:
        done = subprocess.run(
            ["bisheng", "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=dict(environ),
            check=False,
        )
        if done.returncode == 0:
            line = next((ln.strip() for ln in done.stdout.splitlines() if ln.strip()), "")
            if line:
                return line
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def npu_device_environment(torch_mod: Any, device: Any) -> dict[str, Any]:
    """Capture hardware-agnostic Ascend NPU device metadata for benchmark provenance."""
    index = getattr(device, "index", None)
    if index is None:
        index = current_device(torch_mod, device)
    visible = os.environ.get(ASCEND_VISIBLE_ENV, "").strip()
    physical = str(index)
    if visible:
        tokens = [tok.strip() for tok in visible.split(",") if tok.strip()]
        if 0 <= index < len(tokens):
            physical = tokens[index]

    board = query_npu_smi_kv(physical, "board")
    common = query_npu_smi_kv(physical, "common")
    memory = query_npu_smi_kv(physical, "memory")
    model, driver = query_npu_smi_summary(physical)

    props = backend_module(torch_mod, device).get_device_properties(device)
    uuid = str(getattr(props, "uuid", "") or board.get("Serial Number", "unknown"))

    return {
        "npu_physical_id": physical,
        "npu_uuid": uuid,
        "npu_smi_name": model,
        "driver_version": driver,
        "firmware_version": board.get("Firmware Version", "unknown"),
        "aicore_count": common.get(
            "Aicore Count", str(getattr(props, "cube_core_num", "unknown"))
        ),
        "vector_core_count": str(getattr(props, "vector_core_num", "unknown")),
        "aicore_freq_mhz": common.get("Aicore Freq(MHZ)", "unknown"),
        "aicore_cur_freq_mhz": common.get("Aicore curFreq(MHZ)", "unknown"),
        "hbm_capacity_mb": memory.get("HBM Capacity(MB)", "unknown"),
        "hbm_clock_mhz": memory.get("HBM Clock Speed(MHz)", "unknown"),
        "realtime_power_w": common.get("NPU Real-time Power(W)", "unknown"),
        "temperature_c": common.get("Temperature(C)", "unknown"),
    }


__all__ = [
    "ASCEND_RUNTIME_ENV_KEYS",
    "ASCEND_VISIBLE_ENV",
    "CUDA_VISIBLE_ENV",
    "AcceleratorKind",
    "backend_module",
    "current_device",
    "detect_accelerator",
    "device_type_of",
    "ensure_torch_npu",
    "graph_api",
    "has_accelerator",
    "init_device",
    "l2_cache_size_bytes",
    "npu_device_environment",
    "parse_npu_smi_device_ids",
    "parse_npu_smi_kv",
    "parse_npu_smi_processes",
    "query_cann_version",
    "query_npu_smi_device_ids",
    "query_npu_smi_kv",
    "query_npu_smi_processes",
    "query_npu_smi_summary",
    "set_device",
    "synchronize",
    "visible_devices_env_var",
]
