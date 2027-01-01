# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hardware-model-agnostic accelerator helpers for CUDA GPUs and Ascend NPUs.

Lives under :mod:`kda.harness` so both Judge snapshots and staged agent
workspaces automatically include it alongside the rest of the benchmark harness.
Every runtime query (device topology, memory, L2 size, core counts, driver /
toolkit versions, and foreign compute PIDs) is discovered dynamically without
hardcoding SKU-specific constants.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

AcceleratorKind = Literal["cuda", "npu"]

CUDA_VISIBLE_ENV = "CUDA_VISIBLE_DEVICES"
ASCEND_VISIBLE_ENV = "ASCEND_RT_VISIBLE_DEVICES"

# Shared duty-cycle warmup floor used by CUDA and Ascend isolated workers.
WARMUP_MIN_S = 0.1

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
_NPU_MAPPING_COL_RE = re.compile(
    r"NPU\s+ID|Slot\s+ID|Chip\s+ID|Chip\s+Logic\s+ID|Chip\s+Phy-?ID|Chip\s+Name",
    re.IGNORECASE,
)
# Matches both 950/container (`| NPU ID | Process id | ...`) and 910B/910C
# (`| NPU     Chip | Process id | ...`) process-table headers.
_NPU_PROC_HEADER_RE = re.compile(
    r"\|\s*NPU(?:\s+ID|\s+Chip)?\b.*Process\s+id", re.IGNORECASE
)
_NPU_NO_PROC_RE = re.compile(r"No\s+running\s+processes", re.IGNORECASE)
_CANN_VERSION_RE = re.compile(r"^\s*version\s*=\s*(.+?)\s*$", re.IGNORECASE)


class NpuMappingError(RuntimeError):
    """Raised when ``npu-smi info -m`` physical-to-logical identity cannot be verified."""


@dataclass(frozen=True)
class NpuChipInfo:
    """Physical-to-logical mapping row from ``npu-smi info -m``."""

    npu_id: int
    chip_id: int
    logic_id: int
    chip_name: str = ""

    @property
    def lock_key(self) -> str:
        """Stable per-physical-chip lock name independent of container logic ID."""
        if self.chip_id == 0:
            return f"gpu-{self.npu_id}"
        return f"gpu-{self.npu_id}-chip-{self.chip_id}"


def keep_card_busy(
    invoke: Callable[[], Any],
    sync: Callable[[], Any],
    seconds: float = WARMUP_MIN_S,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Run ``invoke`` for at least ``seconds``, idling after every call for as
    long as it took, up to the deadline: back to back, a compute-bound kernel
    would push the card into its power cap instead."""
    deadline = clock() + seconds
    while (began := clock()) < deadline:
        invoke()
        sync()
        now = clock()
        idle = now - began
        if now + idle > deadline:
            idle = deadline - now
        if idle > 0:
            sleep(idle)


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


def parse_npu_smi_mapping(output: str) -> list[NpuChipInfo]:
    """Parse ``npu-smi info -m`` into physical-to-logical :class:`NpuChipInfo` rows.

    Parses columns according to the table header so both 4-column tables
    (``NPU ID``, ``Chip ID``, ``Chip Logic ID``, ``Chip Name`` on 910B/910C/950)
    and 5-column 950DT tables (``NPU ID``, ``Slot ID``, ``Chip ID``,
    ``Chip Phy-ID``, ``Chip Name`` without ``Chip Logic ID``) are handled
    accurately. Skips non-compute rows such as MCU entries.
    """
    chips: list[NpuChipInfo] = []
    seen_logic: set[int] = set()
    col_idx: dict[str, int] | None = None
    for line in output.splitlines():
        header_cols = [
            re.sub(r"\s+", " ", col.strip().lower()).replace("phyid", "phy-id")
            for col in _NPU_MAPPING_COL_RE.findall(line)
        ]
        if "npu id" in header_cols and "chip name" in header_cols:
            col_idx = {name: i for i, name in enumerate(header_cols)}
            continue

        parts = line.split()
        if col_idx is not None:
            npu_i = col_idx["npu id"]
            chip_i = col_idx.get("chip id")
            logic_i = col_idx.get("chip logic id")
            phy_i = col_idx.get("chip phy-id")
            name_i = col_idx["chip name"]
            needed = max(
                i for i in (npu_i, chip_i, logic_i, phy_i, name_i) if i is not None
            )
            if len(parts) <= needed:
                continue
            if not parts[npu_i].isdigit():
                continue
            if chip_i is not None and not parts[chip_i].isdigit():
                continue
            npu_id = int(parts[npu_i])
            chip_id = int(parts[chip_i]) if chip_i is not None else 0
            chip_name = " ".join(parts[name_i:]).strip()
            if logic_i is not None:
                if not parts[logic_i].isdigit():
                    continue
                logic_id = int(parts[logic_i])
            else:
                if chip_name.lower().startswith("mcu"):
                    continue
                if phy_i is not None and not parts[phy_i].isdigit():
                    continue
                logic_id = npu_id
                if logic_id in seen_logic and phy_i is not None:
                    logic_id = int(parts[phy_i])
        else:
            if len(parts) < 4:
                continue
            if not (parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit()):
                continue
            npu_id = int(parts[0])
            chip_id = int(parts[1])
            logic_id = int(parts[2])
            chip_name = " ".join(parts[3:]).strip()

        if logic_id in seen_logic:
            continue
        seen_logic.add(logic_id)
        chips.append(
            NpuChipInfo(
                npu_id=npu_id,
                chip_id=chip_id,
                logic_id=logic_id,
                chip_name=chip_name,
            )
        )
    return chips


def query_npu_smi_mapping(
    *, timeout: int = 60, strict: bool = False
) -> list[NpuChipInfo]:
    """Return physical-to-logical chip mappings from ``npu-smi info -m``.

    When ``strict=True``, propagates :class:`FileNotFoundError` if ``npu-smi`` is
    absent and raises :class:`NpuMappingError` on timeouts, command failures, or
    empty/unparseable output so lease/occupancy paths never guess a fallback ID.
    """
    try:
        done = subprocess.run(
            ["npu-smi", "info", "-m"],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError:
        if strict:
            raise
        return []
    except (OSError, subprocess.SubprocessError) as exc:
        if strict:
            raise NpuMappingError(f"npu-smi info -m failed: {exc}") from exc
        return []
    chips = parse_npu_smi_mapping(done.stdout)
    if strict and not chips:
        raise NpuMappingError("npu-smi info -m returned no recognized NPU chips")
    return chips


def resolve_npu_chip(
    logic_id: int | str,
    *,
    mapping: list[NpuChipInfo] | None = None,
    timeout: int = 60,
    strict: bool = False,
) -> NpuChipInfo | None:
    """Resolve a runtime ``logic_id`` to its physical ``(npu_id, chip_id)`` row."""
    target = int(logic_id)
    rows = (
        query_npu_smi_mapping(timeout=timeout, strict=strict)
        if mapping is None
        else mapping
    )
    for chip in rows:
        if chip.logic_id == target:
            return chip
    if strict:
        raise NpuMappingError(
            f"cannot resolve NPU logic ID {target} in npu-smi info -m mapping"
        )
    return None


def npu_physical_lock_key(
    logic_id: int | str,
    *,
    mapping: list[NpuChipInfo] | None = None,
    timeout: int = 60,
    strict: bool = True,
) -> str:
    """Return a stable physical lock key for ``logic_id`` on Ascend hosts.

    When ``npu-smi`` is absent on a CPU-only host, fails open to ``gpu-<logic_id>``.
    When ``strict=True`` and ``npu-smi info -m`` fails, times out, or omits
    ``logic_id``, raises :class:`NpuMappingError` rather than silently switching
    to a different lock file.
    """
    try:
        chip = resolve_npu_chip(
            logic_id, mapping=mapping, timeout=timeout, strict=strict
        )
    except FileNotFoundError:
        return f"gpu-{int(logic_id)}"
    if chip is not None:
        return chip.lock_key
    return f"gpu-{int(logic_id)}"


def parse_npu_smi_device_ids(output: str) -> list[int]:
    """Parse runtime logical NPU IDs from ``npu-smi info -m`` or ``npu-smi info -l``.

    Prefers ``Chip Logic ID`` from ``-m`` so multi-chip cards and container-remapped
    devices keep every distinct addressable chip without collapsing by ``NPU ID``.
    """
    chips = parse_npu_smi_mapping(output)
    if chips:
        return [chip.logic_id for chip in chips]
    ids: list[int] = []
    for line in output.splitlines():
        m = _NPU_LIST_ID_RE.match(line)
        if m:
            ids.append(int(m.group(1)))
    return list(dict.fromkeys(ids))


def query_npu_smi_device_ids(timeout: int = 60) -> list[int]:
    """Return all runtime logical NPU IDs reported by ``npu-smi`` (empty if unavailable)."""
    chips = query_npu_smi_mapping(timeout=timeout)
    if chips:
        return [chip.logic_id for chip in chips]
    try:
        done = subprocess.run(
            ["npu-smi", "info", "-l"],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_npu_smi_device_ids(done.stdout)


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
    npu_id: int | str,
    info_type: str,
    *,
    chip_id: int | None = None,
    timeout: int = 60,
) -> dict[str, str]:
    """Query ``npu-smi info -t <info_type>`` across single-chip and multi-chip Ascend models.

    When ``chip_id`` is omitted, resolves a runtime logic ID through
    ``npu-smi info -m`` so container-remapped devices query their true physical
    ``(npu_id, chip_id)``. Some Ascend generations reject ``-c 0`` (e.g. 950DT)
    while others require it (e.g. 910B/910C).
    """
    phys_npu = int(npu_id)
    phys_chip = chip_id
    if phys_chip is None:
        mapped = resolve_npu_chip(phys_npu, timeout=timeout)
        if mapped is not None:
            phys_npu = mapped.npu_id
            phys_chip = mapped.chip_id
        else:
            phys_chip = 0

    flag_attempts: tuple[tuple[str, ...], ...] = (
        (("-c", str(phys_chip)),)
        if phys_chip > 0
        else ((), ("-c", "0"))
    )
    for extra in flag_attempts:
        try:
            done = subprocess.run(
                ["npu-smi", "info", "-t", info_type, "-i", str(phys_npu), *extra],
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
    chip_id: int | None = None,
    proc_root: Path | None = Path("/proc"),
) -> list[int]:
    """Extract running compute PIDs on physical ``(npu_id, chip_id)`` from ``npu-smi info``.

    Supports 4-column tables (910B/910C ``NPU     Chip | Process id`` and legacy
    ``NPU ID | Process id``) and 5-column tables with a ``Process id in container``
    column (950 / containerized drivers). Raises :class:`ValueError` when no
    recognized process table appears so parse failures are never mistaken for an
    idle card.
    """
    target_npu = str(int(npu_id))
    target_chip = str(int(chip_id)) if chip_id is not None else None
    in_proc_section = False
    saw_proc_table = False
    pids: list[int] = []
    for line in output.splitlines():
        if not in_proc_section:
            if _NPU_PROC_HEADER_RE.search(line):
                in_proc_section = True
                saw_proc_table = True
            elif _NPU_NO_PROC_RE.search(line):
                saw_proc_table = True
            continue
        if _NPU_NO_PROC_RE.search(line):
            saw_proc_table = True
            continue
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        first_tokens = cells[0].split()
        if not first_tokens or first_tokens[0] != target_npu:
            continue
        if (
            target_chip is not None
            and len(first_tokens) >= 2
            and first_tokens[1].isdigit()
            and first_tokens[1] != target_chip
        ):
            continue
        host_tokens = cells[1].split()
        host_pid = (
            int(host_tokens[0]) if host_tokens and host_tokens[0].isdigit() else None
        )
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
    if not saw_proc_table:
        raise ValueError("unrecognized npu-smi info process table format")
    return pids


def query_npu_smi_processes(
    logic_or_npu_id: int | str,
    *,
    chip_id: int | None = None,
    mapping: list[NpuChipInfo] | None = None,
    timeout: int = 60,
) -> list[int] | None:
    """Return active compute PIDs on an NPU, or ``None`` if ``npu-smi`` failed/unparseable.

    Raises :class:`FileNotFoundError` when ``npu-smi`` is not installed on the host.
    Resolves runtime ``logic_id`` to physical ``(npu_id, chip_id)`` via
    ``npu-smi info -m`` when ``chip_id`` is omitted, failing closed (returning
    ``None``) if the mapping query fails or omits the requested logic ID.
    """
    phys_npu = int(logic_or_npu_id)
    phys_chip = chip_id
    if phys_chip is None:
        try:
            mapped = resolve_npu_chip(
                phys_npu, mapping=mapping, timeout=timeout, strict=True
            )
        except FileNotFoundError:
            raise
        except NpuMappingError:
            return None
        assert mapped is not None
        phys_npu = mapped.npu_id
        phys_chip = mapped.chip_id
    try:
        done = subprocess.run(
            ["npu-smi", "info"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        raise
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    try:
        return parse_npu_smi_processes(done.stdout, phys_npu, chip_id=phys_chip)
    except ValueError:
        return None


def _summary_from_board(board: Mapping[str, str]) -> tuple[str, str]:
    chip = board.get("Chip Name", "").strip()
    npu_name = board.get("NPU Name", "").strip()
    if chip and npu_name and npu_name not in chip:
        model = f"{chip}_{npu_name}"
    else:
        model = chip or npu_name or "unknown"
    driver = (
        board.get("Software Version") or board.get("Firmware Version") or "unknown"
    ).strip() or "unknown"
    return model, driver


def query_npu_smi_summary(
    npu_id: int | str, *, chip_id: int | None = None, timeout: int = 60
) -> tuple[str, str]:
    """Return ``(model, driver_version)`` for one NPU, or ``("unknown", "unknown")``."""
    board = query_npu_smi_kv(npu_id, "board", chip_id=chip_id, timeout=timeout)
    return _summary_from_board(board)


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


def npu_device_environment(
    torch_mod: Any, device: Any, *, props: Any = None
) -> dict[str, Any]:
    """Capture hardware-agnostic Ascend NPU device metadata for benchmark provenance."""
    index = getattr(device, "index", None)
    if index is None:
        index = current_device(torch_mod, device)
    visible = os.environ.get(ASCEND_VISIBLE_ENV, "").strip()
    logic_id = int(index)
    if visible:
        tokens = [tok.strip() for tok in visible.split(",") if tok.strip()]
        if 0 <= logic_id < len(tokens) and tokens[logic_id].isdecimal():
            logic_id = int(tokens[logic_id])

    mapped = resolve_npu_chip(logic_id)
    phys_npu = mapped.npu_id if mapped is not None else logic_id
    phys_chip = mapped.chip_id if mapped is not None else 0

    board = query_npu_smi_kv(phys_npu, "board", chip_id=phys_chip)
    common = query_npu_smi_kv(phys_npu, "common", chip_id=phys_chip)
    memory = query_npu_smi_kv(phys_npu, "memory", chip_id=phys_chip)
    model, driver = _summary_from_board(board)

    if props is None:
        props = backend_module(torch_mod, device).get_device_properties(device)
    uuid = str(getattr(props, "uuid", "") or board.get("Serial Number", "unknown"))

    return {
        "npu_logic_id": str(logic_id),
        "npu_physical_id": str(phys_npu),
        "npu_chip_id": str(phys_chip),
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
    "WARMUP_MIN_S",
    "AcceleratorKind",
    "NpuChipInfo",
    "NpuMappingError",
    "backend_module",
    "current_device",
    "detect_accelerator",
    "device_type_of",
    "ensure_torch_npu",
    "graph_api",
    "has_accelerator",
    "init_device",
    "keep_card_busy",
    "l2_cache_size_bytes",
    "npu_device_environment",
    "npu_physical_lock_key",
    "parse_npu_smi_device_ids",
    "parse_npu_smi_kv",
    "parse_npu_smi_mapping",
    "parse_npu_smi_processes",
    "query_cann_version",
    "query_npu_smi_device_ids",
    "query_npu_smi_kv",
    "query_npu_smi_mapping",
    "query_npu_smi_processes",
    "query_npu_smi_summary",
    "resolve_npu_chip",
    "set_device",
    "synchronize",
    "visible_devices_env_var",
]
