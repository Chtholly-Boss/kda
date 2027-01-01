#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Query exact Ascend 950 SKU properties, CANN/MSPTI availability, and cold-L2 flush mode.

Run this before writing or sizing any kernel on an Ascend host so grid dimensions,
core counts (28/32/36 AIC; 56/64/72 AIV), L2 size (96/112/128 MiB), and memory capacity
(96 GiB vs 144 GiB) match the actual silicon rather than hardcoded assumptions.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

# Ensure CANN's mspti site-packages and staged KDA dataset/src are importable
# even when invoked standalone from a workspace root.
for _cand in (
    os.environ.get("ASCEND_HOME_PATH", ""),
    os.environ.get("ASCEND_TOOLKIT_HOME", ""),
    "/usr/local/Ascend/cann",
    "/usr/local/Ascend/ascend-toolkit/latest",
):
    if _cand:
        _sp = pathlib.Path(_cand) / "python" / "site-packages"
        if _sp.is_dir() and str(_sp) not in sys.path:
            sys.path.append(str(_sp))
for _extra in (pathlib.Path.cwd() / "dataset", pathlib.Path.cwd() / "src"):
    if (_extra / "kda").is_dir() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import torch
import torch_npu  # noqa: F401

from kda.harness import accelerator, npu_timer


def main() -> int:
    count = torch.npu.device_count()
    if count <= 0:
        print("No Ascend NPU detected.", file=sys.stderr)
        return 1
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    props = torch.npu.get_device_properties(dev)
    env = accelerator.npu_device_environment(torch, dev)
    flusher = npu_timer.make_l2_flusher(torch, dev)

    cube = getattr(props, "cube_core_num", None)
    vec = getattr(props, "vector_core_num", None)
    freq_mhz = env.get("aicore_freq_mhz", "unknown")
    peak_bf16_tf = None
    if isinstance(cube, int) and str(freq_mhz).isdigit():
        # Arch 3510 Cube: 4096 FMA/cycle/AIC = 8192 BF16/FP16 FLOPs/cycle/AIC
        peak_bf16_tf = round(cube * 8192 * (int(freq_mhz) * 1e6) / 1e12, 2)

    report = {
        "device_count": count,
        "soc_name": getattr(props, "name", "unknown"),
        "cube_core_num": cube,
        "vector_core_num": vec,
        "total_memory_gib": round(getattr(props, "total_memory", 0) / (1 << 30), 2),
        "l2_cache_mib": round(getattr(props, "L2_cache_size", 0) / (1 << 20), 2),
        "aicore_freq_mhz": freq_mhz,
        "hbm_capacity_mb": env.get("hbm_capacity_mb", "unknown"),
        "hbm_clock_mhz": env.get("hbm_clock_mhz", "unknown"),
        "theoretical_bf16_tflops": peak_bf16_tf,
        "theoretical_fp8_tflops": round(peak_bf16_tf * 2, 2) if peak_bf16_tf else None,
        "theoretical_mxfp4_tflops": round(peak_bf16_tf * 4, 2) if peak_bf16_tf else None,
        "cann_version": accelerator.query_cann_version(),
        "driver_version": env.get("driver_version", "unknown"),
        "mspti_version": npu_timer.mspti_version(),
        "l2_flusher": type(flusher).__name__,
        "npu_graph_supported": hasattr(torch.npu, "NPUGraph"),
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "<unset>"),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
