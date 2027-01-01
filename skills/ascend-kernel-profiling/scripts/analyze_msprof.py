#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only analyzer for Ascend msprof / torch_npu.profiler kernel_details.csv & op_summary.csv.

Aggregates per-kernel duration and AIC/AIV pipe utilizations, classifies the
dominant bottleneck using Ascend 950's unified bound priority (strictly skipping
branches whose CSV columns are absent, sub-classifying SCALAR vs SCALARLDST,
and flagging GM round-trips / BIU read-port contention), and optionally computes
TFLOPS / % of SKU peak.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import statistics
import sys


def _opt_f(row: dict[str, str], *keys: str) -> float | None:
    for k in keys:
        if k not in row:
            continue
        raw = (row.get(k) or "").strip()
        if raw and raw.upper() != "N/A":
            try:
                return float(raw)
            except ValueError:
                pass
    return None


def _mean_present(rows: list[dict[str, str]], *keys: str) -> float | None:
    vals = [v for r in rows if (v := _opt_f(r, *keys)) is not None]
    return statistics.fmean(vals) if vals else None


def _max_present(*vals: float | None) -> float | None:
    present = [v for v in vals if v is not None]
    return max(present) if present else None


def classify_bound(pipes: dict[str, float | None]) -> tuple[str, list[str]]:
    notes: list[str] = []
    mte2 = _max_present(pipes.get("aic_mte2"), pipes.get("aiv_mte2"))
    cube = pipes.get("aic_mac")
    vec = pipes.get("aiv_vec")
    fixp = pipes.get("aic_fixpipe")
    mte3 = _max_present(pipes.get("aic_mte3"), pipes.get("aiv_mte3"))
    scalar = _max_present(pipes.get("aic_scalar"), pipes.get("aiv_scalar"))
    scalar_ldst = _max_present(pipes.get("aic_scalar_ldst"), pipes.get("aiv_scalar_ldst"))

    candidates = [
        (name, val)
        for name, val in (
            ("MTE2_BOUND", mte2),
            ("CUBE_BOUND", cube),
            ("VEC_BOUND", vec),
            ("FIXPIPE_BOUND", fixp),
            ("MTE3_BOUND", mte3),
            ("SCALAR_BOUND", scalar),
        )
        if val is not None
    ]
    if not candidates and scalar_ldst is None:
        return "NO_PIPE_METRICS", [
            "No AIC/AIV PipeUtilization columns present in CSV (collect with aic_metrics=PipeUtilization)"
        ]

    top_name, top_val = max(candidates, key=lambda kv: kv[1]) if candidates else ("", 0.0)

    bound = "BALANCED_OR_LATENCY_BOUND"
    if cube is not None and cube >= 0.85 and (mte2 is None or cube >= mte2):
        bound = "CUBE_BOUND"
    elif mte2 is not None and (mte2 > 0.80 or (top_name == "MTE2_BOUND" and mte2 > 0.70)):
        bound = "MTE2_BOUND"
    elif cube is not None and (cube > 0.80 or (top_name == "CUBE_BOUND" and cube > 0.70)):
        bound = "CUBE_BOUND"
    elif vec is not None and vec > 0.80:
        bound = "VEC_BOUND"
    elif fixp is not None and fixp > 0.80:
        bound = "FIXPIPE_BOUND"
    elif mte3 is not None and mte3 > 0.80:
        bound = "MTE3_BOUND"
    elif (scalar is not None and scalar > 0.80) or (scalar_ldst is not None and scalar_ldst > 0.80):
        if scalar_ldst is None:
            bound = "SCALAR_BOUND"
            notes.append(
                "SCALARLDST column absent: collect aic/aiv_scalar_ldst_ratio before hoisting precomputed member fields"
            )
        elif scalar_ldst >= 0.95 or (scalar is None or scalar_ldst > scalar):
            bound = "SCALARLDST_BOUND"
            notes.append(
                "Scalar load/store saturated: remove lazy-init guards, capture this->member into local consts, enable asc_set_ctrl(1ull<<49), and do NOT hoist precomputed structs"
            )
        else:
            bound = "SCALAR_ALU_BOUND"
            notes.append("Scalar ALU saturated: hoist loop invariants (FastDivMod / pow2 ops) or push into SIMD VF")

    aic_mte2 = pipes.get("aic_mte2")
    aiv_mte2 = pipes.get("aiv_mte2")
    if aic_mte2 is not None and aiv_mte2 is not None and aic_mte2 > 0.25 and aiv_mte2 > 0.25:
        notes.append(
            "Both AIC and AIV MTE2 active: verify BIU read-port staggering (shared 165 GB/s port -> up to 2.99x AIC stall)"
        )
    if (
        fixp is not None
        and aiv_mte2 is not None
        and vec is not None
        and fixp > 0.20
        and aiv_mte2 > 0.20
        and vec > 0.10
        and (cube is None or cube < 0.80)
    ):
        notes.append(
            "Check for L0C->GM->UB round-trip: if AIV reads AIC output back from GM, switch to direct Fixpipe L0C->UB (DUAL_DST 406 GB/s)"
        )
    if candidates and top_val < 0.35 and (scalar_ldst is None or scalar_ldst < 0.35):
        notes.append(
            "All pipes <35%: likely launch-header/sync/wave-tail/I-Cache bound (check 3 KiB __ssbuf__ CVSharedParams forwarding, 16 KiB AIV / 8 KiB VF I$, and core skew)"
        )
    return bound, notes


def find_csv(target: pathlib.Path) -> pathlib.Path:
    if target.is_file():
        return target
    for name in ("kernel_details.csv", "op_summary.csv"):
        found = sorted(target.rglob(name))
        if found:
            return found[0]
    raise FileNotFoundError(f"no kernel_details.csv or op_summary.csv found under {target}")


def analyze_csv(path: pathlib.Path, *, filter_substr: str = "", flops: float = 0.0, peak_tflops: float = 0.0) -> list[dict]:
    groups: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("Name") or row.get("Op Name") or "").strip()
            if not name:
                continue
            if filter_substr and filter_substr.lower() not in name.lower():
                continue
            groups[name].append(row)

    summary: list[dict] = []
    for name, rows in groups.items():
        durs = [d for r in rows if (d := _opt_f(r, "Duration(us)", "Task Duration(us)")) is not None and d > 0]
        if not durs:
            continue
        med_us = statistics.median(durs)
        spread = (max(durs) - min(durs)) / med_us if len(durs) > 1 and med_us > 0 else 0.0
        pipes: dict[str, float | None] = {
            "aic_mac": _mean_present(rows, "aic_mac_ratio", "aic_cube_ratio"),
            "aic_scalar": _mean_present(rows, "aic_scalar_ratio"),
            "aic_scalar_ldst": _mean_present(rows, "aic_scalar_ldst_ratio"),
            "aic_mte1": _mean_present(rows, "aic_mte1_ratio"),
            "aic_mte2": _mean_present(rows, "aic_mte2_ratio"),
            "aic_mte3": _mean_present(rows, "aic_mte3_ratio"),
            "aic_fixpipe": _mean_present(rows, "aic_fixpipe_ratio"),
            "aiv_vec": _mean_present(rows, "aiv_vec_ratio", "aiv_vec_pushq_ratio"),
            "aiv_scalar": _mean_present(rows, "aiv_scalar_ratio"),
            "aiv_scalar_ldst": _mean_present(rows, "aiv_scalar_ldst_ratio"),
            "aiv_mte2": _mean_present(rows, "aiv_mte2_ratio"),
            "aiv_mte3": _mean_present(rows, "aiv_mte3_ratio"),
        }
        bound, notes = classify_bound(pipes)
        if spread > 0.10:
            notes.append(f"High timing spread ({spread*100:.1f}% > 10%): check L2 warm/cold state or co-tenancy")
        rec = {
            "name": name,
            "count": len(durs),
            "median_us": round(med_us, 3),
            "total_us": round(sum(durs), 2),
            "spread_pct": round(spread * 100, 1),
            "bound": bound,
            "pipes": {k: round(v, 4) for k, v in pipes.items() if v is not None and v > 0},
            "notes": notes,
        }
        if flops > 0 and med_us > 0:
            tf = flops / (med_us * 1e-6) / 1e12
            rec["tflops"] = round(tf, 2)
            if peak_tflops > 0:
                rec["pct_peak"] = round(100.0 * tf / peak_tflops, 1)
        summary.append(rec)
    summary.sort(key=lambda r: r["total_us"], reverse=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze Ascend msprof kernel_details.csv / op_summary.csv offline")
    ap.add_argument("path", type=pathlib.Path, help="CSV file or profiler output directory")
    ap.add_argument("--filter", default="", help="Only include kernels matching substring")
    ap.add_argument("--flops", type=float, default=0.0, help="Compulsory FLOPs per kernel call (optional)")
    ap.add_argument("--aic-cores", type=int, default=0, help="SKU Cube core count (e.g. 28, 32, 36)")
    ap.add_argument("--freq-mhz", type=float, default=1650.0, help="SKU AICore frequency in MHz")
    ap.add_argument("--json", action="store_true", help="Emit JSON")
    args = ap.parse_args(argv)

    csv_path = find_csv(args.path)
    peak_tf = args.aic_cores * 8192 * (args.freq_mhz * 1e6) / 1e12 if args.aic_cores > 0 else 0.0
    rows = analyze_csv(csv_path, filter_substr=args.filter, flops=args.flops, peak_tflops=peak_tf)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    for r in rows[:20]:
        tf_str = f" | {r['tflops']} TF ({r.get('pct_peak', '?')}% peak)" if "tflops" in r else ""
        print(
            f"{r['name']}: n={r['count']} median={r['median_us']} us (spread {r['spread_pct']}%) "
            f"[{r['bound']}]{tf_str}"
        )
        if r["pipes"]:
            pstr = ", ".join(f"{k}={v*100:.1f}%" for k, v in r["pipes"].items())
            print(f"    pipes: {pstr}")
        for n in r["notes"]:
            print(f"    note: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
