#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only local CANN C-API header query tool for Ascend 950 (dav-3510).

Queries the machine's installed `$ASCEND_HOME_PATH/aarch64-linux/asc/include/c_api`
(or `--inc-dir`) for exact verbatim declarations of Ascend C / RegBase C-API
intrinsics, collapsing multi-line prototypes and filtering out `ASC_DEPRECATED`
overloads by default so agents never guess signatures across CANN versions.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys

DECL_RE = re.compile(
    r"(?:ASC_DEPRECATED\s*\([^)]*\)\s*)?"
    r"(?:(?:__aicore__|__simd_callee__|__simt_callee__|__global__)\s+)+"
    r"(?:inline\s+)?[^;{}]*?\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\([^;{}]*\)\s*;",
    re.DOTALL,
)


def default_inc_dir() -> pathlib.Path:
    for env in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = os.environ.get(env, "").strip()
        if val:
            cand = pathlib.Path(val) / "aarch64-linux" / "asc" / "include" / "c_api"
            if cand.is_dir():
                return cand
    for fallback in (
        pathlib.Path("/usr/local/Ascend/cann/aarch64-linux/asc/include/c_api"),
        pathlib.Path("/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/asc/include/c_api"),
    ):
        if fallback.is_dir():
            return fallback
    raise FileNotFoundError(
        "CANN c_api include dir not found; source set_env.sh or pass --inc-dir"
    )


def query_headers(
    inc_dir: pathlib.Path,
    queries: list[str],
    *,
    type_filter: str = "",
    exact: bool = False,
    include_deprecated: bool = False,
    limit: int = 40,
) -> list[dict[str, str | int | bool]]:
    hits: list[dict[str, str | int | bool]] = []
    q_low = [q.lower() for q in queries]
    tf_low = type_filter.lower()

    for hdr in sorted(inc_dir.rglob("*.h")):
        try:
            text = hdr.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        # Fast substring pre-filter per file
        low_text = text.lower()
        if not any(q in low_text for q in q_low):
            continue
        rel = hdr.relative_to(inc_dir).as_posix()
        for m in DECL_RE.finditer(text):
            sym = m.group(1)
            sym_low = sym.lower()
            matched = (
                any(sym_low == q for q in q_low)
                if exact
                else any(q in sym_low for q in q_low)
            )
            if not matched:
                continue
            raw = m.group(0)
            deprecated = "ASC_DEPRECATED" in raw
            if deprecated and not include_deprecated:
                continue
            decl = " ".join(raw.split())
            if tf_low and tf_low not in decl.lower():
                continue
            line_no = text.count("\n", 0, m.start()) + 1
            hits.append(
                {
                    "symbol": sym,
                    "header": rel,
                    "line": line_no,
                    "deprecated": deprecated,
                    "declaration": decl,
                }
            )
            if len(hits) >= limit:
                return hits
    return hits


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Query verbatim CANN C-API declarations from local headers (CPU-only)."
    )
    ap.add_argument("symbols", nargs="+", help="Symbol names or substrings (e.g. asc_copy_l0c2ub asc_reduce_max)")
    ap.add_argument("--inc-dir", type=pathlib.Path, default=None, help="Override c_api include directory")
    ap.add_argument("--type", dest="type_filter", default="", help="Only show overloads containing type substring (e.g. bfloat16_t, float)")
    ap.add_argument("--exact", action="store_true", help="Require exact symbol name match")
    ap.add_argument("--include-deprecated", action="store_true", help="Include ASC_DEPRECATED overloads")
    ap.add_argument("--limit", type=int, default=40, help="Maximum declarations to display")
    args = ap.parse_args(argv)

    inc_dir = args.inc_dir if args.inc_dir is not None else default_inc_dir()
    hits = query_headers(
        inc_dir,
        args.symbols,
        type_filter=args.type_filter,
        exact=args.exact,
        include_deprecated=args.include_deprecated,
        limit=args.limit,
    )
    if not hits:
        print(f"No matching declarations under {inc_dir}", file=sys.stderr)
        return 1
    for h in hits:
        dep = " [DEPRECATED]" if h["deprecated"] else ""
        print(f"{h['header']}:{h['line']}{dep}\n  {h['declaration']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
