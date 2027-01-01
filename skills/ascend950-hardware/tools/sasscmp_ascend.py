#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only Ascend 950 (elf64-hiipu) SASS diff and change classifier.

Mirrors KDA's sm90-hardware/tools/sasscmp.py + opseq.py for Ascend `msobjdump --sass`
disassembly outputs. Compares functions by name, ignores PCs and raw hex encodings,
and classifies each changed kernel as:
  - IDENTICAL : exact instruction stream match
  - RENAME    : identical opcode sequence; only register/predicate/label numbers changed
  - OPSEQ     : identical opcode sequence; immediates or operands changed
  - OPMULTI   : identical opcode multiset; instruction scheduling moved
  - OPS       : opcode multiset changed (prints added/removed opcodes & code-size delta)

Exit code: 0 if all matched functions are IDENTICAL, 1 if any changed/missing/new.
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import re
import sys

FUNC_HDR_RE = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$", re.MULTILINE)
ASM_LINE_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{8,32})\s+([A-Z0-9_.]+)(.*)$"
)
REG_TOKEN_RE = re.compile(r"\b([RXPVS]\d+|P\d+|B\d+|0x[0-9a-fA-F]+)\b")


def parse_functions(text: str) -> dict[str, tuple[list[tuple[str, str]], int]]:
    """Return ``{func_name: ([(opcode, operands), ...], code_bytes)}``."""
    matches = list(FUNC_HDR_RE.finditer(text))
    funcs: dict[str, tuple[list[tuple[str, str]], int]] = {}
    for i, m in enumerate(matches):
        name = m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        insts: list[tuple[str, str]] = []
        min_pc, max_pc, last_len = None, None, 4
        for line in text[start:end].splitlines():
            am = ASM_LINE_RE.match(line)
            if not am:
                continue
            pc = int(am.group(1), 16)
            if min_pc is None:
                min_pc = pc
            max_pc = pc
            last_len = len(am.group(2)) // 2
            op = am.group(3).strip()
            operands = " ".join(am.group(4).split())
            insts.append((op, operands))
        if insts and min_pc is not None and max_pc is not None:
            funcs[name] = (insts, (max_pc - min_pc) + last_len)
    return funcs


def _erase_regs(operands: str) -> str:
    return REG_TOKEN_RE.sub(
        lambda m: "<HEX>" if m.group(1).startswith("0x") else "<REG>", operands
    )


def classify_change(
    base_insts: list[tuple[str, str]], new_insts: list[tuple[str, str]]
) -> tuple[str, str]:
    if base_insts == new_insts:
        return "IDENTICAL", ""
    base_ops = [op for op, _ in base_insts]
    new_ops = [op for op, _ in new_insts]
    if base_ops == new_ops:
        base_norm = [(op, _erase_regs(arg)) for op, arg in base_insts]
        new_norm = [(op, _erase_regs(arg)) for op, arg in new_insts]
        if base_norm == new_norm:
            return "RENAME", "register/address renaming only"
        return "OPSEQ", "same opcode order, operands/immediates changed"
    base_cnt = collections.Counter(base_ops)
    new_cnt = collections.Counter(new_ops)
    if base_cnt == new_cnt:
        return "OPMULTI", "same opcode multiset, schedule moved (re-time on NPU)"
    added = new_cnt - base_cnt
    removed = base_cnt - new_cnt
    parts = [f"+{k}:{v}" for k, v in added.most_common(6)] + [
        f"-{k}:{v}" for k, v in removed.most_common(6)
    ]
    return "OPS", " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Compare two Ascend 950 (elf64-hiipu) msobjdump --sass files"
    )
    ap.add_argument("base", type=pathlib.Path)
    ap.add_argument("new", type=pathlib.Path)
    args = ap.parse_args(argv)

    base_funcs = parse_functions(args.base.read_text(encoding="utf-8", errors="replace"))
    new_funcs = parse_functions(args.new.read_text(encoding="utf-8", errors="replace"))

    identical = changed = missing = added = 0
    for name in sorted(base_funcs.keys() | new_funcs.keys()):
        if name not in new_funcs:
            missing += 1
            print(f"MISSING  {name}")
            continue
        if name not in base_funcs:
            added += 1
            _, nbytes = new_funcs[name]
            print(f"NEW      {name} ({nbytes} B)")
            continue
        b_insts, b_bytes = base_funcs[name]
        n_insts, n_bytes = new_funcs[name]
        kind, detail = classify_change(b_insts, n_insts)
        if kind == "IDENTICAL":
            identical += 1
        else:
            changed += 1
            delta = n_bytes - b_bytes
            sign = "+" if delta >= 0 else ""
            print(
                f"{kind:8s} {name}: {b_bytes} -> {n_bytes} B ({sign}{delta} B) | {detail}"
            )

    print(
        f"SASSCMP_ASCEND identical={identical} changed={changed} missing={missing} new={added}"
    )
    return 0 if (changed == 0 and missing == 0 and added == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
