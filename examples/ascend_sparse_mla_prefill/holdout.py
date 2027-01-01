# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Judge-only secret-seeded holdout probes for ascend_sparse_mla_prefill."""

from __future__ import annotations

import hashlib
import hmac
import math
import random

import torch

from kda.harness import accelerator
from kda.harness import bench_common as common
from kda.harness.verify import normalize_verifier

H_Q = 64
D_QK = 512


def _secret_seed(label: str) -> int | None:
    secret = common._BENCH_INPUT_SECRET
    if not secret:
        return None
    digest = hmac.new(
        secret.encode(), f"ascend-sparse-mla-holdout\0{label}".encode(), hashlib.sha256
    ).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def verify_holdout(
    candidate_fn, reference_fn, verifier, input_names, device
) -> dict | None:
    layout_seed = _secret_seed("layout")
    if layout_seed is None:
        return None
    rng = random.Random(layout_seed)
    passed = True
    for idx in range(3):
        m = rng.randrange(48, 257)
        nkv = rng.randrange(300, 1500)
        topk = rng.choice([64, 128, 256, 384])
        gen = torch.Generator(device="cpu")
        gen.manual_seed(_secret_seed(f"values-{idx}"))
        q = (torch.randn((m, H_Q, D_QK), dtype=torch.float32, generator=gen) * 0.5).to(
            torch.bfloat16
        )
        kv = (torch.randn((nkv, 1, D_QK), dtype=torch.float32, generator=gen) * 0.5).to(
            torch.bfloat16
        )
        indices = torch.randint(-8, nkv + 8, (m, 1, topk), dtype=torch.int32, generator=gen)
        topk_length = torch.randint(0, topk + 1, (m,), dtype=torch.int32, generator=gen)
        attn_sink = torch.randn((H_Q,), dtype=torch.float32, generator=gen)
        if idx == 1:
            attn_sink[:8] = float("-inf")
            attn_sink[8:16] = float("+inf")
        args = (
            q.to(device).contiguous(),
            kv.to(device).contiguous(),
            indices.to(device).contiguous(),
            topk_length.to(device).contiguous(),
            attn_sink.to(device).contiguous(),
            1.0 / math.sqrt(D_QK),
        )
        with torch.no_grad():
            expected = reference_fn(*common.clone_args(args))
        accelerator.synchronize(torch, device)
        try:
            with torch.no_grad():
                actual = candidate_fn(*common.clone_args(args))
            accelerator.synchronize(torch, device)
        except Exception:  # noqa: BLE001
            passed = False
            break
        ok = normalize_verifier(verifier).check(
            actual, expected, inputs=args, input_names=input_names
        )[0]
        if not ok:
            passed = False
            break

    print(f"holdout correctness: {'PASS' if passed else 'FAIL numerical mismatch'}")
    return {
        "suite": "holdout",
        "id": "holdout",
        "axes": {"M": 512},
        "size_class": "large",
        "passed": passed,
        "status": "candidate_only" if passed else "incorrect",
        "note": "ok" if passed else "numerical mismatch",
        "baseline_ms": None,
        "kernel_ms": None,
        "speedup": None,
    }
