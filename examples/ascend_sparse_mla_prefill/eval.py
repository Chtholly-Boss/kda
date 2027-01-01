# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Self-contained Ascend 950 KDA evaluator for DeepSeek V4.1 Sparse MLA Prefill.

Evaluates candidates against the exact FP32 reference and times against DeepSeek's
compiled ``flash_mla.flash_mla_sparse_fwd`` using KDA's hardware-agnostic Ascend
measurement pipeline (MSPTI kernel timing + hardware ``aclrtDeviceL2CacheFlush``).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from kda.harness.bench_common import load_kernel, seed_for_entry
from kda.harness.pipeline import load_holdout_fn, run_task
from kda.harness.verify import allclose, per_output

TASK_DIR = Path(__file__).resolve().parent
BASELINE_PATH = TASK_DIR / "baseline.py"
BENCHMARK_NAME = "ascend_sparse_mla_prefill_h64_d512"
INPUT_NAMES = ("Q", "KV", "indices", "topk_length", "attn_sink", "sm_scale")

H_Q = 64
D_QK = 512

# Timed official workloads: smoke + representative DeepSeek V4.1 prefill shapes.
# Kept compact enough that cold-L2 MSPTI timing + FP32 reference finishes swiftly
# while exercising both TopK=128/640 and long TopK=2048 regimes.
OFFICIAL_CASES = [
    ("m64-k128", 64, 512, 128),
    ("m512-k640", 512, 4096, 640),
    ("m1024-k640", 1024, 8192, 640),
    ("m2048-k640", 2048, 8192, 640),
    ("m1024-k2048", 1024, 8192, 2048),
]

# Untimed numerical/edge-case stress probes (Stage 2 correctness only).
STRESS_CASES = [
    ("stress-partial-topk", 128, 1024, 256, "partial_topk"),
    ("stress-oob-indices", 96, 512, 256, "oob_indices"),
    ("stress-empty-rows", 64, 256, 128, "empty_rows"),
    ("stress-sink-extremes", 64, 512, 128, "sink_extremes"),
    ("stress-unaligned-m", 73, 523, 192, "partial_topk"),
]

# Matches upstream KDA sparse_mla_prefill_h64_d512_k640 tolerance.
VERIFIER = per_output(
    allclose(
        atol=0.006,
        rtol=0.016,
        scale_atol_by_rms=False,
        comparison="additive",
    )
)


def make_workloads(*, fast: bool = False) -> list[dict]:
    cases = OFFICIAL_CASES[:3] if fast else OFFICIAL_CASES
    official = [
        {
            "suite": "official",
            "id": wid,
            "axes": {"M": m, "Nkv": nkv, "H": H_Q, "D": D_QK, "TopK": topk},
            "regime": "normal",
            "raw": None,
        }
        for wid, m, nkv, topk in cases
    ]
    stress = [
        {
            "suite": "stress",
            "id": wid,
            "axes": {"M": m, "Nkv": nkv, "H": H_Q, "D": D_QK, "TopK": topk},
            "regime": regime,
            "timed": False,
            "raw": None,
        }
        for wid, m, nkv, topk, regime in STRESS_CASES
    ]
    return official + stress


def make_inputs(entry: dict, device: torch.device) -> list:
    axes = entry["axes"]
    m, nkv, topk = axes["M"], axes["Nkv"], axes["TopK"]
    regime = entry.get("regime", "normal")

    # Generate deterministically on CPU and copy to device so inputs are bitwise
    # identical across CUDA / Ascend / CPU generators.
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed_for_entry("ascend-sparse-mla", entry))

    q = (torch.randn((m, H_Q, D_QK), dtype=torch.float32, generator=gen) * 0.5).to(
        torch.bfloat16
    )
    kv = (torch.randn((nkv, 1, D_QK), dtype=torch.float32, generator=gen) * 0.5).to(
        torch.bfloat16
    )
    # Realistic semi-localized sparse top-k indices (sorted ascending per row, as produced by DSA top-k indexer).
    raw_idx = torch.randint(0, nkv, (m, 1, topk), dtype=torch.int32, generator=gen)
    indices, _ = torch.sort(raw_idx, dim=-1)
    topk_length = torch.full((m,), topk, dtype=torch.int32)
    attn_sink = torch.randn((H_Q,), dtype=torch.float32, generator=gen) * 0.5

    if regime == "partial_topk":
        topk_length = torch.randint(1, topk + 1, (m,), dtype=torch.int32, generator=gen)
    elif regime == "oob_indices":
        oob_mask = torch.rand((m, 1, topk), generator=gen) < 0.25
        indices = torch.where(oob_mask, torch.full_like(indices, -1), indices)
        hi_mask = torch.rand((m, 1, topk), generator=gen) < 0.10
        indices = torch.where(hi_mask, torch.full_like(indices, nkv + 7), indices)
    elif regime == "empty_rows":
        # Half the rows have zero valid keys (both via topk_length=0 and via all -1 indices).
        topk_length[: m // 4] = 0
        indices[m // 4 : m // 2] = -1
        attn_sink[: H_Q // 2] = float("-inf")
    elif regime == "sink_extremes":
        attn_sink[:16] = float("-inf")
        attn_sink[16:32] = float("+inf")
        attn_sink[32:] = torch.linspace(-2.0, 2.0, H_Q - 32, dtype=torch.float32)

    sm_scale = 1.0 / math.sqrt(D_QK)
    return [
        q.to(device).contiguous(),
        kv.to(device).contiguous(),
        indices.to(device).contiguous(),
        topk_length.to(device).contiguous(),
        attn_sink.to(device).contiguous(),
        sm_scale,
    ]


@torch.no_grad()
def reference_fn(
    Q: torch.Tensor,
    KV: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """Exact FP32 per-query sparse BF16 latent attention with zero-value sink."""
    result = torch.empty_like(Q)
    slots = torch.arange(indices.shape[-1], device=Q.device)
    sink = attn_sink.float()[None, :, None]
    nkv = KV.shape[0]
    scale = float(sm_scale)
    for start in range(0, Q.shape[0], 16):
        end = min(start + 16, Q.shape[0])
        ids = indices[start:end, 0].long()
        valid = (
            (ids >= 0)
            & (ids < nkv)
            & (slots[None] < topk_length[start:end, None])
        )
        values = KV[ids.clamp(0, nkv - 1), 0].float()
        values = values.masked_fill(~valid[..., None], 0.0)
        logits = torch.bmm(Q[start:end].float(), values.transpose(1, 2)) * scale
        logits.masked_fill_(~valid[:, None], -torch.inf)
        empty = ~valid.any(-1)
        row_sink = sink.expand(end - start, -1, -1)
        row_sink = torch.where(empty[:, None, None], 0.0, row_sink)
        probabilities = torch.softmax(torch.cat((logits, row_sink), -1), -1)[..., :-1]
        probabilities = torch.where(torch.isposinf(sink), 0.0, probabilities)
        result[start:end] = torch.bmm(probabilities, values).to(Q.dtype)
    return result


_BASELINE_RUN = None


def baseline_fn(Q, KV, indices, topk_length, attn_sink, sm_scale):
    global _BASELINE_RUN
    if _BASELINE_RUN is None:
        _BASELINE_RUN = load_kernel(BASELINE_PATH, "ascend_sparse_mla_prefill_baseline")
    return _BASELINE_RUN(Q, KV, indices, topk_length, attn_sink, sm_scale)


def main(argv: list[str] | None = None) -> None:
    run_task(
        name=BENCHMARK_NAME,
        task_dir=TASK_DIR,
        workloads=make_workloads,
        make_inputs=make_inputs,
        reference_fn=reference_fn,
        timing_baseline_fn=baseline_fn,
        verifier=VERIFIER,
        input_names=INPUT_NAMES,
        timing_mode="eager",
        warmup=3,
        iters=10,
        trials=3,
        group_axis="M",
        holdout_fn=load_holdout_fn(TASK_DIR, reference_fn, VERIFIER, INPUT_NAMES),
        smoke_ids=("m64-k128",),
        argv=argv,
        description=__doc__,
    )


if __name__ == "__main__":
    main()
