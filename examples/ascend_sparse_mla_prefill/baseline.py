# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek FlashMLA Ascend 950 baseline for sparse_mla_prefill_h64_d512."""

from flash_mla import flash_mla_sparse_fwd


def run(Q, KV, indices, topk_length, attn_sink, sm_scale):
    return flash_mla_sparse_fwd(
        q=Q,
        kv=KV,
        indices=indices,
        sm_scale=float(sm_scale),
        d_v=Q.shape[-1],
        attn_sink=attn_sink,
        topk_length=topk_length,
    )[0]
