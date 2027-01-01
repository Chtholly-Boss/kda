# Optimize `ascend_sparse_mla_prefill` (Ascend 950 / Arch 3510)

## Objective

Implement DeepSeek V4.1 Sparse Multi-head Latent Attention (DSA) prefill forward
for Huawei Ascend 950 (`dav-3510`) and maximize throughput while passing every
accuracy, stress, and holdout check against the FP32 reference.

The timing baseline is DeepSeek's compiled `flash_mla.flash_mla_sparse_fwd`
(`baseline.py`), measured on the same NPU with MSPTI hardware kernel timing and
cold-L2 flushing (`aclrtDeviceL2CacheFlush`).

## The operator

Sparse Multi-head Latent Attention prefill with BF16 `Q` and a BF16 latent `KV`
workspace (`K` and `V` share the same 512-dim latent vector). Each query selects
up to `TopK` physical token indices from `KV`; visibility is fully determined by
`indices` and `topk_length` (no extra causal mask). Softmax includes all valid
selected slots plus a per-head zero-value sink logit `attn_sink`. Queries with
zero valid selected slots return zeros.

Inputs:

- `Q`: BF16, `[M, 64, 512]`
- `KV`: BF16, `[Nkv, 1, 512]`
- `indices`: int32, `[M, 1, TopK]` — physical indices into `KV`; `-1` or `>= Nkv` are ignored (`TopK % 64 == 0`).
- `topk_length`: int32, `[M]` — only slots `< topk_length[i]` are valid.
- `attn_sink`: FP32, `[64]` — per-head zero-value sink logit (`-inf` disables, `+inf` forces zero output).
- `sm_scale`: FP32 scalar (`1 / sqrt(512)`).

Outputs:

- `O`: BF16, `[M, 64, 512]`

## Interface

`solution/kernel.py` must expose:

```python
def run(Q, KV, indices, topk_length, attn_sink, sm_scale) -> torch.Tensor:
    ...
```

returning dense BF16 `O` of shape `[M, 64, 512]`.

## Multi-SKU Portability Requirement

Ascend 950 ships multiple SKUs with different core counts, L2 sizes, and HBM
capacities (28/32/36 AIC, 56/64/72 AIV; 96/112/128 MiB L2; 96 GiB vs 144 GiB
HBM). Query the active SKU's `cube_core_num` / `vector_core_num` dynamically
(e.g. `torch.npu.get_device_properties(dev).cube_core_num` or `GetCoreNumAic()`)
instead of hardcoding `32`.

## Rules (binding)

- Compute every output on every call; do not cache outputs across calls or
  special-case tensor contents.
- Do not call `flash_mla`, `baseline.py`, `torch_npu.npu_fusion_attention`,
  `torch_npu.npu_flash_attention`, or any other prebuilt sparse/flash attention
  library kernel.
- Tolerance: additive `atol=0.006, rtol=0.016` against the FP32 reference across
  all official, stress (partial `topk_length`, OOB indices, empty rows, `+inf`
  sink, unaligned `M`), and holdout workloads.

## Running the evaluator

```bash
PYTHONPATH=src:. python3 examples/ascend_sparse_mla_prefill/eval.py \
  --candidate path/to/solution/kernel.py [--fast]
```
