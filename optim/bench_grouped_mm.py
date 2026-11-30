"""Benchmark torch._grouped_mm for sparse 4-chip EP MoE decode on TPU v6e."""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F
import torch_tpu  # noqa: F401

device = torch.device("tpu")
torch.manual_seed(42)

E, I, H, K = 32, 1856, 2688, 6
x = torch.randn(1, H, dtype=torch.bfloat16, device=device)
up = (torch.randn(E, I, H, dtype=torch.bfloat16) * 0.02).to(device)
down = (torch.randn(E, H, I, dtype=torch.bfloat16) * 0.02).to(device)
up_t = up.transpose(1, 2).contiguous()       # [32, H, I]
down_t = down.transpose(1, 2).contiguous()   # [32, I, H]


def ref_moe(x, top_k_index, top_k_weights, local_start=0, local_end=32):
    in_local = (top_k_index >= local_start) & (top_k_index < local_end)
    local_idx = (top_k_index - local_start).clamp(0, E - 1)
    masked_w = torch.where(in_local, top_k_weights, torch.zeros_like(top_k_weights))
    wu = torch.index_select(up, 0, local_idx.reshape(-1))
    h = F.relu(torch.einsum("h,kih->ki", x[0], wu)).pow(2)
    wd = torch.index_select(down, 0, local_idx.reshape(-1))
    o = torch.einsum("ki,khi->kh", h, wd)
    return (o.float() * masked_w[0].unsqueeze(-1)).sum(0, keepdim=True)


def gmm_moe(x, top_k_index, top_k_weights, local_start=0, local_end=32):
    # top_k_index: [1, 6], top_k_weights: [1, 6]
    idx = top_k_index[0]
    w = top_k_weights[0]
    in_local = (idx >= local_start) & (idx < local_end)
    # Put local experts first in ascending local_idx order, non-local at key=E
    sort_key = torch.where(in_local, idx - local_start, torch.full_like(idx, E))
    order = torch.argsort(sort_key)
    sorted_keys = sort_key[order]
    sorted_w = torch.where(sorted_keys < E, w[order], torch.zeros_like(w))

    # Count tokens per local expert e in 0..E-1 (one-hot sum -> static, no scatter issues)
    is_valid = sorted_keys < E
    clamped = sorted_keys.clamp(0, E - 1)
    oh = F.one_hot(clamped, num_classes=E).to(torch.int32) * is_valid.to(torch.int32).unsqueeze(-1)
    counts = oh.sum(dim=0)  # [E]
    offs = torch.cumsum(counts, dim=0).to(torch.int32)  # [E]

    x_rep = x.expand(K, H).contiguous()  # [6, H]
    h = torch._grouped_mm(x_rep, up_t, offs=offs)  # [6, I]
    h = F.relu(h).pow(2)
    o = torch._grouped_mm(h, down_t, offs=offs)  # [6, H]
    # Zero out non-local slots (where sorted_w == 0) and sum
    out = (o.float() * sorted_w.unsqueeze(-1)).sum(dim=0, keepdim=True)
    return out


cfn = torch.compile(gmm_moe, backend="tpu", dynamic=False, fullgraph=True)

cases = [
    ("m=0_local", torch.tensor([[40, 55, 72, 91, 100, 120]], dtype=torch.long, device=device)),
    ("m=2_local", torch.tensor([[3, 17, 40, 72, 91, 120]], dtype=torch.long, device=device)),
    ("m=6_local", torch.tensor([[1, 5, 11, 17, 23, 31]], dtype=torch.long, device=device)),
]
weights = torch.tensor([[0.62, 0.48, 0.35, 0.25, 0.18, 0.12]], dtype=torch.float32, device=device)

with torch.inference_mode(), torch.tpu.precision(torch.tpu.Precision.HIGHEST):
    for name, tidx in cases:
        ref = ref_moe(x, tidx, weights)
        for _ in range(5):
            out = cfn(x, tidx, weights)
        torch.accelerator.synchronize()
        max_err = (out - ref).abs().max().item()
        t0 = time.perf_counter()
        for _ in range(50):
            out = cfn(x, tidx, weights)
        torch.accelerator.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / 50
        print(f"gmm {name:12s}: {us:8.1f} us/layer  ({us*23/1000:6.2f} ms/tok x23)  max_err={max_err:.6f}", flush=True)
