"""Standalone PyTorch reference for Nemotron-3.5-Lightning 4-chip TP-in-experts MoE decode block.

In TP-in-experts mode, each of the 4 TPU v6e ranks holds all 128 experts with the intermediate
dimension sharded 4-way (480 per rank from 1920, zero-padded to 512 per rank for 128-lane and
256-MXU alignment). up_proj is column-parallel along I, down_proj is row-parallel along I, and
each rank outputs a partial sum f32[1, 2688] over the 6 active routed experts (all 6 top-k slots
are unconditionally active on every rank, eliminating EP routing load-imbalance at all_reduce).

Exact production shapes on TPU v6e-4 (per rank, all 128 experts with sharded I=512):
- hidden_states:  bf16[1, 2688]
- up_proj:        bf16[128, 512, 2688]
- down_proj:      bf16[128, 2688, 512]
- top_k_idx:      int32[6]   (6 distinct routed expert indices in [0, 128), unsorted by id)
- top_k_weights:  f32[6]     (6 positive routing weights, all 6 slots always active)
Output:
- local_out:      f32[1, 2688] (weighted partial sum over the 6 active experts, ready for all_reduce)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def get_inputs():
    torch.manual_seed(42)
    hidden_states = torch.randn(1, 2688, dtype=torch.bfloat16)
    up_proj = torch.randn(128, 512, 2688, dtype=torch.bfloat16) * 0.02
    down_proj = torch.randn(128, 2688, 512, dtype=torch.bfloat16) * 0.02
    # All 6 routed top-k experts are always active on every rank in TP-in-experts mode
    top_k_idx = torch.tensor([99, 12, 124, 3, 67, 45], dtype=torch.int32)
    top_k_weights = torch.tensor([0.28, 0.22, 0.17, 0.14, 0.11, 0.08], dtype=torch.float32)
    return [hidden_states, up_proj, down_proj, top_k_idx, top_k_weights]


def computation(
    hidden_states: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k_idx: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    # Compiled non-Pallas fallback: zero-gather Dense-128 einsum (~550 us/layer on v6e)
    router_w = torch.zeros((128,), dtype=top_k_weights.dtype, device=hidden_states.device)
    router_w = router_w.scatter_add(0, top_k_idx.to(torch.long), top_k_weights)
    h = F.relu(torch.einsum("h,eih->ei", hidden_states[0], up_proj)).pow(2)
    out = torch.einsum("ei,ehi->eh", h, down_proj)
    local_out = torch.einsum("eh,e->h", out.to(torch.float32), router_w).unsqueeze(0)
    return local_out
