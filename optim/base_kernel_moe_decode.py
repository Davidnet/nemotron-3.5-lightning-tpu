"""Standalone PyTorch reference for Nemotron-3.5-Lightning 4-chip EP MoE decode block.

Baseline is our current best compiled Dense-32 zero-gather einsum (549.8 us/layer = 10.63-13.13 ms/tok x 23
on TPU v6e-4, 85-95% HBM roofline streaming all 32 local experts).
Goal: beat 549.8 us/layer by using sparse indexed/conditional DMA in Pallas/Mosaic to read ONLY
the active local experts (where masked_weights > 0; ~1.5-2 out of 32 per rank on average at batch=1).

Exact production shapes on TPU v6e-4 (per rank, 32 local experts out of 128):
- hidden_states:  bf16[1, 2688]
- up_proj:        bf16[32, 1856, 2688]
- down_proj:      bf16[32, 2688, 1856]
- local_idx:      int32[6]  (clamped local expert indices in [0, 31])
- masked_weights: f32[6]    (routing weights; 0.0 for non-local experts, >0 for local experts)
Output:
- local_out:      f32[1, 2688] (weighted sum over active local experts, ready for all_reduce)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def get_inputs():
    torch.manual_seed(42)
    hidden_states = torch.randn(1, 2688, dtype=torch.bfloat16)
    up_proj = torch.randn(32, 1856, 2688, dtype=torch.bfloat16) * 0.02
    down_proj = torch.randn(32, 2688, 1856, dtype=torch.bfloat16) * 0.02
    # Realistic 4-chip EP decode: 2 of 6 selected experts are local to this rank
    local_idx = torch.tensor([3, 17, 0, 0, 0, 0], dtype=torch.int32)
    masked_weights = torch.tensor([0.62, 0.48, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    return [hidden_states, up_proj, down_proj, local_idx, masked_weights], []


def computation(
    hidden_states: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    local_idx: torch.Tensor,
    masked_weights: torch.Tensor,
) -> torch.Tensor:
    # Current best compiled baseline: zero-gather Dense-32 einsum (~549.8 us/layer on v6e)
    router_w = torch.zeros((32,), dtype=masked_weights.dtype, device=hidden_states.device)
    router_w = router_w.scatter_add(0, local_idx.to(torch.long), masked_weights)
    h = F.relu(torch.einsum("h,eih->ei", hidden_states[0], up_proj)).pow(2)
    out = torch.einsum("ei,ehi->eh", h, down_proj)
    local_out = torch.einsum("eh,e->h", out.to(torch.float32), router_w).unsqueeze(0)
    return local_out
