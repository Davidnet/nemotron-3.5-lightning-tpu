"""Optimized 4-chip TP-in-experts (and A/B EP) compiled static-cache decoder for NemotronHForCausalLM on torch_tpu.

Supports two MoE parallelism modes (selectable via `moe_mode="tp"|"ep"` or `NEMOTRON_MOE_MODE=tp|ep`):
- `moe_mode="tp"` (default, TP-in-experts): Each of the 4 ranks holds all 128 experts with the
  intermediate dim sharded 4-way (480 per rank, zero-padded to 512 per rank). `up_proj` is
  column-parallel along `I`, `down_proj` is row-parallel along `I`, and partial sums reduce via
  the existing `dist.all_reduce`. Uses re-tuned Pallas `k02/iter5` (`E=128, K=6 always active,
  I=512, H=2688`, ~23.98 us/layer on-device), eliminating EP routing skew at `all_reduce`.
- `moe_mode="ep"` (Expert Parallelism, retained behind flag for A/B): Each rank holds 32 full
  experts (`I=1856` zero-padded to `1920`), using Pallas `k01/iter3`.
"""

from __future__ import annotations

import contextlib
import gc
import os
from typing import Callable, Optional

import torch
import torch._dynamo
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
try:
    import torch_tpu  # noqa: F401
except ImportError:
    torch_tpu = None

torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)


def _moe_prefill_chunk_raw(
    x_pad: torch.Tensor,
    rw_pad: torch.Tensor,
    up_w: torch.Tensor,
    down_t: torch.Tensor,
) -> torch.Tensor:
    """Contract (e, i) directly without materializing [E, C, H] out_e; FP32 h*router_w & accumulation.
    Expects down_t pre-transposed to [E, I, H] once per layer outside the chunk loop (no per-chunk copy)."""
    h = F.relu(torch.einsum("ch,eih->cei", x_pad, up_w))
    h = h * h
    hw_f32 = h.to(torch.float32) * rw_pad.unsqueeze(-1)
    return torch.einsum("cei,eih->ch", hw_f32, down_t.to(torch.float32))


if hasattr(torch, "tpu") and hasattr(torch.tpu, "distributed"):
    _spmd_dec = getattr(torch.tpu.distributed, "spmd_safe", None)
    if _spmd_dec is not None:
        _moe_prefill_chunk_raw = _spmd_dec(_moe_prefill_chunk_raw)

if torch_tpu is not None:
    _MOE_PREFILL_CHUNK_COMPILED = torch.compile(
        _moe_prefill_chunk_raw, backend="tpu", dynamic=False, fullgraph=True
    )
else:
    _MOE_PREFILL_CHUNK_COMPILED = _moe_prefill_chunk_raw


class FastShardedNemotronHExperts(nn.Module):
    """TP-in-experts (default) or EP replacement for NemotronHExperts with Pallas decode."""

    def __init__(
        self,
        experts: nn.Module,
        rank: int,
        world_size: int,
        moe_mode: str = "tp",
        prefill_chunk_size: int = 2048,
        custom_decode_fn: Optional[Callable] = None,
        use_pallas_moe: bool = True,
        reduce_output: bool = True,
    ):
        super().__init__()
        mode = moe_mode.lower().strip()
        if mode not in ("tp", "ep"):
            raise ValueError(f"Unsupported moe_mode={moe_mode!r}; expected 'tp' or 'ep'.")

        self.moe_mode = mode
        self.reduce_output = reduce_output
        self.num_experts = int(experts.num_experts)
        self.rank = rank
        self.world_size = world_size
        self.prefill_chunk_size = prefill_chunk_size
        self.custom_decode_fn = custom_decode_fn
        self.enable_pallas_decode = use_pallas_moe
        self._pallas_op = None
        self._sparse_moe_prefill = os.environ.get("NEMOTRON_SPARSE_MOE_PREFILL", "1") == "1"
        if use_pallas_moe and custom_decode_fn is None:
            from pallas_moe_decode import get_pallas_moe_decode_op
            self._pallas_op = get_pallas_moe_decode_op(moe_mode=self.moe_mode)

        if self.moe_mode == "tp":
            # TP-in-experts: every rank holds all 128 experts with intermediate dim I sharded
            # 4-way (1920 // 4 = 480 per rank, zero-padded to 512 per rank for 128-lane & 256-MXU alignment).
            self.local_num_experts = self.num_experts
            self.local_start = 0
            self.local_end = self.num_experts

            inter_full = int(experts.up_proj.shape[1])
            inter_aligned = ((inter_full + 127) // 128) * 128
            if inter_aligned % world_size != 0:
                raise ValueError(
                    f"Aligned intermediate_size={inter_aligned} not divisible by world_size={world_size}"
                )
            self.tp_inter_unpadded = inter_aligned // world_size  # 480 on world_size=4
            self.tp_inter_padded = ((self.tp_inter_unpadded + 127) // 128) * 128  # 512 on world_size=4

            i_start = rank * self.tp_inter_unpadded
            i_end = min(i_start + self.tp_inter_unpadded, inter_full)
            if i_end > i_start:
                up_slice = experts.up_proj.detach()[:, i_start:i_end, :].contiguous().clone()
                down_slice = experts.down_proj.detach()[:, :, i_start:i_end].contiguous().clone()
            else:
                h_dim = int(experts.up_proj.shape[2])
                up_slice = torch.zeros(
                    (self.num_experts, 0, h_dim), dtype=experts.up_proj.dtype
                )
                down_slice = torch.zeros(
                    (self.num_experts, h_dim, 0), dtype=experts.down_proj.dtype
                )

            pad_i = self.tp_inter_padded - up_slice.shape[1]
            if pad_i > 0:
                up_slice = F.pad(up_slice, (0, 0, 0, pad_i)).contiguous()
                down_slice = F.pad(down_slice, (0, pad_i)).contiguous()
            # Store TP weights in [E, H, I] and [E, I, H] so BOTH decode Pallas and prefill
            # torch._grouped_mm read them directly with zero transpose and one single weight copy.
            up_slice = up_slice.transpose(1, 2).contiguous()      # [E, H, I]
            down_slice = down_slice.transpose(1, 2).contiguous()  # [E, I, H]
        else:
            # EP: each rank holds 32 full experts (128 // 4), I padded 1856 -> 1920 for 128-lane alignment.
            if self.num_experts % world_size != 0:
                raise ValueError(
                    f"num_experts={self.num_experts} not divisible by world_size={world_size}"
                )
            self.local_num_experts = self.num_experts // world_size
            self.local_start = rank * self.local_num_experts
            self.local_end = self.local_start + self.local_num_experts

            up_slice = (
                experts.up_proj.detach()[self.local_start : self.local_end].contiguous().clone()
            )
            down_slice = (
                experts.down_proj.detach()[self.local_start : self.local_end].contiguous().clone()
            )

            if self._pallas_op is not None:
                inter = up_slice.shape[1]
                pad_i = (128 - (inter % 128)) % 128
                if pad_i > 0:
                    up_slice = F.pad(up_slice, (0, 0, 0, pad_i)).contiguous()
                    down_slice = F.pad(down_slice, (0, pad_i)).contiguous()

        self.up_proj = nn.Parameter(up_slice, requires_grad=False)
        self.down_proj = nn.Parameter(down_slice, requires_grad=False)
        self.act_fn = experts.act_fn

    def _forward_decode(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self.custom_decode_fn is not None:
            return self.custom_decode_fn(
                hidden_states,
                top_k_index,
                top_k_weights,
                self.up_proj,
                self.down_proj,
                self.local_start,
                self.local_end,
                self.local_num_experts,
            )

        if self.moe_mode == "tp":
            # TP-in-experts: all 128 experts are local and all K=6 routed slots are unconditionally active.
            if self._pallas_op is not None and self.enable_pallas_decode:
                return self._pallas_op(
                    hidden_states,
                    self.up_proj,
                    self.down_proj,
                    top_k_index.to(torch.int32).reshape(-1),
                    top_k_weights.to(torch.float32).reshape(-1),
                )

            # Eager / non-Pallas TP fallback: gather 6 routed experts, up->relu2->down partial sum in f32.
            idx6 = top_k_index.reshape(-1).to(torch.long)
            w6 = top_k_weights.reshape(-1).to(torch.float32)
            up_sel = self.up_proj.index_select(0, idx6)      # [K, H, I]
            down_sel = self.down_proj.index_select(0, idx6)  # [K, I, H]
            h = self.act_fn(torch.einsum("h,khi->ki", hidden_states[0], up_sel))
            out_k = torch.einsum("ki,kih->kh", h.float(), down_sel.float())
            return torch.einsum("kh,k->h", out_k, w6).unsqueeze(0)

        # EP mode: mask to local expert range [local_start, local_end).
        in_local = (top_k_index >= self.local_start) & (top_k_index < self.local_end)
        local_idx = (top_k_index - self.local_start).clamp(0, self.local_num_experts - 1)
        masked_weights = torch.where(
            in_local, top_k_weights, torch.zeros_like(top_k_weights)
        )

        if self._pallas_op is not None and self.enable_pallas_decode:
            return self._pallas_op(
                hidden_states,
                self.up_proj,
                self.down_proj,
                local_idx.to(torch.int32).reshape(-1),
                masked_weights.to(torch.float32).reshape(-1),
            )

        router_w = torch.zeros(
            (self.local_num_experts,),
            dtype=top_k_weights.dtype,
            device=hidden_states.device,
        )
        router_w = router_w.scatter_add(0, local_idx[0], masked_weights[0])
        h = self.act_fn(torch.einsum("h,eih->ei", hidden_states[0], self.up_proj))
        out = torch.einsum("ei,ehi->eh", h, self.down_proj)
        local_out = torch.einsum("eh,e->h", out.to(top_k_weights.dtype), router_w).unsqueeze(0)
        return local_out

    def _forward_chunked_dense(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        chunks = []
        cs = self.prefill_chunk_size
        # TP stores up_proj=[E,H,I], down_proj=[E,I,H]; EP stores up_proj=[E,I,H], down_proj=[E,H,I].
        if self.enable_pallas_decode:
            down_t = self.down_proj.detach() if self.moe_mode == "tp" else self.down_proj.detach().transpose(1, 2).contiguous()
            up_d = self.up_proj.detach().transpose(1, 2).contiguous() if self.moe_mode == "tp" else self.up_proj.detach()
        else:
            down_t = None
            up_d = None
        try:
            for start in range(0, num_tokens, cs):
                end = min(start + cs, num_tokens)
                n = end - start
                x_c = hidden_states[start:end]
                idx_c = top_k_index[start:end]
                w_c = top_k_weights[start:end]

                if self.moe_mode == "tp":
                    router_w = torch.zeros(
                        (n, self.num_experts),
                        dtype=torch.float32,
                        device=w_c.device,
                    )
                    router_w.scatter_add_(1, idx_c, w_c.to(torch.float32))
                else:
                    in_local = (idx_c >= self.local_start) & (idx_c < self.local_end)
                    local_idx = (idx_c - self.local_start).clamp(0, self.local_num_experts - 1)
                    masked_w = torch.where(in_local, w_c, torch.zeros_like(w_c))
                    router_w = torch.zeros(
                        (n, self.local_num_experts),
                        dtype=torch.float32,
                        device=w_c.device,
                    )
                    router_w.scatter_add_(1, local_idx, masked_w.to(torch.float32))

                if not self.enable_pallas_decode:
                    # Keep uncompiled eager reference oracle untouched when Pallas/fast path is disabled
                    if self.moe_mode == "tp":
                        h = torch.einsum("ch,ehi->eci", x_c, self.up_proj)
                        h = self.act_fn(h)
                        out_e = torch.einsum("eci,eih->ech", h, self.down_proj)
                    else:
                        h = torch.einsum("ch,eih->eci", x_c, self.up_proj)
                        h = self.act_fn(h)
                        out_e = torch.einsum("eci,ehi->ech", h, self.down_proj)
                    chunk_out = torch.einsum("ech,ce->ch", out_e.to(w_c.dtype), router_w.to(w_c.dtype))
                else:
                    pad_n = cs - n
                    if pad_n > 0:
                        x_pad = F.pad(x_c, (0, 0, 0, pad_n)).clone()
                        rw_pad = F.pad(router_w, (0, 0, 0, pad_n)).clone()
                        chunk_out = _MOE_PREFILL_CHUNK_COMPILED(x_pad, rw_pad, up_d, down_t)[:n]
                    else:
                        # .clone() ensures storage_offset() == 0 on chunks with start >= cs
                        chunk_out = _MOE_PREFILL_CHUNK_COMPILED(x_c.clone(), router_w, up_d, down_t)
                chunks.append(chunk_out)
        finally:
            del down_t, up_d

        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def _forward_segment_inline(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Static-shape inline MoE for compiled segmented prefill (sparse torch._grouped_mm or dense fallback)."""
        n, h_dim = hidden_states.shape
        if self.moe_mode == "tp" and self.enable_pallas_decode and self._sparse_moe_prefill:
            k = top_k_index.shape[1]
            m = n * k
            flat_experts = top_k_index.reshape(m).to(torch.int32)
            sort_order = torch.argsort(flat_experts)
            sorted_experts = flat_experts.index_select(0, sort_order)
            counts = torch.zeros(
                self.num_experts, dtype=torch.int32, device=hidden_states.device
            ).scatter_add(0, sorted_experts.to(torch.long), torch.ones_like(sorted_experts))
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            x_sorted = hidden_states.index_select(0, torch.div(sort_order, k, rounding_mode="floor"))
            h = torch._grouped_mm(x_sorted, self.up_proj, offs=offs, out_dtype=hidden_states.dtype)
            h = F.relu(h)
            h = h * h
            y_sorted = torch._grouped_mm(h, self.down_proj, offs=offs, out_dtype=hidden_states.dtype)
            inv_nk = torch.argsort(sort_order).view(n, k)
            w_f32 = top_k_weights.to(torch.float32)
            out = y_sorted.index_select(0, inv_nk[:, 0]).to(torch.float32) * w_f32[:, 0:1]
            for slot in range(1, k):
                out = out + y_sorted.index_select(0, inv_nk[:, slot]).to(torch.float32) * w_f32[:, slot : slot + 1]
            return out

        if self.moe_mode == "tp":
            router_w = torch.zeros(
                (n, self.num_experts),
                dtype=torch.float32,
                device=top_k_weights.device,
            ).scatter_add(1, top_k_index, top_k_weights.to(torch.float32))
            h = F.relu(torch.einsum("ch,ehi->cei", hidden_states, self.up_proj))
            h = h * h
            hw_f32 = h.to(torch.float32) * router_w.unsqueeze(-1)
            return torch.einsum("cei,eih->ch", hw_f32, self.down_proj.to(torch.float32))
        else:
            in_local = (top_k_index >= self.local_start) & (top_k_index < self.local_end)
            local_idx = (top_k_index - self.local_start).clamp(0, self.local_num_experts - 1)
            masked_w = torch.where(in_local, top_k_weights, torch.zeros_like(top_k_weights))
            router_w = torch.zeros(
                (n, self.local_num_experts),
                dtype=torch.float32,
                device=top_k_weights.device,
            ).scatter_add(1, local_idx, masked_w.to(torch.float32))
            h = F.relu(torch.einsum("ch,eih->cei", hidden_states, self.up_proj))
            h = h * h
            hw_f32 = h.to(torch.float32) * router_w.unsqueeze(-1)
            return torch.einsum("cei,ehi->ch", hw_f32, self.down_proj.to(torch.float32))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 1:
            local_out = self._forward_decode(hidden_states, top_k_index, top_k_weights)
        elif torch.compiler.is_compiling():
            local_out = self._forward_segment_inline(hidden_states, top_k_index, top_k_weights)
        else:
            local_out = self._forward_chunked_dense(hidden_states, top_k_index, top_k_weights)

        if not self.reduce_output:
            return local_out

        if self.world_size > 1 and dist.is_initialized():
            dist.all_reduce(local_out, op=dist.ReduceOp.SUM)

        return local_out.to(hidden_states.dtype)


class FastTPSharedExpertsMLP(nn.Module):
    """4-way TP column/row-parallel shared expert MLP (zero-padded to 128-lane multiple)."""

    def __init__(self, mlp: nn.Module, rank: int, world_size: int):
        super().__init__()
        up_w = mlp.up_proj.weight.detach()    # [I_s, H]
        down_w = mlp.down_proj.weight.detach()  # [H, I_s]
        inter_full, h_dim = int(up_w.shape[0]), int(up_w.shape[1])
        inter_aligned = ((inter_full + 127) // 128) * 128
        shard_unpadded = inter_aligned // world_size
        shard_padded = ((shard_unpadded + 127) // 128) * 128

        i_start = rank * shard_unpadded
        i_end = min(i_start + shard_unpadded, inter_full)
        up_slice = up_w[i_start:i_end, :].contiguous().clone()
        down_slice = down_w[:, i_start:i_end].contiguous().clone()
        pad_i = shard_padded - up_slice.shape[0]
        if pad_i > 0:
            up_slice = F.pad(up_slice, (0, 0, 0, pad_i)).contiguous()
            down_slice = F.pad(down_slice, (0, pad_i)).contiguous()

        self.up_proj = nn.Linear(h_dim, shard_padded, bias=False, dtype=up_w.dtype)
        self.down_proj = nn.Linear(shard_padded, h_dim, bias=False, dtype=down_w.dtype)
        self.up_proj.weight = nn.Parameter(up_slice, requires_grad=False)
        self.down_proj.weight = nn.Parameter(down_slice, requires_grad=False)
        self.act_fn = mlp.act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.up_proj(x)))


def _route_exact_fp32(
    gate: nn.Module, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact IEEE-754 FP32 router reduction matching NemotronHTopkRouter.forward's 3-tuple."""
    x_f32 = hidden_states.view(-1, gate.hidden_dim).to(torch.float32)
    w_f32 = gate.weight.to(torch.float32)
    if x_f32.shape[0] == 1:
        router_logits = (x_f32 * w_f32).sum(dim=-1).unsqueeze(0)
    elif torch.compiler.is_compiling():
        mode = os.environ.get("NEMOTRON_PREFILL_ROUTER_MODE", "mxu").strip()
        if mode == "vpu_exact":
            # Exact IEEE-754 FP32 VPU multiply-reduce (+73 ms on 8K prefill).
            router_logits = (x_f32.unsqueeze(1) * w_f32.unsqueeze(0)).sum(dim=-1)
        else:
            # Default 1-pass MXU linear: both normed x (bf16) and checkpoint-loaded gate.weight (bf16->f32)
            # are exact BF16, so 1 pass is exact BF16xBF16->FP32 with no truncation (Gate 1 v2 99.22% PASS).
            router_logits = F.linear(x_f32, w_f32)
    else:
        if hasattr(torch, "tpu") and hasattr(torch.tpu, "precision"):
            with torch.tpu.precision(torch.tpu.Precision.HIGHEST):
                router_logits = F.linear(x_f32, w_f32)
        else:
            router_logits = F.linear(x_f32, w_f32)
    scores = router_logits.sigmoid()
    scores_for_choice = scores + gate.e_score_correction_bias
    group_scores = (
        scores_for_choice.view(-1, gate.num_group, gate.num_experts // gate.num_group)
        .topk(2, dim=-1)[0]
        .sum(dim=-1)
    )
    group_idx = torch.topk(group_scores, k=gate.topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(-1, gate.num_group, gate.num_experts // gate.num_group)
        .reshape(-1, gate.num_experts)
    )
    scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
    topk_indices = torch.topk(scores_for_choice, k=gate.top_k, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_indices)
    if gate.norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weights = topk_weights * gate.routed_scaling_factor
    return router_logits, topk_weights, topk_indices


class FastExactRouterGate(nn.Module):
    """Wraps NemotronHTopkRouter to preserve exact IEEE-754 FP32 single-token routing."""

    def __init__(self, gate: nn.Module):
        super().__init__()
        self.gate = gate

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _route_exact_fp32(self.gate, hidden_states)


class FastTPNemotronHMoE(nn.Module):
    """TP-in-experts NemotronHMoE fusing routed + shared expert partial sums into 1 all_reduce."""

    def __init__(
        self,
        moe_block: nn.Module,
        rank: int,
        world_size: int,
        prefill_chunk_size: int = 2048,
        custom_decode_fn: Optional[Callable] = None,
        use_pallas_moe: bool = True,
    ):
        super().__init__()
        self.world_size = world_size
        self.gate = moe_block.gate
        self.fc1_latent_proj = moe_block.fc1_latent_proj
        self.fc2_latent_proj = moe_block.fc2_latent_proj
        self.experts = FastShardedNemotronHExperts(
            moe_block.experts,
            rank=rank,
            world_size=world_size,
            moe_mode="tp",
            prefill_chunk_size=prefill_chunk_size,
            custom_decode_fn=custom_decode_fn,
            use_pallas_moe=use_pallas_moe,
            reduce_output=False,
        )
        if (
            hasattr(moe_block, "shared_experts")
            and moe_block.shared_experts is not None
            and hasattr(moe_block.shared_experts, "up_proj")
            and hasattr(moe_block.shared_experts, "down_proj")
        ):
            self.shared_experts = FastTPSharedExpertsMLP(
                moe_block.shared_experts, rank=rank, world_size=world_size
            )
            self._shared_sharded = True
        else:
            self.shared_experts = getattr(moe_block, "shared_experts", None)
            self._shared_sharded = False
        self._prefill_ar_bf16 = os.environ.get("NEMOTRON_PREFILL_AR_BF16", "1") == "1"

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        _, topk_weights, topk_indices = _route_exact_fp32(self.gate, hidden_states)
        flat_x = hidden_states.view(-1, hidden_states.shape[-1])

        routed_x = self.fc1_latent_proj(flat_x)
        routed_partial = self.experts(routed_x, topk_indices, topk_weights)  # f32[T, H]
        routed_partial = self.fc2_latent_proj(routed_partial)

        if self._shared_sharded:
            shared_partial = self.shared_experts(flat_x).to(torch.float32)
            total_partial = routed_partial + shared_partial
            if self.world_size > 1 and dist.is_initialized():
                if self._prefill_ar_bf16 and flat_x.shape[0] > 1:
                    total_bf16 = total_partial.to(residuals.dtype)
                    dist.all_reduce(total_bf16, op=dist.ReduceOp.SUM)
                    return total_bf16.view(*orig_shape)
                dist.all_reduce(total_partial, op=dist.ReduceOp.SUM)
            return total_partial.to(residuals.dtype).view(*orig_shape)

        if self.world_size > 1 and dist.is_initialized():
            if self._prefill_ar_bf16 and flat_x.shape[0] > 1:
                routed_bf16 = routed_partial.to(residuals.dtype)
                dist.all_reduce(routed_bf16, op=dist.ReduceOp.SUM)
                out = routed_bf16.view(*orig_shape)
            else:
                dist.all_reduce(routed_partial, op=dist.ReduceOp.SUM)
                out = routed_partial.to(residuals.dtype).view(*orig_shape)
        else:
            out = routed_partial.to(residuals.dtype).view(*orig_shape)
        if self.shared_experts is not None:
            out = out + self.shared_experts(residuals)
        return out


class FastVocabParallelLMHead(nn.Module):
    """TP=4 vocab-sharded lm_head (32,768 rows/rank) with 1-collective distributed greedy argmax.

    - `forward(h)`: gathers full [..., vocab_size] logits across ranks (used by prefill, eager oracle,
      Control B, and sampling / teacher-forced audits).
    - `forward_greedy_argmax(h)`: computes local (max_val, global_idx) per rank and resolves global
      argmax via a single 32-byte `dist.all_reduce(SUM)` (ties broken to lowest global token id).
    """

    def __init__(self, orig_lm_head: nn.Linear, rank: int, world_size: int):
        super().__init__()
        vocab_size, hidden_size = orig_lm_head.weight.shape
        if vocab_size % world_size != 0:
            raise ValueError(f"vocab_size {vocab_size} not divisible by world_size {world_size}")
        if vocab_size >= (1 << 24):
            raise ValueError(f"vocab_size {vocab_size} exceeds exact float32 integer range")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.rank = rank
        self.world_size = world_size
        self.vocab_shard_size = vocab_size // world_size
        self.vocab_start = rank * self.vocab_shard_size
        self.vocab_end = self.vocab_start + self.vocab_shard_size

        w_slice = orig_lm_head.weight.detach()[self.vocab_start : self.vocab_end].contiguous()
        self.weight = nn.Parameter(w_slice, requires_grad=False)
        if orig_lm_head.bias is not None:
            b_slice = orig_lm_head.bias.detach()[self.vocab_start : self.vocab_end].contiguous()
            self.bias = nn.Parameter(b_slice, requires_grad=False)
        else:
            self.register_parameter("bias", None)

        val_mask = torch.zeros(2 * world_size, dtype=torch.bool)
        val_mask[rank] = True
        idx_mask = torch.zeros(2 * world_size, dtype=torch.bool)
        idx_mask[world_size + rank] = True
        self.register_buffer("_val_mask", val_mask, persistent=False)
        self.register_buffer("_idx_mask", idx_mask, persistent=False)
        self.register_buffer("_zeros_pack", torch.zeros(2 * world_size, dtype=torch.float32), persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        local_logits = F.linear(hidden_states, self.weight, self.bias)
        if self.world_size <= 1 or not dist.is_initialized():
            return local_logits
        local_contig = local_logits.contiguous()
        if torch.compiler.is_compiling():
            from torch.distributed import _functional_collectives as funcol
            gathered_0 = funcol.all_gather_tensor(local_contig, gather_dim=0, group=dist.group.WORLD)
            # gathered_0 has shape [world_size * B, S, shard] -> permute to [B, S, world_size * shard]
            b, s, sh = local_contig.shape
            return gathered_0.view(self.world_size, b, s, sh).permute(1, 2, 0, 3).reshape(b, s, self.vocab_size)
        gathered = [torch.empty_like(local_contig) for _ in range(self.world_size)]
        dist.all_gather(gathered, local_contig)
        return torch.cat(gathered, dim=-1)

    def forward_greedy_argmax(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Exact distributed greedy argmax over sharded vocab; ties -> lowest global token id."""
        local_logits = F.linear(hidden_states[:, -1:, :], self.weight, self.bias)[0, 0, :].float()
        local_val, local_idx = local_logits.max(dim=-1)
        global_idx = local_idx + self.vocab_start
        if self.world_size <= 1 or not dist.is_initialized():
            return global_idx.to(torch.long).view(1, 1)
        # Pack [val_0..val_{W-1}, idx_0..idx_{W-1}] into f32[2W] (32 B for W=4); idx < 2^24 is exact in f32.
        packed = torch.where(self._val_mask, local_val, self._zeros_pack)
        packed = torch.where(self._idx_mask, global_idx.to(torch.float32), packed)
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        # argmax picks the lowest rank on ties, which has the lowest vocab_start -> lowest global token id.
        best_rank = packed[: self.world_size].argmax(dim=0).view(1)
        idxs = packed[self.world_size :]
        best_tok = idxs.index_select(0, best_rank).to(torch.long).view(1, 1)
        return best_tok


class RowParallelLinearTP(nn.Module):
    """Row-parallel Linear (input dim sharded across TP ranks) with FP32 all_reduce(SUM)."""

    def __init__(self, orig_linear: nn.Linear, rank: int, world_size: int):
        super().__init__()
        out_f, in_f = orig_linear.weight.shape
        if in_f % world_size != 0:
            raise ValueError(f"in_features {in_f} not divisible by world_size {world_size}")
        shard = in_f // world_size
        start = rank * shard
        self.in_features = shard
        self.out_features = out_f
        self.rank = rank
        self.world_size = world_size
        self.weight = nn.Parameter(orig_linear.weight.detach()[:, start : start + shard].contiguous(), requires_grad=False)
        if orig_linear.bias is not None and rank == 0:
            self.bias = nn.Parameter(orig_linear.bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self._prefill_ar_bf16 = os.environ.get("NEMOTRON_PREFILL_AR_BF16", "1") == "1"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if self.world_size > 1 and dist.is_initialized():
            if self._prefill_ar_bf16 and x.shape[-2] > 1:
                dist.all_reduce(out, op=dist.ReduceOp.SUM)
                return out
            out_f32 = out.to(torch.float32)
            dist.all_reduce(out_f32, op=dist.ReduceOp.SUM)
            return out_f32.to(out.dtype)
        return out


def shard_mamba2_mixer_tp(mixer: nn.Module, rank: int, world_size: int) -> None:
    """In-place TP sharding of NemotronHMamba2Mixer along heads & groups (per-segment in_proj/conv1d)."""
    if getattr(mixer, "_tp_sharded", False) or world_size <= 1:
        return
    inter = int(mixer.intermediate_size)
    ng = int(mixer.n_groups)
    d_state = int(mixer.ssm_state_size)
    nh = int(mixer.num_heads)
    if inter % world_size != 0 or ng % world_size != 0 or nh % world_size != 0:
        raise ValueError(f"Mamba dims (inter={inter}, ng={ng}, nh={nh}) not divisible by {world_size}")
    inter_s = inter // world_size
    ng_s = ng // world_size
    bc_s = ng_s * d_state
    nh_s = nh // world_size
    if inter_s % int(mixer.norm.group_size) != 0:
        raise ValueError(f"Mamba norm group_size {mixer.norm.group_size} does not divide inter_s {inter_s}")

    # 1. Per-segment in_proj slicing: [z (inter) | x (inter) | B (ng*d_state) | C (ng*d_state) | dt (nh)]
    b_off = 2 * inter
    c_off = b_off + ng * d_state
    dt_off = c_off + ng * d_state

    def _slice_in_proj(t: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                t[rank * inter_s : (rank + 1) * inter_s],
                t[inter + rank * inter_s : inter + (rank + 1) * inter_s],
                t[b_off + rank * bc_s : b_off + (rank + 1) * bc_s],
                t[c_off + rank * bc_s : c_off + (rank + 1) * bc_s],
                t[dt_off + rank * nh_s : dt_off + (rank + 1) * nh_s],
            ],
            dim=0,
        ).contiguous()

    old_in = mixer.in_proj
    new_in_w = _slice_in_proj(old_in.weight.detach())
    new_in = nn.Linear(old_in.in_features, new_in_w.shape[0], bias=(old_in.bias is not None), dtype=new_in_w.dtype)
    new_in.weight = nn.Parameter(new_in_w, requires_grad=False)
    if old_in.bias is not None:
        new_in.bias = nn.Parameter(_slice_in_proj(old_in.bias.detach()), requires_grad=False)
    mixer.in_proj = new_in

    # 2. Per-segment conv1d slicing: [x (inter) | B (ng*d_state) | C (ng*d_state)]
    def _slice_conv(t: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                t[rank * inter_s : (rank + 1) * inter_s],
                t[inter + rank * bc_s : inter + (rank + 1) * bc_s],
                t[inter + ng * d_state + rank * bc_s : inter + ng * d_state + (rank + 1) * bc_s],
            ],
            dim=0,
        ).contiguous()

    old_conv = mixer.conv1d
    new_conv_dim = inter_s + 2 * bc_s
    new_cw = _slice_conv(old_conv.weight.detach())
    new_conv = nn.Conv1d(
        in_channels=new_conv_dim,
        out_channels=new_conv_dim,
        kernel_size=old_conv.kernel_size[0],
        groups=new_conv_dim,
        padding=old_conv.padding[0],
        bias=(old_conv.bias is not None),
        dtype=new_cw.dtype,
    )
    new_conv.weight = nn.Parameter(new_cw, requires_grad=False)
    if old_conv.bias is not None:
        new_conv.bias = nn.Parameter(_slice_conv(old_conv.bias.detach()), requires_grad=False)
    mixer.conv1d = new_conv

    # 3. Per-head parameters (A_log, D, dt_bias) and gated-RMSNorm weight
    mixer.A_log = nn.Parameter(mixer.A_log.detach()[rank * nh_s : (rank + 1) * nh_s].contiguous(), requires_grad=False)
    mixer.D = nn.Parameter(mixer.D.detach()[rank * nh_s : (rank + 1) * nh_s].contiguous(), requires_grad=False)
    mixer.dt_bias = nn.Parameter(mixer.dt_bias.detach()[rank * nh_s : (rank + 1) * nh_s].contiguous(), requires_grad=False)
    mixer.norm.weight = nn.Parameter(
        mixer.norm.weight.detach()[rank * inter_s : (rank + 1) * inter_s].contiguous(), requires_grad=False
    )

    # 4. Row-parallel out_proj + all_reduce
    mixer.out_proj = RowParallelLinearTP(mixer.out_proj, rank=rank, world_size=world_size)

    # 5. Update mixer dims so HF prefill, eager, and fast decode all share sharded weights/states
    mixer.num_heads = nh_s
    mixer.intermediate_size = inter_s
    mixer.n_groups = ng_s
    mixer.conv_dim = new_conv_dim
    mixer._tp_sharded = True


def shard_attention_tp(mixer: nn.Module, rank: int, world_size: int) -> None:
    """In-place TP sharding of NemotronHAttention: contiguous Q split + 1 KV head/rank (ranks 0-1: KV0, 2-3: KV1)."""
    if getattr(mixer, "_tp_sharded", False) or world_size <= 1:
        return
    hd = int(mixer.head_dim)
    num_q = mixer.q_proj.out_features // hd
    num_kv = mixer.k_proj.out_features // hd
    if num_q % world_size != 0:
        raise ValueError(f"num_attention_heads {num_q} not divisible by {world_size}")
    q_per_rank = num_q // world_size
    q_per_kv = num_q // num_kv
    if q_per_kv % q_per_rank != 0:
        raise ValueError(f"Contiguous Q split ({q_per_rank}) spans KV head boundary ({q_per_kv})")
    kv_idx = (rank * q_per_rank) // q_per_kv

    def _slice_rows(lin: nn.Linear, start: int, end: int) -> nn.Linear:
        w = lin.weight.detach()[start:end].contiguous()
        out = nn.Linear(lin.in_features, end - start, bias=(lin.bias is not None), dtype=w.dtype)
        out.weight = nn.Parameter(w, requires_grad=False)
        if lin.bias is not None:
            out.bias = nn.Parameter(lin.bias.detach()[start:end].contiguous(), requires_grad=False)
        return out

    q_start = rank * q_per_rank * hd
    q_end = (rank + 1) * q_per_rank * hd
    mixer.q_proj = _slice_rows(mixer.q_proj, q_start, q_end)
    mixer.k_proj = _slice_rows(mixer.k_proj, kv_idx * hd, (kv_idx + 1) * hd)
    mixer.v_proj = _slice_rows(mixer.v_proj, kv_idx * hd, (kv_idx + 1) * hd)
    mixer.o_proj = RowParallelLinearTP(mixer.o_proj, rank=rank, world_size=world_size)
    mixer.num_key_value_groups = q_per_rank
    mixer._tp_sharded = True


def set_pallas_moe_decode_enabled(model: nn.Module, enabled: bool) -> None:
    """Toggle Pallas MoE decode op on/off in-place (e.g. for true PyTorch eager Gate 1 parity)."""
    for module in model.modules():
        if isinstance(module, FastShardedNemotronHExperts):
            module.enable_pallas_decode = enabled


def pin_rank_to_numa_physical_cores(
    rank: int, world_size: int, cores_per_rank: int = 16, numa_node: int = 0
) -> list[int]:
    """Pin current process onto disjoint physical cores (1st SMT sibling only) of a single NUMA node."""
    if not hasattr(os, "sched_setaffinity"):
        return []
    node_cpulist_path = f"/sys/devices/system/node/node{numa_node}/cpulist"
    node_cpus: set[int] = set()
    if os.path.exists(node_cpulist_path):
        raw = open(node_cpulist_path).read().strip()
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-", 1)
                node_cpus.update(range(int(lo), int(hi) + 1))
            else:
                node_cpus.add(int(part))
    else:
        node_cpus = set(os.sched_getaffinity(0))

    physical_primaries: list[int] = []
    seen_groups: set[tuple[int, ...]] = set()
    for cpu in sorted(node_cpus):
        sib_path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        if os.path.exists(sib_path):
            sib_raw = open(sib_path).read().strip()
            sibs: list[int] = []
            for part in sib_raw.split(","):
                if "-" in part:
                    lo, hi = part.split("-", 1)
                    sibs.extend(range(int(lo), int(hi) + 1))
                else:
                    sibs.append(int(part))
            grp = tuple(sorted(sibs))
            if grp not in seen_groups:
                seen_groups.add(grp)
                physical_primaries.append(grp[0])
        else:
            physical_primaries.append(cpu)

    per_rank = min(cores_per_rank, max(1, len(physical_primaries) // max(1, world_size)))
    start = rank * per_rank
    assigned = physical_primaries[start : start + per_rank]
    if assigned:
        os.sched_setaffinity(0, set(assigned))
    return sorted(os.sched_getaffinity(0))


def apply_nemotron_h_dt_limit_fix(model: nn.Module) -> dict[str, object]:
    """Work around transformers#48989: NemotronHMamba2Mixer.__init__ sets
    time_step_limit=(config.time_step_min, inf) instead of tuple(config.time_step_limit)=(0.0, inf),
    which clamps dt>=0.001 in chunked prefill/oracle while recurrent decode does not clamp."""
    cfg_limit = tuple(float(v) for v in model.config.time_step_limit)
    before: list[tuple[float, float]] = []
    after: list[tuple[float, float]] = []
    for blk in model.model.layers:
        if getattr(blk, "block_type", None) == "linear_attention":
            cur = getattr(blk.mixer, "time_step_limit", None)
            before.append(tuple(float(v) for v in cur) if cur is not None else (-1.0, -1.0))
            blk.mixer.time_step_limit = cfg_limit
            after.append(tuple(float(v) for v in blk.mixer.time_step_limit))
    confirmed = len(after) > 0 and all(v == (0.0, float("inf")) for v in after)
    if not confirmed:
        raise RuntimeError(f"Expected all Mamba layers time_step_limit==(0.0, inf), got {set(after)}")
    return {
        "num_mamba_layers": len(after),
        "config_time_step_limit": [str(v) for v in cfg_limit],
        "before_unique": [[str(x) for x in t] for t in sorted(set(before))],
        "after_unique": [[str(x) for x in t] for t in sorted(set(after))],
        "confirmed_0_inf": confirmed,
    }


def shard_nemotron_h_experts_fast(
    model: nn.Module,
    rank: int,
    world_size: int,
    moe_mode: Optional[str] = None,
    prefill_chunk_size: Optional[int] = None,
    custom_decode_fn: Optional[Callable] = None,
    use_pallas_moe: bool = True,
    fix_dt_limit: bool = True,
    shard_lm_head: Optional[bool] = None,
    shard_dense: Optional[bool] = None,
) -> int:
    if fix_dt_limit and hasattr(model, "model") and hasattr(model.model, "layers"):
        apply_nemotron_h_dt_limit_fix(model)
    resolved_mode = (moe_mode or os.environ.get("NEMOTRON_MOE_MODE", "tp")).lower().strip()
    if prefill_chunk_size is None:
        prefill_chunk_size = int(os.environ.get("NEMOTRON_PREFILL_CHUNK_SIZE", "2048"))
    if shard_lm_head is None:
        shard_lm_head = os.environ.get("NEMOTRON_SHARD_LM_HEAD", "1") == "1"
    if shard_dense is None:
        shard_dense = os.environ.get("NEMOTRON_SHARD_DENSE", "1") == "1"
    if shard_dense and world_size > 1 and hasattr(model, "model") and hasattr(model.model, "layers"):
        for blk in model.model.layers:
            btype = getattr(blk, "block_type", None)
            if btype == "linear_attention":
                shard_mamba2_mixer_tp(blk.mixer, rank=rank, world_size=world_size)
            elif btype == "full_attention":
                shard_attention_tp(blk.mixer, rank=rank, world_size=world_size)
    if (
        shard_lm_head
        and world_size > 1
        and hasattr(model, "lm_head")
        and isinstance(model.lm_head, nn.Linear)
        and not isinstance(model.lm_head, FastVocabParallelLMHead)
    ):
        orig_head = model.lm_head
        model.lm_head = FastVocabParallelLMHead(orig_head, rank=rank, world_size=world_size)
        del orig_head
    replaced = 0
    if resolved_mode == "tp" and hasattr(model, "model") and hasattr(model.model, "layers"):
        for blk in model.model.layers:
            mixer = getattr(blk, "mixer", None)
            experts = getattr(mixer, "experts", None) if mixer is not None else None
            if (
                mixer is not None
                and experts is not None
                and hasattr(experts, "up_proj")
                and hasattr(experts, "down_proj")
                and not isinstance(mixer, FastTPNemotronHMoE)
            ):
                blk.mixer = FastTPNemotronHMoE(
                    mixer,
                    rank=rank,
                    world_size=world_size,
                    prefill_chunk_size=prefill_chunk_size,
                    custom_decode_fn=custom_decode_fn,
                    use_pallas_moe=use_pallas_moe,
                )
                del mixer, experts
                replaced += 1
        if replaced > 0:
            gc.collect()
            return replaced

    for module in model.modules():
        experts = getattr(module, "experts", None)
        if (
            experts is not None
            and hasattr(experts, "up_proj")
            and hasattr(experts, "down_proj")
            and hasattr(experts, "num_experts")
            and not isinstance(experts, FastShardedNemotronHExperts)
        ):
            gate = getattr(module, "gate", None)
            if gate is not None and not isinstance(gate, FastExactRouterGate):
                module.gate = FastExactRouterGate(gate)
            module.experts = FastShardedNemotronHExperts(
                experts,
                rank=rank,
                world_size=world_size,
                moe_mode=resolved_mode,
                prefill_chunk_size=prefill_chunk_size,
                custom_decode_fn=custom_decode_fn,
                use_pallas_moe=use_pallas_moe,
            )
            del experts
            replaced += 1
    gc.collect()
    return replaced


class NemotronFastDecoder(nn.Module):
    """Static-cache, full-graph torch.compile decode engine for NemotronHForCausalLM."""

    def __init__(
        self,
        model: nn.Module,
        max_cache_len: int = 8192,
        compile_decode: bool = True,
        use_spmd_safe: bool = True,
        fullgraph: bool = True,
        compile_prefill: bool = True,
        prefill_segment_size: Optional[int] = None,
        prefill_short_segment_size: Optional[int] = None,
        prefill_long_segment_size: Optional[int] = None,
        segmented_prefill: Optional[bool] = None,
    ):
        super().__init__()
        self.model = model
        self.config = model.config
        self.max_cache_len = max_cache_len
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.prefill_segment_size = int(
            prefill_segment_size
            if prefill_segment_size is not None
            else os.environ.get("NEMOTRON_PREFILL_CHUNK_SIZE", "2048")
        )
        short_seg = int(
            prefill_short_segment_size
            if prefill_short_segment_size is not None
            else os.environ.get("NEMOTRON_PREFILL_SHORT_SEGMENT_SIZE", "256")
        )
        self.prefill_short_segment_size = (
            short_seg if (0 < short_seg < self.prefill_segment_size) else 0
        )
        long_seg = int(
            prefill_long_segment_size
            if prefill_long_segment_size is not None
            else os.environ.get("NEMOTRON_PREFILL_LONG_SEGMENT_SIZE", "8192")
        )
        self.prefill_long_segment_size = (
            long_seg if (long_seg > self.prefill_segment_size and long_seg <= max_cache_len) else 0
        )
        self.segmented_prefill = (
            segmented_prefill
            if segmented_prefill is not None
            else (os.environ.get("NEMOTRON_SEGMENTED_PREFILL", "1") == "1")
        )

        # Map layer indices to compact cache slot indices
        self.attn_layer_to_slot: dict[int, int] = {}
        self.mamba_layer_to_slot: dict[int, int] = {}
        for idx, blk in enumerate(model.model.layers):
            if blk.block_type == "full_attention":
                self.attn_layer_to_slot[idx] = len(self.attn_layer_to_slot)
            elif blk.block_type == "linear_attention":
                self.mamba_layer_to_slot[idx] = len(self.mamba_layer_to_slot)

        self.num_attn_layers = len(self.attn_layer_to_slot)
        self.num_mamba_layers = len(self.mamba_layer_to_slot)
        first_attn = next(
            blk.mixer for blk in model.model.layers if blk.block_type == "full_attention"
        )
        self.head_dim = int(first_attn.head_dim)
        self.num_kv_heads = int(first_attn.k_proj.out_features // self.head_dim)
        self.num_q_heads = int(first_attn.q_proj.out_features // self.head_dim)
        self.num_kv_groups = self.num_q_heads // self.num_kv_heads

        first_mamba = next(
            blk.mixer for blk in model.model.layers if blk.block_type == "linear_attention"
        )
        self.conv_dim = first_mamba.conv_dim
        self.conv_kernel = first_mamba.conv_kernel_size
        self.mamba_num_heads = first_mamba.num_heads
        self.mamba_head_dim = first_mamba.head_dim
        self.ssm_state_size = first_mamba.ssm_state_size
        self.n_groups = first_mamba.n_groups
        self.mamba_chunk_size = int(first_mamba.chunk_size)
        self.prefill_segment_buckets: list[int] = [self.prefill_segment_size]
        if self.prefill_short_segment_size > 0:
            self.prefill_segment_buckets.insert(0, self.prefill_short_segment_size)
        if self.prefill_long_segment_size > 0:
            self.prefill_segment_buckets.append(self.prefill_long_segment_size)
        for seg_sz in self.prefill_segment_buckets:
            if seg_sz % self.mamba_chunk_size != 0:
                raise ValueError(
                    f"prefill segment bucket ({seg_sz}) must be a multiple of "
                    f"mamba_chunk_size ({self.mamba_chunk_size})"
                )
        self.num_mamba_chunks = self.prefill_segment_size // self.mamba_chunk_size

        # Pre-allocate static caches on TPU
        self.k_caches = [
            torch.zeros(
                (1, self.num_kv_heads, max_cache_len, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            for _ in range(self.num_attn_layers)
        ]
        self.v_caches = [
            torch.zeros(
                (1, self.num_kv_heads, max_cache_len, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            for _ in range(self.num_attn_layers)
        ]
        # Read once at construction; the compiled decode graph bakes them in at trace time.
        self.ssm_readout_fp32 = os.environ.get("NEMOTRON_SSM_READOUT_FP32", "0") == "1"
        self.conv_state_fp32 = os.environ.get("NEMOTRON_CONV_STATE_FP32", "1") == "1"
        conv_dtype = torch.float32 if self.conv_state_fp32 else self.dtype
        self.conv_states = [
            torch.zeros(
                (1, self.conv_dim, self.conv_kernel),
                dtype=conv_dtype,
                device=self.device,
            )
            for _ in range(self.num_mamba_layers)
        ]
        self.ssm_states = [
            torch.zeros(
                (1, self.mamba_num_heads, self.mamba_head_dim, self.ssm_state_size),
                dtype=torch.float32,
                device=self.device,
            )
            for _ in range(self.num_mamba_layers)
        ]
        self.register_buffer(
            "pos_arange",
            torch.arange(max_cache_len, dtype=torch.long, device=self.device),
            persistent=False,
        )
        self.register_buffer(
            "seg_arange",
            torch.arange(self.prefill_segment_size, dtype=torch.long, device=self.device),
            persistent=False,
        )
        self.register_buffer(
            "conv_arange",
            torch.arange(self.conv_kernel, dtype=torch.long, device=self.device),
            persistent=False,
        )
        cs = self.mamba_chunk_size
        nc1 = self.num_mamba_chunks + 1
        self.register_buffer(
            "_segsum_chunk_strict",
            torch.tril(torch.ones(cs, cs, dtype=torch.bool, device=self.device), diagonal=-1),
            persistent=False,
        )
        self.register_buffer(
            "_segsum_chunk_incl",
            torch.tril(torch.ones(cs, cs, dtype=torch.bool, device=self.device), diagonal=0),
            persistent=False,
        )
        self.register_buffer(
            "_segsum_inter_strict",
            torch.tril(torch.ones(nc1, nc1, dtype=torch.bool, device=self.device), diagonal=-1),
            persistent=False,
        )
        self.register_buffer(
            "_segsum_inter_incl",
            torch.tril(torch.ones(nc1, nc1, dtype=torch.bool, device=self.device), diagonal=0),
            persistent=False,
        )
        self._seg_buffers: dict[int, dict[str, object]] = {}
        self._seg_start_tensors: dict[int, list[torch.Tensor]] = {}
        self._full_valid_len_tensors: dict[int, torch.Tensor] = {}
        for seg_sz in self.prefill_segment_buckets:
            n_ch = seg_sz // cs
            n_ch1 = n_ch + 1
            max_segs = (max_cache_len + seg_sz - 1) // seg_sz + 1
            self._seg_start_tensors[seg_sz] = [
                torch.tensor([k * seg_sz], dtype=torch.long, device=self.device)
                for k in range(max_segs)
            ]
            self._full_valid_len_tensors[seg_sz] = torch.tensor(
                [seg_sz], dtype=torch.long, device=self.device
            )
            if seg_sz == self.prefill_segment_size:
                self._seg_buffers[seg_sz] = {
                    "seg_arange": self.seg_arange,
                    "inter_strict": self._segsum_inter_strict,
                    "inter_incl": self._segsum_inter_incl,
                    "num_chunks": n_ch,
                }
            else:
                ar = torch.arange(seg_sz, dtype=torch.long, device=self.device)
                st = torch.tril(torch.ones(n_ch1, n_ch1, dtype=torch.bool, device=self.device), diagonal=-1)
                inc = torch.tril(torch.ones(n_ch1, n_ch1, dtype=torch.bool, device=self.device), diagonal=0)
                self.register_buffer(f"seg_arange_{seg_sz}", ar, persistent=False)
                self.register_buffer(f"_segsum_inter_strict_{seg_sz}", st, persistent=False)
                self.register_buffer(f"_segsum_inter_incl_{seg_sz}", inc, persistent=False)
                self._seg_buffers[seg_sz] = {
                    "seg_arange": ar,
                    "inter_strict": st,
                    "inter_incl": inc,
                    "num_chunks": n_ch,
                }

        # Precompute -exp(A_log.float()) per mamba layer to avoid recomputing exp every token
        self._mamba_neg_A: dict[int, torch.Tensor] = {}
        for idx, blk in enumerate(model.model.layers):
            if blk.block_type == "linear_attention":
                self._mamba_neg_A[idx] = -torch.exp(blk.mixer.A_log.detach().float())

        self._one_pos = torch.ones(1, dtype=torch.long, device=self.device)
        self._has_tpu_streams = (
            hasattr(torch, "tpu")
            and hasattr(torch.tpu, "Stream")
            and hasattr(torch.tpu, "Event")
        )
        if self._has_tpu_streams:
            self._d2h_stream = torch.tpu.Stream()
            self._comp_evs = [torch.tpu.Event(), torch.tpu.Event()]
            self._d2h_evs = [torch.tpu.Event(), torch.tpu.Event()]
            self._cpu_tok_slots = [
                torch.empty((1, 1), dtype=torch.long),
                torch.empty((1, 1), dtype=torch.long),
            ]

        def _step_greedy_raw(
            token_id: torch.Tensor, cache_pos: torch.Tensor, *states: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            hidden_states, new_states = self._decode_hidden_impl(token_id, cache_pos, states)
            if isinstance(self.model.lm_head, FastVocabParallelLMHead):
                next_tok = self.model.lm_head.forward_greedy_argmax(hidden_states)
            else:
                logits = self.model.lm_head(hidden_states)
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            readback_tok = next_tok.clone()
            next_pos = cache_pos + self._one_pos
            return (next_tok, readback_tok, next_pos, *new_states)

        def _step_logits_raw(
            token_id: torch.Tensor, cache_pos: torch.Tensor, *states: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            logits, new_states = self._decode_logits_impl(token_id, cache_pos, states)
            next_pos = cache_pos + self._one_pos
            return (logits, next_pos, *new_states)

        spmd_dec = None
        if use_spmd_safe and hasattr(torch, "tpu") and hasattr(torch.tpu, "distributed"):
            spmd_dec = getattr(torch.tpu.distributed, "spmd_safe", None)
            if spmd_dec is not None:
                _step_greedy_raw = spmd_dec(_step_greedy_raw)
                _step_logits_raw = spmd_dec(_step_logits_raw)

        if compile_decode:
            self._step_greedy = torch.compile(
                _step_greedy_raw, backend="tpu", dynamic=False, fullgraph=fullgraph
            )
            self._step_logits = torch.compile(
                _step_logits_raw, backend="tpu", dynamic=False, fullgraph=fullgraph
            )
        else:
            self._step_greedy = _step_greedy_raw
            self._step_logits = _step_logits_raw

        def _make_prefill_segment_fn(seg_sz: int):
            def _raw(
                seg_tokens: torch.Tensor,
                seg_start: torch.Tensor,
                valid_len: torch.Tensor,
                *states: torch.Tensor,
            ) -> tuple[torch.Tensor, ...]:
                last_hidden, new_states = self._prefill_segment_impl(
                    seg_tokens, seg_start, valid_len, states, seg_size=seg_sz
                )
                return (last_hidden, *new_states)

            if spmd_dec is not None:
                _raw = spmd_dec(_raw)
            if compile_prefill:
                return torch.compile(_raw, backend="tpu", dynamic=False, fullgraph=fullgraph)
            return _raw

        self._prefill_segments: dict[int, Callable] = {
            seg_sz: _make_prefill_segment_fn(seg_sz) for seg_sz in self.prefill_segment_buckets
        }
        self._prefill_segment = self._prefill_segments[self.prefill_segment_size]

    def _mamba_decode_layer(
        self,
        layer_idx: int,
        mixer: nn.Module,
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        projected = mixer.in_proj(hidden_states)
        gate, x_bc, dt = projected.split(
            [mixer.intermediate_size, mixer.conv_dim, mixer.num_heads], dim=-1
        )
        x_bc_t = x_bc.transpose(1, 2)
        conv_w = mixer.conv1d.weight.squeeze(1)
        if self.conv_state_fp32:
            new_conv = torch.cat([conv_state[:, :, 1:], x_bc_t.float()], dim=-1)
            conv_out = (new_conv * conv_w.float().unsqueeze(0)).sum(dim=-1)
            if mixer.conv1d.bias is not None:
                conv_out = conv_out + mixer.conv1d.bias.float().unsqueeze(0)
            conv_out = F.silu(conv_out).to(hidden_states.dtype)
        else:
            new_conv = torch.cat([conv_state[:, :, 1:], x_bc_t], dim=-1).to(conv_w.dtype)
            conv_out = (new_conv * conv_w.unsqueeze(0)).sum(dim=-1)
            if mixer.conv1d.bias is not None:
                conv_out = conv_out + mixer.conv1d.bias.unsqueeze(0)
            conv_out = F.silu(conv_out).to(hidden_states.dtype)

        x, B, C = conv_out.split(
            [
                mixer.intermediate_size,
                mixer.n_groups * mixer.ssm_state_size,
                mixer.n_groups * mixer.ssm_state_size,
            ],
            dim=-1,
        )
        x = x.view(1, mixer.num_heads, mixer.head_dim)
        B = B.view(1, mixer.n_groups, mixer.ssm_state_size)
        C = C.view(1, mixer.n_groups, mixer.ssm_state_size)

        dt_h = dt[:, 0, :] + mixer.dt_bias.to(dt.dtype).unsqueeze(0)
        dt_h = F.softplus(dt_h)
        dt_4d = dt_h[:, :, None, None]

        A_neg = self._mamba_neg_A[layer_idx]
        dA = torch.exp(dt_4d.float() * A_neg[None, :, None, None])

        heads_per_group = mixer.num_heads // mixer.n_groups
        B_exp = (
            B.unsqueeze(2)
            .expand(1, mixer.n_groups, heads_per_group, mixer.ssm_state_size)
            .reshape(1, mixer.num_heads, 1, mixer.ssm_state_size)
        )
        dB = dt_4d * B_exp
        dBx = dB * x.unsqueeze(-1)

        new_ssm = (ssm_state * dA + dBx).to(ssm_state.dtype)

        C_exp = (
            C.unsqueeze(2)
            .expand(1, mixer.n_groups, heads_per_group, mixer.ssm_state_size)
            .reshape(1, mixer.num_heads, mixer.ssm_state_size)
        )
        ssm_cast = new_ssm.to(C.dtype)
        if self.ssm_readout_fp32:
            # FP32 readout: keep the state FP32 through the C contraction (exact VPU multiply-reduce,
            # no BF16 cast, no MXU pass), then add the D skip in FP32.
            y = (new_ssm.float() * C_exp.float().unsqueeze(2)).sum(dim=-1)
            y = y + x.float() * mixer.D.float()[None, :, None]
        else:
            y = torch.einsum("bhds,bhs->bhd", ssm_cast, C_exp)
            y = y + x * mixer.D[None, :, None]
        y = y.to(hidden_states.dtype).reshape(1, 1, mixer.intermediate_size)

        y = mixer.norm(y, gate)
        return mixer.out_proj(y), new_conv, new_ssm

    def _attn_decode_layer(
        self,
        mixer: nn.Module,
        hidden_states: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_pos: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = mixer.q_proj(hidden_states).view(1, 1, self.num_kv_heads, self.num_kv_groups, self.head_dim)
        q = q.squeeze(1)
        k = mixer.k_proj(hidden_states).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = mixer.v_proj(hidden_states).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)

        safe_cache_pos = cache_pos.clamp(0, self.max_cache_len - 1)
        new_k = k_cache.index_copy(2, safe_cache_pos, k)
        new_v = v_cache.index_copy(2, safe_cache_pos, v)

        scores = torch.einsum("bgqd,bgkd->bgqk", q, new_k) * mixer.scaling
        scores = scores + attn_mask
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        attn_out = torch.einsum("bgqk,bgkd->bgqd", probs, new_v)
        attn_out = attn_out.reshape(1, 1, self.num_q_heads * self.head_dim)
        return mixer.o_proj(attn_out), new_k, new_v

    def _decode_hidden_impl(
        self,
        token_id: torch.Tensor,
        cache_pos: torch.Tensor,
        states: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        na = self.num_attn_layers
        nm = self.num_mamba_layers
        k_in = states[0:na]
        v_in = states[na : 2 * na]
        conv_in = states[2 * na : 2 * na + nm]
        ssm_in = states[2 * na + nm : 2 * na + 2 * nm]

        k_out: list[torch.Tensor] = [None] * na  # type: ignore[list-item]
        v_out: list[torch.Tensor] = [None] * na  # type: ignore[list-item]
        conv_out_list: list[torch.Tensor] = [None] * nm  # type: ignore[list-item]
        ssm_out_list: list[torch.Tensor] = [None] * nm  # type: ignore[list-item]

        hidden_states = self.model.model.embeddings(token_id)

        safe_cache_pos = cache_pos.clamp(0, self.max_cache_len - 1)
        valid = self.pos_arange <= safe_cache_pos
        attn_mask = torch.where(
            valid,
            torch.zeros(1, dtype=hidden_states.dtype, device=hidden_states.device),
            torch.full((1,), -1e9, dtype=hidden_states.dtype, device=hidden_states.device),
        ).view(1, 1, 1, self.max_cache_len)

        for idx, blk in enumerate(self.model.model.layers):
            residual = hidden_states
            normed = blk.norm(hidden_states.to(dtype=blk.norm.weight.dtype))
            btype = blk.block_type
            if btype == "linear_attention":
                slot = self.mamba_layer_to_slot[idx]
                out, nc, ns = self._mamba_decode_layer(
                    idx, blk.mixer, normed, conv_in[slot], ssm_in[slot]
                )
                conv_out_list[slot] = nc
                ssm_out_list[slot] = ns
            elif btype == "full_attention":
                slot = self.attn_layer_to_slot[idx]
                out, nk, nv = self._attn_decode_layer(
                    blk.mixer, normed, k_in[slot], v_in[slot], cache_pos, attn_mask
                )
                k_out[slot] = nk
                v_out[slot] = nv
            else:
                out = blk.mixer(normed)
            hidden_states = residual + out

        hidden_states = self.model.model.norm_f(hidden_states)
        return hidden_states, [*k_out, *v_out, *conv_out_list, *ssm_out_list]

    def _decode_logits_impl(
        self,
        token_id: torch.Tensor,
        cache_pos: torch.Tensor,
        states: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        hidden_states, new_states = self._decode_hidden_impl(token_id, cache_pos, states)
        logits = self.model.lm_head(hidden_states)
        return logits, new_states

    @staticmethod
    def _segment_sum_with_masks(
        x: torch.Tensor, strict_mask: torch.Tensor, incl_mask: torch.Tensor
    ) -> torch.Tensor:
        t_len = x.size(-1)
        x = x.unsqueeze(-1).expand(*x.shape, t_len)
        x = x.masked_fill(~strict_mask, 0.0)
        x_segsum = torch.cumsum(x, dim=-2)
        return x_segsum.masked_fill(~incl_mask, float("-inf"))

    def _mamba_prefill_segment_layer(
        self,
        layer_idx: int,
        mixer: nn.Module,
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        tok_valid: torch.Tensor,
        valid_len: torch.Tensor,
        seg_size: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seg_len = self.prefill_segment_size if seg_size is None else seg_size
        chunk_size = self.mamba_chunk_size
        bufs = self._seg_buffers[seg_len]
        num_chunks = int(bufs["num_chunks"])  # type: ignore[arg-type]
        inter_strict: torch.Tensor = bufs["inter_strict"]  # type: ignore[assignment]
        inter_incl: torch.Tensor = bufs["inter_incl"]  # type: ignore[assignment]
        nh = mixer.num_heads
        hd = mixer.head_dim
        ng = mixer.n_groups
        d_state = mixer.ssm_state_size
        dtype = hidden_states.dtype

        projected = mixer.in_proj(hidden_states)
        gate, x_bc, dt = projected.split(
            [mixer.intermediate_size, mixer.conv_dim, nh], dim=-1
        )

        # Causal depthwise conv1d carrying conv_state across segments; tail-padding state-neutral.
        x_bc_t = x_bc.transpose(1, 2)  # [1, conv_dim, S]
        full_stream = torch.cat([conv_state, x_bc_t.to(conv_state.dtype)], dim=-1)
        gather_idx = valid_len + self.conv_arange
        new_conv = full_stream.index_select(2, gather_idx)

        conv_w = mixer.conv1d.weight
        conv_in = torch.cat(
            [conv_state[:, :, 1:].to(conv_w.dtype), x_bc_t.to(conv_w.dtype)], dim=-1
        )
        conv_out = F.conv1d(
            conv_in,
            weight=conv_w,
            bias=mixer.conv1d.bias,
            padding=0,
            groups=mixer.conv_dim,
        )
        conv_out = F.silu(conv_out).to(dtype).transpose(1, 2)  # [1, S, conv_dim]

        x, B, C = conv_out.split(
            [mixer.intermediate_size, ng * d_state, ng * d_state], dim=-1
        )
        x = x.view(1, seg_len, nh, hd)
        B = B.view(1, seg_len, ng, d_state)
        C = C.view(1, seg_len, ng, d_state)

        # Discretize dt; mask padded positions to dt=0 so dA=exp(0)=1 and dBx=0 (state-neutral).
        dt = dt + mixer.dt_bias.to(dt.dtype)
        dt = F.softplus(dt)
        dt = torch.clamp(dt, min=mixer.time_step_limit[0], max=mixer.time_step_limit[1])
        dt = dt * tok_valid.to(dt.dtype).view(1, seg_len, 1)

        x_f32 = x.float()
        heads_per_group = nh // ng
        B_f32 = (
            B.float()
            .unsqueeze(3)
            .expand(1, seg_len, ng, heads_per_group, d_state)
            .reshape(1, seg_len, nh, d_state)
        )
        C_f32 = (
            C.float()
            .unsqueeze(3)
            .expand(1, seg_len, ng, heads_per_group, d_state)
            .reshape(1, seg_len, nh, d_state)
        )
        D_residual = mixer.D.float()[None, None, :, None] * x_f32

        dt_f32 = dt.float()
        x_dt = x_f32 * dt_f32[..., None]
        A_dt = self._mamba_neg_A[layer_idx][None, None, :] * dt_f32

        # Reshape into [1, num_chunks, chunk_size, ...] (seg_len is an exact multiple of chunk_size).
        x_c = x_dt.view(1, num_chunks, chunk_size, nh, hd)
        B_c = B_f32.view(1, num_chunks, chunk_size, nh, d_state)
        C_c = C_f32.view(1, num_chunks, chunk_size, nh, d_state)
        A_c = A_dt.view(1, num_chunks, chunk_size, nh).permute(0, 3, 1, 2)  # [1, nh, nc, cs]
        A_cumsum = torch.cumsum(A_c, dim=-1)

        # 1. Intra-chunk output (diagonal blocks)
        L = torch.exp(
            self._segment_sum_with_masks(A_c, self._segsum_chunk_strict, self._segsum_chunk_incl)
        )
        G = torch.einsum("bclhn,bcshn->bclsh", C_c, B_c)
        M = G * L.permute(0, 2, 3, 4, 1)
        Y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x_c)

        # 2. Intra-chunk final states
        decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
        B_decay = B_c * decay_states.permute(0, 2, 3, 1)[..., None]
        chunk_states = torch.einsum("bclhn,bclhp->bchpn", B_decay, x_c)

        # 3. Inter-chunk SSM recurrence carrying ssm_state from previous segment
        prev_state = ssm_state[:, None].to(dtype=chunk_states.dtype)
        all_states = torch.cat([prev_state, chunk_states], dim=1)  # [1, nc+1, nh, hd, d_state]
        decay_chunk = torch.exp(
            self._segment_sum_with_masks(
                F.pad(A_cumsum[:, :, :, -1], (1, 0)),
                inter_strict,
                inter_incl,
            )
        ).transpose(1, 3)
        new_states = torch.einsum("bzch,bzhpn->bchpn", decay_chunk, all_states)
        start_states, final_state = new_states[:, :-1], new_states[:, -1]

        # 4. Off-diagonal state -> output conversion
        state_decay_out = torch.exp(A_cumsum)
        C_times_states = torch.einsum("bclhn,bchpn->bclhp", C_c, start_states)
        Y_off = C_times_states * state_decay_out.permute(0, 2, 3, 1)[..., None]

        scan_out = (Y_diag + Y_off).reshape(1, seg_len, nh, hd) + D_residual
        scan_out = scan_out.reshape(1, seg_len, mixer.intermediate_size)
        scan_out = mixer.norm(scan_out, gate)
        out = mixer.out_proj(scan_out.to(dtype))
        return out, new_conv, final_state.to(ssm_state.dtype)

    def _attn_prefill_segment_layer(
        self,
        mixer: nn.Module,
        hidden_states: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        write_positions: torch.Tensor,
        tok_valid: torch.Tensor,
        attn_mask_bool: torch.Tensor,
        seg_size: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seg_len = self.prefill_segment_size if seg_size is None else seg_size
        q = (
            mixer.q_proj(hidden_states)
            .view(1, seg_len, self.num_q_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            mixer.k_proj(hidden_states)
            .view(1, seg_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            mixer.v_proj(hidden_states)
            .view(1, seg_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        # Zero padded K/V before writing so out-of-range tail slots never pollute cache.
        kv_valid = tok_valid.to(k.dtype).view(1, 1, seg_len, 1)
        new_k = k_cache.index_copy(2, write_positions, k * kv_valid)
        new_v = v_cache.index_copy(2, write_positions, v * kv_valid)

        k_exp = (
            new_k.unsqueeze(2)
            .expand(1, self.num_kv_heads, self.num_kv_groups, self.max_cache_len, self.head_dim)
            .reshape(1, self.num_q_heads, self.max_cache_len, self.head_dim)
        )
        v_exp = (
            new_v.unsqueeze(2)
            .expand(1, self.num_kv_heads, self.num_kv_groups, self.max_cache_len, self.head_dim)
            .reshape(1, self.num_q_heads, self.max_cache_len, self.head_dim)
        )
        attn_out = F.scaled_dot_product_attention(
            q,
            k_exp,
            v_exp,
            attn_mask=attn_mask_bool,
            dropout_p=0.0,
            scale=mixer.scaling,
        )
        attn_out = attn_out.transpose(1, 2).reshape(1, seg_len, self.num_q_heads * self.head_dim)
        return mixer.o_proj(attn_out), new_k, new_v

    def _prefill_segment_impl(
        self,
        seg_tokens: torch.Tensor,
        seg_start: torch.Tensor,
        valid_len: torch.Tensor,
        states: tuple[torch.Tensor, ...],
        seg_size: Optional[int] = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        seg_len = self.prefill_segment_size if seg_size is None else seg_size
        seg_arange: torch.Tensor = self._seg_buffers[seg_len]["seg_arange"]  # type: ignore[assignment]
        na = self.num_attn_layers
        nm = self.num_mamba_layers
        k_in = states[0:na]
        v_in = states[na : 2 * na]
        conv_in = states[2 * na : 2 * na + nm]
        ssm_in = states[2 * na + nm : 2 * na + 2 * nm]

        k_out: list[torch.Tensor] = [None] * na  # type: ignore[list-item]
        v_out: list[torch.Tensor] = [None] * na  # type: ignore[list-item]
        conv_out_list: list[torch.Tensor] = [None] * nm  # type: ignore[list-item]
        ssm_out_list: list[torch.Tensor] = [None] * nm  # type: ignore[list-item]

        tok_valid = seg_arange < valid_len  # bool[S]
        is_first_seg = seg_start == 0  # bool[1]
        is_first_conv = is_first_seg.view(1, 1, 1)
        is_first_ssm = is_first_seg.view(1, 1, 1, 1)
        global_q_pos = seg_start + seg_arange  # long[S]
        write_positions = global_q_pos.clamp(0, self.max_cache_len - 1)
        valid_kv = (self.pos_arange.unsqueeze(0) <= global_q_pos.unsqueeze(1)) & (
            self.pos_arange.unsqueeze(0) < (seg_start + valid_len)
        )
        attn_mask_bool = valid_kv.view(1, 1, seg_len, self.max_cache_len)

        hidden_states = self.model.model.embeddings(seg_tokens)
        for idx, blk in enumerate(self.model.model.layers):
            residual = hidden_states
            normed = blk.norm(hidden_states.to(dtype=blk.norm.weight.dtype))
            btype = blk.block_type
            if btype == "linear_attention":
                slot = self.mamba_layer_to_slot[idx]
                c_in = torch.where(is_first_conv, torch.zeros_like(conv_in[slot]), conv_in[slot])
                s_in = torch.where(is_first_ssm, torch.zeros_like(ssm_in[slot]), ssm_in[slot])
                out, nc, ns = self._mamba_prefill_segment_layer(
                    idx, blk.mixer, normed, c_in, s_in, tok_valid, valid_len, seg_size=seg_len
                )
                conv_out_list[slot] = nc
                ssm_out_list[slot] = ns
            elif btype == "full_attention":
                slot = self.attn_layer_to_slot[idx]
                out, nk, nv = self._attn_prefill_segment_layer(
                    blk.mixer, normed, k_in[slot], v_in[slot], write_positions, tok_valid, attn_mask_bool, seg_size=seg_len
                )
                k_out[slot] = nk
                v_out[slot] = nv
            else:
                out = blk.mixer(normed)
            hidden_states = residual + out

        last_idx = (valid_len - 1).clamp(0, seg_len - 1)
        last_hidden = hidden_states.index_select(1, last_idx)
        last_hidden = self.model.model.norm_f(last_hidden)
        return last_hidden, [*k_out, *v_out, *conv_out_list, *ssm_out_list]

    def select_prefill_segment_size(self, seq_len: int) -> int:
        if self.prefill_short_segment_size > 0 and seq_len <= self.prefill_short_segment_size:
            return self.prefill_short_segment_size
        if self.prefill_long_segment_size > 0 and seq_len > self.prefill_segment_size:
            return self.prefill_long_segment_size
        return self.prefill_segment_size

    def prefill_segmented(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Runs segmented compiled prefill with prebuilt segment inputs and in-graph state reset."""
        seq_len = int(input_ids.shape[1])
        if seq_len <= 0 or seq_len >= self.max_cache_len:
            raise ValueError(
                f"Prefill length {seq_len} out of range (0, {self.max_cache_len})"
            )

        seg_size = self.select_prefill_segment_size(seq_len)
        seg_fn = self._prefill_segments[seg_size]
        num_segs = (seq_len + seg_size - 1) // seg_size
        pad_total = num_segs * seg_size - seq_len
        padded_ids = F.pad(input_ids, (0, pad_total), value=0) if pad_total > 0 else input_ids
        seg_starts = self._seg_start_tensors[seg_size]
        full_valid_t = self._full_valid_len_tensors[seg_size]
        tail_valid = seq_len - (num_segs - 1) * seg_size
        tail_valid_t = (
            full_valid_t
            if tail_valid == seg_size
            else torch.tensor([tail_valid], dtype=torch.long, device=self.device)
        )

        # Prebuild all segment inputs before dispatching so segments enqueue back-to-back with no host gaps.
        seg_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for seg_idx in range(num_segs):
            s0 = seg_idx * seg_size
            seg_tok = padded_ids[:, s0 : s0 + seg_size].clone()
            v_t = tail_valid_t if seg_idx == num_segs - 1 else full_valid_t
            seg_inputs.append((seg_tok, seg_starts[seg_idx], v_t))

        states: tuple[torch.Tensor, ...] = (
            *self.k_caches,
            *self.v_caches,
            *self.conv_states,
            *self.ssm_states,
        )
        last_hidden: Optional[torch.Tensor] = None
        for seg_tok, seg_start_t, valid_len_t in seg_inputs:
            seg_out = seg_fn(seg_tok, seg_start_t, valid_len_t, *states)
            last_hidden, states = seg_out[0], seg_out[1:]

        assert last_hidden is not None
        na = self.num_attn_layers
        nm = self.num_mamba_layers
        self.k_caches = list(states[0:na])
        self.v_caches = list(states[na : 2 * na])
        self.conv_states = list(states[2 * na : 2 * na + nm])
        self.ssm_states = list(states[2 * na + nm : 2 * na + 2 * nm])

        logits = self.model.lm_head(last_hidden)
        return logits, seq_len

    def prefill_legacy(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Runs standard HF prefill and copies KV/Mamba states into static decode buffers."""
        seq_len = int(input_ids.shape[1])
        if seq_len >= self.max_cache_len:
            raise ValueError(
                f"Prefill length {seq_len} >= max_cache_len {self.max_cache_len}"
            )
        out = self.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values if hasattr(out, "past_key_values") else out.cache

        for layer_idx, slot in self.attn_layer_to_slot.items():
            layer_cache = cache.layers[layer_idx]
            self.k_caches[slot][:, :, :seq_len, :].copy_(layer_cache.keys)
            self.v_caches[slot][:, :, :seq_len, :].copy_(layer_cache.values)

        for layer_idx, slot in self.mamba_layer_to_slot.items():
            conv_s = cache.get_conv_state(layer_idx, state_idx=0)
            ssm_s = cache.get_recurrent_state(layer_idx, state_idx=0)
            self.conv_states[slot].copy_(conv_s)
            self.ssm_states[slot].copy_(ssm_s)

        return out.logits[:, -1:, :], seq_len

    def prefill(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
        if self.segmented_prefill:
            return self.prefill_segmented(input_ids)
        return self.prefill_legacy(input_ids)

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        eos_token_id: Optional[int] = None,
        ignore_eos: bool = True,
        on_token_callback: Optional[Callable[[int], None]] = None,
    ) -> list[int]:
        """Generates tokens using prefill + compiled static-cache decode with 1-step pipelined readback."""
        if max_new_tokens <= 0:
            return []
        input_len = int(input_ids.shape[1])
        if ignore_eos and (input_len + max_new_tokens - 1 > self.max_cache_len):
            raise ValueError(
                f"input_len ({input_len}) + max_new_tokens ({max_new_tokens}) - 1 exceeds "
                f"max_cache_len ({self.max_cache_len})"
            )

        def _highest_ctx():
            if hasattr(torch, "tpu") and hasattr(torch.tpu, "precision"):
                return torch.tpu.precision(torch.tpu.Precision.HIGHEST)
            return contextlib.nullcontext()

        use_prefill_highest = os.environ.get("NEMOTRON_PREFILL_HIGHEST", "0") == "1"
        use_decode_highest = os.environ.get("NEMOTRON_DECODE_HIGHEST", "0") == "1"
        generated: list[int] = []
        stream_readback = (on_token_callback is not None) or (not ignore_eos)

        with torch.inference_mode():
            prefill_ctx = _highest_ctx() if use_prefill_highest else contextlib.nullcontext()
            with prefill_ctx:
                first_logits, seq_len = self.prefill(input_ids)
                if temperature > 0.0:
                    probs = torch.softmax(first_logits[:, -1, :].float() / temperature, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = first_logits[:, -1, :].argmax(dim=-1, keepdim=True)

            cache_pos = torch.tensor([seq_len], dtype=torch.long, device=self.device)
            states: tuple[torch.Tensor, ...] = (
                *self.k_caches,
                *self.v_caches,
                *self.conv_states,
                *self.ssm_states,
            )
            self.k_caches, self.v_caches, self.conv_states, self.ssm_states = [], [], [], []

            tok_list: list[torch.Tensor] = []
            held_rb: Optional[torch.Tensor] = None
            cur_slot = 0
            has_pending = False
            if stream_readback:
                # Clone onto an independent buffer so launching step 1 cannot donate/alias token 0,
                # and enqueue async D2H onto _d2h_stream gated by _comp_evs[0].
                held_rb = next_token.clone()
                has_pending = True
                if self._has_tpu_streams:
                    self._comp_evs[cur_slot].record()
                    with torch.tpu.stream(self._d2h_stream):
                        self._d2h_stream.wait_event(self._comp_evs[cur_slot])
                        self._cpu_tok_slots[cur_slot].copy_(held_rb, non_blocking=True)
                        self._d2h_evs[cur_slot].record(self._d2h_stream)
            else:
                tok_list.append(next_token)

            decode_ctx = _highest_ctx() if use_decode_highest else contextlib.nullcontext()
            with decode_ctx:
                for step in range(1, max_new_tokens):
                    if seq_len + step - 1 >= self.max_cache_len:
                        break
                    prev_states = states
                    if temperature > 0.0:
                        step_out = self._step_logits(next_token, cache_pos, *states)
                        logits, cache_pos, states = step_out[0], step_out[1], step_out[2:]
                        probs = torch.softmax(logits[:, -1, :].float() / temperature, dim=-1)
                        next_token = torch.multinomial(probs, num_samples=1)
                        next_readback = next_token.clone() if stream_readback else None
                    else:
                        step_out = self._step_greedy(next_token, cache_pos, *states)
                        next_token, next_readback, cache_pos, states = (
                            step_out[0],
                            step_out[1],
                            step_out[2],
                            step_out[3:],
                        )

                    if stream_readback:
                        assert next_readback is not None
                        if self._has_tpu_streams:
                            nxt_slot = 1 - cur_slot
                            self._comp_evs[nxt_slot].record()
                            with torch.tpu.stream(self._d2h_stream):
                                self._d2h_stream.wait_event(self._comp_evs[nxt_slot])
                                self._cpu_tok_slots[nxt_slot].copy_(
                                    next_readback, non_blocking=True
                                )
                                self._d2h_evs[nxt_slot].record(self._d2h_stream)
                            # Synchronize ONLY step (k-1)'s D2H event on _d2h_stream while
                            # default_stream continues executing step k on the TPU.
                            self._d2h_evs[cur_slot].synchronize()
                            tok_val = int(self._cpu_tok_slots[cur_slot].item())
                            held_rb = next_readback
                            cur_slot = nxt_slot
                        else:
                            assert held_rb is not None
                            tok_val = int(held_rb.item())
                            held_rb = next_readback

                        generated.append(tok_val)
                        if on_token_callback is not None:
                            on_token_callback(tok_val)
                        if not ignore_eos and eos_token_id is not None and tok_val == eos_token_id:
                            if self._has_tpu_streams:
                                self._d2h_evs[cur_slot].synchronize()
                            states = prev_states
                            has_pending = False
                            held_rb = None
                            break
                    else:
                        tok_list.append(next_token)

            if stream_readback and has_pending:
                if self._has_tpu_streams:
                    self._d2h_evs[cur_slot].synchronize()
                    tok_val = int(self._cpu_tok_slots[cur_slot].item())
                else:
                    assert held_rb is not None
                    tok_val = int(held_rb.item())
                held_rb = None
                generated.append(tok_val)
                if on_token_callback is not None:
                    on_token_callback(tok_val)

            na = self.num_attn_layers
            nm = self.num_mamba_layers
            self.k_caches = list(states[0:na])
            self.v_caches = list(states[na : 2 * na])
            self.conv_states = list(states[2 * na : 2 * na + nm])
            self.ssm_states = list(states[2 * na + nm : 2 * na + 2 * nm])

            if not stream_readback:
                generated = torch.cat(tok_list, dim=-1)[0].cpu().tolist()

        return generated
