"""Self-contained 4-chip TP-in-experts (and A/B EP) Pallas MoE decode workload for XProf verification.

Mirrors profile_decode_pallas.py (ISL=1024, OSL=32 greedy decode, batch=1, Precision.HIGHEST),
using NemotronFastDecoder + TP-in-experts MoE (all 128 experts/rank, I sharded 4-way 480->512,
k02/iter5 Pallas MoE custom-call, partial sums into distributed_all_reduce). Pass --moe-mode ep
or NEMOTRON_MOE_MODE=ep for the EP A/B path.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _maybe_reexec_torchrun() -> None:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return
    py = sys.executable
    out = subprocess.check_output([py, "-m", "torch.tpu.distributed"], text=True)
    env = os.environ.copy()
    for line in out.splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    world_size = env.get("WORLD_SIZE", "4")
    torchrun = str(Path(py).parent / "torchrun")
    cmd = [torchrun, f"--nproc_per_node={world_size}", __file__, *sys.argv[1:]]
    os.execvpe(torchrun, cmd, env)


_maybe_reexec_torchrun()

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_tpu  # noqa: F401
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"

# --- TP-in-Experts Pallas MoE Decode Kernel (k02/iter5: E=128, K=6 always active, I=512, H=2688) ---
TP_TILE_H = 128
TP_MXU_PIPE_WINDOW = 4
TP_DOWN_PIPE_WINDOW = 4
TP_DOWN_TAIL_TILES = 7
TP_DOWN_TAIL_H = TP_DOWN_TAIL_TILES * TP_TILE_H


def _tp_start_full_expert_dmas(
    up_hbm_ref, down_hbm_ref, up_vmem_scratch, down_vmem_scratch, up_sem, down_sem, expert_idx, slot
):
    pltpu.make_async_copy(
        src_ref=up_hbm_ref.at[pl.ds(expert_idx, 1)],
        dst_ref=up_vmem_scratch.at[pl.ds(slot, 1)],
        sem=up_sem.at[slot],
    ).start()
    pltpu.make_async_copy(
        src_ref=down_hbm_ref.at[pl.ds(expert_idx, 1)],
        dst_ref=down_vmem_scratch.at[pl.ds(slot, 1)],
        sem=down_sem.at[slot],
    ).start()


def _tp_start_split_last_expert_dmas(
    up_hbm_ref,
    down_hbm_ref,
    up_vmem_scratch,
    down_vmem_scratch,
    up_sem,
    down_sem,
    down_tail_sem,
    expert_idx,
    slot,
    down_head_h: int,
):
    pltpu.make_async_copy(
        src_ref=up_hbm_ref.at[pl.ds(expert_idx, 1)],
        dst_ref=up_vmem_scratch.at[pl.ds(slot, 1)],
        sem=up_sem.at[slot],
    ).start()
    pltpu.make_async_copy(
        src_ref=down_hbm_ref.at[pl.ds(expert_idx, 1), pl.ds(0, down_head_h), :],
        dst_ref=down_vmem_scratch.at[pl.ds(slot, 1), pl.ds(0, down_head_h), :],
        sem=down_sem.at[slot],
    ).start()
    pltpu.make_async_copy(
        src_ref=down_hbm_ref.at[pl.ds(expert_idx, 1), pl.ds(down_head_h, TP_DOWN_TAIL_H), :],
        dst_ref=down_vmem_scratch.at[pl.ds(slot, 1), pl.ds(down_head_h, TP_DOWN_TAIL_H), :],
        sem=down_tail_sem,
    ).start()


def kernel_tp(
    x_vmem_ref,
    up_hbm_ref,
    down_hbm_ref,
    idx_smem_ref,
    weights_smem_ref,
    out_vmem_ref,
    up_vmem_scratch,
    down_vmem_scratch,
    dma_sems,
):
    k_i = pl.program_id(0)
    _, H = out_vmem_ref.shape
    nk = idx_smem_ref.shape[0]
    nh = H // TP_TILE_H
    down_head_tiles = nh - TP_DOWN_TAIL_TILES
    down_head_h = down_head_tiles * TP_TILE_H

    up_sem = dma_sems.at[0]
    down_sem = dma_sems.at[1]
    down_tail_sem = dma_sems.at[2, 0]
    cur_slot = jax.lax.rem(k_i, 2)
    nxt_slot = 1 - cur_slot

    @pl.when(k_i == 0)
    def _():
        e0 = idx_smem_ref[0]
        e1 = idx_smem_ref[1]
        _tp_start_full_expert_dmas(
            up_hbm_ref, down_hbm_ref, up_vmem_scratch, down_vmem_scratch, up_sem, down_sem, e0, 0
        )
        _tp_start_full_expert_dmas(
            up_hbm_ref, down_hbm_ref, up_vmem_scratch, down_vmem_scratch, up_sem, down_sem, e1, 1
        )
        out_vmem_ref[...] = jnp.zeros((1, H), dtype=jnp.float32)

    @pl.when((k_i > 0) & (k_i < nk - 2))
    def _():
        e_nxt = idx_smem_ref[k_i + 1]
        _tp_start_full_expert_dmas(
            up_hbm_ref, down_hbm_ref, up_vmem_scratch, down_vmem_scratch, up_sem, down_sem, e_nxt, nxt_slot
        )

    @pl.when(k_i == nk - 2)
    def _():
        e_last = idx_smem_ref[k_i + 1]
        _tp_start_split_last_expert_dmas(
            up_hbm_ref,
            down_hbm_ref,
            up_vmem_scratch,
            down_vmem_scratch,
            up_sem,
            down_sem,
            down_tail_sem,
            e_last,
            nxt_slot,
            down_head_h,
        )

    e_up = idx_smem_ref[k_i]
    pltpu.make_async_copy(
        src_ref=up_hbm_ref.at[pl.ds(e_up, 1)],
        dst_ref=up_vmem_scratch.at[pl.ds(cur_slot, 1)],
        sem=up_sem.at[cur_slot],
    ).wait()

    def _up_tile_dot(h_off: int):
        x_tile = x_vmem_ref[:, pl.ds(h_off, TP_TILE_H)]
        w_up_tile = up_vmem_scratch[cur_slot, :, pl.ds(h_off, TP_TILE_H)]
        return jax.lax.dot_general(
            x_tile,
            w_up_tile,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=jax.lax.Precision.DEFAULT,
        )

    up_window = []
    for u in range(TP_MXU_PIPE_WINDOW):
        up_window.append(_up_tile_dot(u * TP_TILE_H))
    acc_up = None
    for u in range(TP_MXU_PIPE_WINDOW, nh):
        u_ready = up_window.pop(0)
        acc_up = u_ready if acc_up is None else (acc_up + u_ready)
        up_window.append(_up_tile_dot(u * TP_TILE_H))
    for u_partial in up_window:
        acc_up = u_partial if acc_up is None else (acc_up + u_partial)

    h_act = jnp.square(jax.nn.relu(acc_up)).astype(jnp.bfloat16)

    e_down = idx_smem_ref[k_i]

    @pl.when(k_i < nk - 1)
    def _():
        pltpu.make_async_copy(
            src_ref=down_hbm_ref.at[pl.ds(e_down, 1)],
            dst_ref=down_vmem_scratch.at[pl.ds(cur_slot, 1)],
            sem=down_sem.at[cur_slot],
        ).wait()

    @pl.when(k_i == nk - 1)
    def _():
        pltpu.make_async_copy(
            src_ref=down_hbm_ref.at[pl.ds(e_down, 1), pl.ds(0, down_head_h), :],
            dst_ref=down_vmem_scratch.at[pl.ds(cur_slot, 1), pl.ds(0, down_head_h), :],
            sem=down_sem.at[cur_slot],
        ).wait()

    w_cur = weights_smem_ref[k_i]

    def _down_tile_dot(h_off: int):
        w_down_tile = down_vmem_scratch[cur_slot, pl.ds(h_off, TP_TILE_H), :]
        return jax.lax.dot_general(
            h_act,
            w_down_tile,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=jax.lax.Precision.DEFAULT,
        )

    def _accum_down_tile(h_off: int, y_ready):
        out_prev = out_vmem_ref[:, pl.ds(h_off, TP_TILE_H)]
        out_vmem_ref[:, pl.ds(h_off, TP_TILE_H)] = out_prev + w_cur * y_ready

    def _run_down_window(start_tile: int, num_tiles: int):
        down_window = []
        for u in range(TP_DOWN_PIPE_WINDOW):
            down_window.append(_down_tile_dot((start_tile + u) * TP_TILE_H))
        for u in range(TP_DOWN_PIPE_WINDOW, num_tiles):
            y_ready = down_window.pop(0)
            _accum_down_tile((start_tile + u - TP_DOWN_PIPE_WINDOW) * TP_TILE_H, y_ready)
            down_window.append(_down_tile_dot((start_tile + u) * TP_TILE_H))
        drain_start = start_tile + num_tiles - TP_DOWN_PIPE_WINDOW
        for rem_idx, y_ready in enumerate(down_window):
            _accum_down_tile((drain_start + rem_idx) * TP_TILE_H, y_ready)

    _run_down_window(0, down_head_tiles)

    @pl.when(k_i == nk - 1)
    def _():
        e_tail = idx_smem_ref[k_i]
        pltpu.make_async_copy(
            src_ref=down_hbm_ref.at[pl.ds(e_tail, 1), pl.ds(down_head_h, TP_DOWN_TAIL_H), :],
            dst_ref=down_vmem_scratch.at[pl.ds(cur_slot, 1), pl.ds(down_head_h, TP_DOWN_TAIL_H), :],
            sem=down_tail_sem,
        ).wait()

    _run_down_window(down_head_tiles, TP_DOWN_TAIL_TILES)


def computation_tp(
    hidden_states: jax.Array,
    up_proj: jax.Array,
    down_proj: jax.Array,
    top_k_idx: jax.Array,
    top_k_weights: jax.Array,
) -> jax.Array:
    _, H = hidden_states.shape
    _, I, _ = up_proj.shape
    (K,) = top_k_idx.shape
    info = pltpu.get_tpu_info()
    vmem_limit = min(info.vmem_capacity_bytes, 32 * 1024 * 1024)
    return pl.pallas_call(
        kernel_tp,
        out_shape=jax.ShapeDtypeStruct((1, H), jnp.float32),
        grid=(K,),
        in_specs=[
            pl.BlockSpec((1, H), lambda k_i: (0, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((1, H), lambda k_i: (0, 0)),
        scratch_shapes=[
            pltpu.VMEM((2, I, H), jnp.bfloat16),
            pltpu.VMEM((2, H, I), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((3, 2)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit,
        ),
    )(hidden_states, up_proj, down_proj, top_k_idx, top_k_weights)


_PALLAS_TP_OP = None


def get_pallas_tp_op():
    global _PALLAS_TP_OP
    if _PALLAS_TP_OP is None:
        _PALLAS_TP_OP = torch.tpu.pallas.jax_op(
            "pallas::nemotron_tp_sparse_moe_decode", computation_tp
        )
    return _PALLAS_TP_OP


class FastShardedNemotronHExperts(nn.Module):
    def __init__(self, experts: nn.Module, rank: int, world_size: int, prefill_chunk_size: int = 256):
        super().__init__()
        self.num_experts = int(experts.num_experts)
        self.rank = rank
        self.world_size = world_size
        self.prefill_chunk_size = prefill_chunk_size
        self._pallas_op = get_pallas_tp_op()

        inter_full = int(experts.up_proj.shape[1])
        inter_aligned = ((inter_full + 127) // 128) * 128
        tp_inter_unpadded = inter_aligned // world_size  # 480
        tp_inter_padded = ((tp_inter_unpadded + 127) // 128) * 128  # 512

        i_start = rank * tp_inter_unpadded
        i_end = min(i_start + tp_inter_unpadded, inter_full)
        up_s = experts.up_proj.detach()[:, i_start:i_end, :].contiguous().clone()
        down_s = experts.down_proj.detach()[:, :, i_start:i_end].contiguous().clone()
        pad_i = tp_inter_padded - up_s.shape[1]
        if pad_i > 0:
            up_s = F.pad(up_s, (0, 0, 0, pad_i)).contiguous()
            down_s = F.pad(down_s, (0, pad_i)).contiguous()
        self.up_proj = nn.Parameter(up_s, requires_grad=False)
        self.down_proj = nn.Parameter(down_s, requires_grad=False)
        self.act_fn = experts.act_fn

    def _forward_decode(self, hidden_states, top_k_index, top_k_weights):
        return self._pallas_op(
            hidden_states,
            self.up_proj,
            self.down_proj,
            top_k_index.to(torch.int32).reshape(-1),
            top_k_weights.to(torch.float32).reshape(-1),
        )

    def _forward_chunked_dense(self, hidden_states, top_k_index, top_k_weights):
        num_tokens = hidden_states.shape[0]
        chunks = []
        for start in range(0, num_tokens, self.prefill_chunk_size):
            end = min(start + self.prefill_chunk_size, num_tokens)
            x_c, idx_c, w_c = hidden_states[start:end], top_k_index[start:end], top_k_weights[start:end]
            router_w = torch.zeros((x_c.shape[0], self.num_experts), dtype=w_c.dtype, device=w_c.device)
            router_w.scatter_add_(1, idx_c, w_c)
            h = self.act_fn(torch.einsum("ch,eih->eci", x_c, self.up_proj))
            out_e = torch.einsum("eci,ehi->ech", h, self.down_proj)
            chunks.append(torch.einsum("ech,ce->ch", out_e.to(w_c.dtype), router_w))
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.shape[0] == 1:
            return self._forward_decode(hidden_states, top_k_index, top_k_weights)
        return self._forward_chunked_dense(hidden_states, top_k_index, top_k_weights)


class FastTPSharedExpertsMLP(nn.Module):
    def __init__(self, mlp: nn.Module, rank: int, world_size: int):
        super().__init__()
        up_w = mlp.up_proj.weight.detach()
        down_w = mlp.down_proj.weight.detach()
        inter_full, h_dim = int(up_w.shape[0]), int(up_w.shape[1])
        inter_aligned = ((inter_full + 127) // 128) * 128
        shard_unpadded = inter_aligned // world_size
        shard_padded = ((shard_unpadded + 127) // 128) * 128
        i_start = rank * shard_unpadded
        i_end = min(i_start + shard_unpadded, inter_full)
        up_s = up_w[i_start:i_end, :].contiguous().clone()
        down_s = down_w[:, i_start:i_end].contiguous().clone()
        pad_i = shard_padded - up_s.shape[0]
        if pad_i > 0:
            up_s = F.pad(up_s, (0, 0, 0, pad_i)).contiguous()
            down_s = F.pad(down_s, (0, pad_i)).contiguous()
        self.up_proj = nn.Linear(h_dim, shard_padded, bias=False, dtype=up_w.dtype)
        self.down_proj = nn.Linear(shard_padded, h_dim, bias=False, dtype=down_w.dtype)
        self.up_proj.weight = nn.Parameter(up_s, requires_grad=False)
        self.down_proj.weight = nn.Parameter(down_s, requires_grad=False)
        self.act_fn = mlp.act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.up_proj(x)))


class FastTPNemotronHMoE(nn.Module):
    def __init__(self, moe_block: nn.Module, rank: int, world_size: int):
        super().__init__()
        self.world_size = world_size
        self.gate = moe_block.gate
        self.fc1_latent_proj = moe_block.fc1_latent_proj
        self.fc2_latent_proj = moe_block.fc2_latent_proj
        self.experts = FastShardedNemotronHExperts(moe_block.experts, rank=rank, world_size=world_size)
        self.shared_experts = FastTPSharedExpertsMLP(moe_block.shared_experts, rank=rank, world_size=world_size)

    def _route_exact_fp32(self, hidden_states: torch.Tensor):
        gate = self.gate
        x_f32 = hidden_states.view(-1, gate.hidden_dim).to(torch.float32)
        w_f32 = gate.weight.to(torch.float32)
        if x_f32.shape[0] == 1:
            router_logits = (x_f32 * w_f32).sum(dim=-1).unsqueeze(0)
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
        return topk_weights, topk_indices

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        topk_weights, topk_indices = self._route_exact_fp32(hidden_states)
        flat_x = hidden_states.view(-1, hidden_states.shape[-1])
        routed_x = self.fc1_latent_proj(flat_x)
        routed_partial = self.experts(routed_x, topk_indices, topk_weights)
        routed_partial = self.fc2_latent_proj(routed_partial)
        shared_partial = self.shared_experts(flat_x).to(torch.float32)
        total_partial = routed_partial + shared_partial
        if self.world_size > 1 and dist.is_initialized():
            dist.all_reduce(total_partial, op=dist.ReduceOp.SUM)
        return total_partial.to(hidden_states.dtype).view(*orig_shape)


class NemotronFastDecoder(nn.Module):
    def __init__(self, model: nn.Module, max_cache_len: int = 2048):
        super().__init__()
        self.model = model
        self.config = model.config
        self.max_cache_len = max_cache_len
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.attn_layer_to_slot = {}
        self.mamba_layer_to_slot = {}
        for idx, blk in enumerate(model.model.layers):
            if blk.block_type == "full_attention":
                self.attn_layer_to_slot[idx] = len(self.attn_layer_to_slot)
            elif blk.block_type == "linear_attention":
                self.mamba_layer_to_slot[idx] = len(self.mamba_layer_to_slot)
        self.num_kv_heads = self.config.num_key_value_heads
        self.num_q_heads = self.config.num_attention_heads
        self.num_kv_groups = self.num_q_heads // self.num_kv_heads
        self.head_dim = self.config.head_dim
        first_mamba = next(blk.mixer for blk in model.model.layers if blk.block_type == "linear_attention")
        self.k_caches = [
            torch.zeros((1, self.num_kv_heads, max_cache_len, self.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(len(self.attn_layer_to_slot))
        ]
        self.v_caches = [
            torch.zeros((1, self.num_kv_heads, max_cache_len, self.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(len(self.attn_layer_to_slot))
        ]
        self.conv_states = [
            torch.zeros((1, first_mamba.conv_dim, first_mamba.conv_kernel_size), dtype=self.dtype, device=self.device)
            for _ in range(len(self.mamba_layer_to_slot))
        ]
        self.ssm_states = [
            torch.zeros(
                (1, first_mamba.num_heads, first_mamba.head_dim, first_mamba.ssm_state_size),
                dtype=torch.float32,
                device=self.device,
            )
            for _ in range(len(self.mamba_layer_to_slot))
        ]
        self.register_buffer(
            "pos_arange", torch.arange(max_cache_len, dtype=torch.long, device=self.device), persistent=False
        )
        self._mamba_neg_A = {
            idx: -torch.exp(blk.mixer.A_log.detach().float())
            for idx, blk in enumerate(model.model.layers)
            if blk.block_type == "linear_attention"
        }

        self.num_attn_layers = len(self.attn_layer_to_slot)
        self.num_mamba_layers = len(self.mamba_layer_to_slot)
        self._one_pos = torch.ones(1, dtype=torch.long, device=self.device)

        @torch.tpu.distributed.spmd_safe
        def _step_raw(token_id: torch.Tensor, cache_pos: torch.Tensor, *states: torch.Tensor):
            logits, new_states = self._decode_logits_impl(token_id, cache_pos, states)
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            next_pos = cache_pos + self._one_pos
            return (next_tok, next_pos, *new_states)

        self._step_greedy = torch.compile(_step_raw, backend="tpu", dynamic=False, fullgraph=True)

    def _mamba_decode_layer(self, layer_idx, mixer, hidden_states, conv_state, ssm_state):
        projected = mixer.in_proj(hidden_states)
        gate, x_bc, dt = projected.split([mixer.intermediate_size, mixer.conv_dim, mixer.num_heads], dim=-1)
        x_bc_t = x_bc.transpose(1, 2)
        conv_w = mixer.conv1d.weight.squeeze(1)
        new_conv = torch.cat([conv_state[:, :, 1:], x_bc_t], dim=-1).to(conv_w.dtype)
        conv_out = (new_conv * conv_w.unsqueeze(0)).sum(dim=-1)
        if mixer.conv1d.bias is not None:
            conv_out = conv_out + mixer.conv1d.bias.unsqueeze(0)
        conv_out = F.silu(conv_out).to(hidden_states.dtype)
        x, B, C = conv_out.split(
            [mixer.intermediate_size, mixer.n_groups * mixer.ssm_state_size, mixer.n_groups * mixer.ssm_state_size],
            dim=-1,
        )
        x = x.view(1, mixer.num_heads, mixer.head_dim)
        B = B.view(1, mixer.n_groups, mixer.ssm_state_size)
        C = C.view(1, mixer.n_groups, mixer.ssm_state_size)
        dt_h = F.softplus(dt[:, 0, :] + mixer.dt_bias.to(dt.dtype).unsqueeze(0))
        dt_4d = dt_h[:, :, None, None]
        dA = torch.exp(dt_4d.float() * self._mamba_neg_A[layer_idx][None, :, None, None])
        hpg = mixer.num_heads // mixer.n_groups
        B_exp = B.unsqueeze(2).expand(1, mixer.n_groups, hpg, mixer.ssm_state_size).reshape(
            1, mixer.num_heads, 1, mixer.ssm_state_size
        )
        new_ssm = (ssm_state * dA + (dt_4d * B_exp) * x.unsqueeze(-1)).to(ssm_state.dtype)
        C_exp = C.unsqueeze(2).expand(1, mixer.n_groups, hpg, mixer.ssm_state_size).reshape(
            1, mixer.num_heads, mixer.ssm_state_size
        )
        y = torch.einsum("bhds,bhs->bhd", new_ssm.to(C.dtype), C_exp) + x * mixer.D[None, :, None]
        y = mixer.norm(y.to(hidden_states.dtype).reshape(1, 1, mixer.intermediate_size), gate)
        return mixer.out_proj(y), new_conv, new_ssm

    def _attn_decode_layer(self, mixer, hidden_states, k_cache, v_cache, cache_pos, attn_mask):
        q = mixer.q_proj(hidden_states).view(1, 1, self.num_kv_heads, self.num_kv_groups, self.head_dim).squeeze(1)
        k = mixer.k_proj(hidden_states).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = mixer.v_proj(hidden_states).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        new_k = k_cache.index_copy(2, cache_pos, k)
        new_v = v_cache.index_copy(2, cache_pos, v)
        scores = torch.einsum("bgqd,bgkd->bgqk", q, new_k) * mixer.scaling + attn_mask
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        attn_out = torch.einsum("bgqk,bgkd->bgqd", probs, new_v).reshape(1, 1, self.num_q_heads * self.head_dim)
        return mixer.o_proj(attn_out), new_k, new_v

    def _decode_logits_impl(self, token_id, cache_pos, states):
        na = self.num_attn_layers
        nm = self.num_mamba_layers
        k_in = states[0:na]
        v_in = states[na : 2 * na]
        conv_in = states[2 * na : 2 * na + nm]
        ssm_in = states[2 * na + nm : 2 * na + 2 * nm]
        k_out = [None] * na
        v_out = [None] * na
        conv_out = [None] * nm
        ssm_out = [None] * nm

        hidden_states = self.model.model.embeddings(token_id)
        valid = self.pos_arange <= cache_pos
        attn_mask = torch.where(
            valid,
            torch.zeros(1, dtype=hidden_states.dtype, device=hidden_states.device),
            torch.full((1,), -1e9, dtype=hidden_states.dtype, device=hidden_states.device),
        ).view(1, 1, 1, self.max_cache_len)
        for idx, blk in enumerate(self.model.model.layers):
            residual = hidden_states
            normed = blk.norm(hidden_states.to(dtype=blk.norm.weight.dtype))
            if blk.block_type == "linear_attention":
                slot = self.mamba_layer_to_slot[idx]
                out, nc, ns = self._mamba_decode_layer(
                    idx, blk.mixer, normed, conv_in[slot], ssm_in[slot]
                )
                conv_out[slot] = nc
                ssm_out[slot] = ns
            elif blk.block_type == "full_attention":
                slot = self.attn_layer_to_slot[idx]
                out, nk, nv = self._attn_decode_layer(
                    blk.mixer, normed, k_in[slot], v_in[slot], cache_pos, attn_mask
                )
                k_out[slot] = nk
                v_out[slot] = nv
            else:
                out = blk.mixer(normed)
            hidden_states = residual + out
        return self.model.lm_head(self.model.model.norm_f(hidden_states)), [*k_out, *v_out, *conv_out, *ssm_out]

    def prefill(self, input_ids):
        seq_len = int(input_ids.shape[1])
        out = self.model(input_ids=input_ids, use_cache=True)
        cache = out.past_key_values if hasattr(out, "past_key_values") else out.cache
        for layer_idx, slot in self.attn_layer_to_slot.items():
            lc = cache.layers[layer_idx]
            self.k_caches[slot][:, :, :seq_len, :].copy_(lc.keys)
            self.v_caches[slot][:, :, :seq_len, :].copy_(lc.values)
        for layer_idx, slot in self.mamba_layer_to_slot.items():
            self.conv_states[slot].copy_(cache.get_conv_state(layer_idx, state_idx=0))
            self.ssm_states[slot].copy_(cache.get_recurrent_state(layer_idx, state_idx=0))
        return out.logits[:, -1:, :], seq_len

    def generate_32(self, input_ids):
        with torch.tpu.precision(torch.tpu.Precision.HIGHEST):
            first_logits, seq_len = self.prefill(input_ids)
            next_token = first_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cache_pos = torch.tensor([seq_len], dtype=torch.long, device=self.device)
        states = (*self.k_caches, *self.v_caches, *self.conv_states, *self.ssm_states)
        self.k_caches, self.v_caches, self.conv_states, self.ssm_states = [], [], [], []
        toks = [next_token]
        use_decode_highest = os.environ.get("NEMOTRON_DECODE_HIGHEST", "0") == "1"
        ctx = torch.tpu.precision(torch.tpu.Precision.HIGHEST) if use_decode_highest else contextlib.nullcontext()
        with ctx:
            for _ in range(31):
                step_out = self._step_greedy(next_token, cache_pos, *states)
                next_token, cache_pos, states = step_out[0], step_out[1], step_out[2:]
                toks.append(next_token)
        na = self.num_attn_layers
        nm = self.num_mamba_layers
        self.k_caches = list(states[0:na])
        self.v_caches = list(states[na : 2 * na])
        self.conv_states = list(states[2 * na : 2 * na + nm])
        self.ssm_states = list(states[2 * na + nm : 2 * na + 2 * nm])
        return torch.cat(toks, dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--moe-mode", choices=["tp"], default="tp")
    parser.parse_args()

    dist.init_process_group(backend="tpu_dist")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = torch.device("tpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    for blk in model.model.layers:
        mixer = getattr(blk, "mixer", None)
        if mixer is not None and hasattr(mixer, "experts") and not isinstance(mixer, FastTPNemotronHMoE):
            blk.mixer = FastTPNemotronHMoE(mixer, rank=rank, world_size=world_size)
            del mixer
    gc.collect()
    model.to(device)
    decoder = NemotronFastDecoder(model, max_cache_len=2048)

    prompt_text = "Explain how hybrid Mamba-2 and MoE architectures work on TPUs. " * 120
    ids = tokenizer(prompt_text, return_tensors=None)["input_ids"][:1024]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.inference_mode():
        # Warmup (includes 1-time fullgraph compile)
        _ = decoder.generate_32(input_ids)
        torch.accelerator.synchronize()

        # Measured / profiled run: ISL=1024 prefill + 32 compiled decode steps
        t0 = time.perf_counter()
        out = decoder.generate_32(input_ids)
        torch.accelerator.synchronize()
        elapsed = time.perf_counter() - t0

    if rank == 0:
        print(
            f"[rank 0] TP-in-experts Pallas ISL=1024 OSL=32 elapsed={elapsed*1000:.2f} ms, out_len={out.shape[1]}",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
