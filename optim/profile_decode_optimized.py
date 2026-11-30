"""Self-contained 4-chip EP optimized decode workload for verification XProf profiling.

Mirrors profile_decode_baseline.py (ISL=1024, OSL=32 greedy decode, batch=1, Precision.HIGHEST),
using NemotronFastDecoder (fullgraph spmd_safe torch.compile, static KV/Mamba-2 caches,
dense-32 zero-gather MoE einsum, 4-tap conv1d update, zero-duplication GQA einsum).
"""

from __future__ import annotations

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

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_tpu  # noqa: F401
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


class FastShardedNemotronHExperts(nn.Module):
    def __init__(self, experts: nn.Module, rank: int, world_size: int, prefill_chunk_size: int = 256):
        super().__init__()
        self.num_experts = int(experts.num_experts)
        self.rank = rank
        self.world_size = world_size
        self.local_num_experts = self.num_experts // world_size
        self.local_start = rank * self.local_num_experts
        self.local_end = self.local_start + self.local_num_experts
        self.prefill_chunk_size = prefill_chunk_size
        self.up_proj = nn.Parameter(
            experts.up_proj.detach()[self.local_start : self.local_end].contiguous().clone(),
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            experts.down_proj.detach()[self.local_start : self.local_end].contiguous().clone(),
            requires_grad=False,
        )
        self.act_fn = experts.act_fn

    def _forward_decode(self, hidden_states, top_k_index, top_k_weights):
        in_local = (top_k_index >= self.local_start) & (top_k_index < self.local_end)
        local_idx = (top_k_index - self.local_start).clamp(0, self.local_num_experts - 1)
        masked_weights = torch.where(in_local, top_k_weights, torch.zeros_like(top_k_weights))
        router_w = torch.zeros(
            (self.local_num_experts,), dtype=top_k_weights.dtype, device=hidden_states.device
        )
        router_w = router_w.scatter_add(0, local_idx[0], masked_weights[0])
        h = self.act_fn(torch.einsum("h,eih->ei", hidden_states[0], self.up_proj))
        out = torch.einsum("ei,ehi->eh", h, self.down_proj)
        return torch.einsum("eh,e->h", out.to(top_k_weights.dtype), router_w).unsqueeze(0)

    def _forward_chunked_dense(self, hidden_states, top_k_index, top_k_weights):
        num_tokens = hidden_states.shape[0]
        chunks = []
        for start in range(0, num_tokens, self.prefill_chunk_size):
            end = min(start + self.prefill_chunk_size, num_tokens)
            x_c, idx_c, w_c = hidden_states[start:end], top_k_index[start:end], top_k_weights[start:end]
            in_local = (idx_c >= self.local_start) & (idx_c < self.local_end)
            local_idx = (idx_c - self.local_start).clamp(0, self.local_num_experts - 1)
            masked_w = torch.where(in_local, w_c, torch.zeros_like(w_c))
            router_w = torch.zeros((x_c.shape[0], self.local_num_experts), dtype=w_c.dtype, device=w_c.device)
            router_w.scatter_add_(1, local_idx, masked_w)
            h = self.act_fn(torch.einsum("ch,eih->eci", x_c, self.up_proj))
            out_e = torch.einsum("eci,ehi->ech", h, self.down_proj)
            chunks.append(torch.einsum("ech,ce->ch", out_e.to(w_c.dtype), router_w))
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.shape[0] == 1:
            local_out = self._forward_decode(hidden_states, top_k_index, top_k_weights)
        else:
            local_out = self._forward_chunked_dense(hidden_states, top_k_index, top_k_weights)
        if self.world_size > 1 and dist.is_initialized():
            dist.all_reduce(local_out, op=dist.ReduceOp.SUM)
        return local_out.to(hidden_states.dtype)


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
        self.register_buffer("pos_arange", torch.arange(max_cache_len, dtype=torch.long, device=self.device), persistent=False)
        self._mamba_neg_A = {
            idx: -torch.exp(blk.mixer.A_log.detach().float())
            for idx, blk in enumerate(model.model.layers)
            if blk.block_type == "linear_attention"
        }

        @torch.tpu.distributed.spmd_safe
        def _step_raw(token_id: torch.Tensor, cache_pos: torch.Tensor) -> torch.Tensor:
            logits = self._decode_logits_impl(token_id, cache_pos)
            return logits[:, -1, :].argmax(dim=-1, keepdim=True)

        self._step_greedy = torch.compile(_step_raw, backend="tpu", dynamic=False, fullgraph=True)

    def _mamba_decode_layer(self, layer_idx, mixer, hidden_states, conv_state, ssm_state):
        projected = mixer.in_proj(hidden_states)
        gate, x_bc, dt = projected.split([mixer.intermediate_size, mixer.conv_dim, mixer.num_heads], dim=-1)
        x_bc_t = x_bc.transpose(1, 2)
        conv_w = mixer.conv1d.weight.squeeze(1)
        new_conv = torch.cat([conv_state[:, :, 1:], x_bc_t], dim=-1).to(conv_w.dtype)
        conv_state.copy_(new_conv)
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
        B_exp = B.unsqueeze(2).expand(1, mixer.n_groups, hpg, mixer.ssm_state_size).reshape(1, mixer.num_heads, 1, mixer.ssm_state_size)
        new_ssm = ssm_state * dA + (dt_4d * B_exp) * x.unsqueeze(-1)
        ssm_state.copy_(new_ssm.to(ssm_state.dtype))
        C_exp = C.unsqueeze(2).expand(1, mixer.n_groups, hpg, mixer.ssm_state_size).reshape(1, mixer.num_heads, mixer.ssm_state_size)
        y = torch.einsum("bhds,bhs->bhd", new_ssm.to(C.dtype), C_exp) + x * mixer.D[None, :, None]
        y = mixer.norm(y.to(hidden_states.dtype).reshape(1, 1, mixer.intermediate_size), gate)
        return mixer.out_proj(y)

    def _attn_decode_layer(self, mixer, hidden_states, k_cache, v_cache, cache_pos, attn_mask):
        q = mixer.q_proj(hidden_states).view(1, 1, self.num_kv_heads, self.num_kv_groups, self.head_dim).squeeze(1)
        k = mixer.k_proj(hidden_states).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = mixer.v_proj(hidden_states).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        k_cache.index_copy_(2, cache_pos, k)
        v_cache.index_copy_(2, cache_pos, v)
        scores = torch.einsum("bgqd,bgkd->bgqk", q, k_cache) * mixer.scaling + attn_mask
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        attn_out = torch.einsum("bgqk,bgkd->bgqd", probs, v_cache).reshape(1, 1, self.num_q_heads * self.head_dim)
        return mixer.o_proj(attn_out)

    def _decode_logits_impl(self, token_id, cache_pos):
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
                out = self._mamba_decode_layer(idx, blk.mixer, normed, self.conv_states[slot], self.ssm_states[slot])
            elif blk.block_type == "full_attention":
                slot = self.attn_layer_to_slot[idx]
                out = self._attn_decode_layer(blk.mixer, normed, self.k_caches[slot], self.v_caches[slot], cache_pos, attn_mask)
            else:
                out = blk.mixer(normed)
            hidden_states = residual + out
        return self.model.lm_head(self.model.model.norm_f(hidden_states))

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
        first_logits, seq_len = self.prefill(input_ids)
        next_token = first_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cache_pos = torch.tensor([seq_len], dtype=torch.long, device=self.device)
        one = torch.ones(1, dtype=torch.long, device=self.device)
        toks = [next_token]
        for _ in range(31):
            next_token = self._step_greedy(next_token, cache_pos)
            cache_pos = cache_pos + one
            toks.append(next_token)
        return torch.cat(toks, dim=-1)


def main() -> None:
    dist.init_process_group(backend="tpu_dist")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = torch.device("tpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    for module in model.modules():
        experts = getattr(module, "experts", None)
        if experts is not None and hasattr(experts, "up_proj") and not isinstance(experts, FastShardedNemotronHExperts):
            module.experts = FastShardedNemotronHExperts(experts, rank=rank, world_size=world_size)
            del experts
    gc.collect()
    model.to(device)
    decoder = NemotronFastDecoder(model, max_cache_len=2048)

    prompt_text = "Explain how hybrid Mamba-2 and MoE architectures work on TPUs. " * 120
    ids = tokenizer(prompt_text, return_tensors=None)["input_ids"][:1024]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.inference_mode(), torch.tpu.precision(torch.tpu.Precision.HIGHEST):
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
            f"[rank 0] Optimized ISL=1024 OSL=32 elapsed={elapsed*1000:.2f} ms, out_len={out.shape[1]}",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
