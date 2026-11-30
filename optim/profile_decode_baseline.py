"""Self-contained 4-chip EP decode workload matching Phase 4 baseline for XProf profiling.

Mirrors fastapi_server.py + nemotron_ep.py:
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (BF16, 4x v6e EP)
- Precision: torch.tpu.Precision.HIGHEST
- Workload: ISL=1024 prefill + OSL=32 greedy decode (batch=1, ignore_eos=True)
- Auto-launches under torchrun --nproc_per_node=4 if invoked directly.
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
import torch_tpu  # noqa: F401
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


class ShardedNemotronHExperts(nn.Module):
    """Expert-parallel replacement for transformers' NemotronHExperts (Phase 4 baseline)."""

    def __init__(
        self,
        experts: nn.Module,
        rank: int,
        world_size: int,
        prefill_chunk_size: int = 256,
    ):
        super().__init__()
        self.num_experts = int(experts.num_experts)
        if self.num_experts % world_size != 0:
            raise ValueError(
                f"num_experts={self.num_experts} not divisible by world_size={world_size}"
            )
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

    def _forward_gather(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        in_local = (top_k_index >= self.local_start) & (top_k_index < self.local_end)
        local_idx = (top_k_index - self.local_start).clamp(0, self.local_num_experts - 1)
        masked_weights = torch.where(
            in_local, top_k_weights, torch.zeros_like(top_k_weights)
        )

        w_up = self.up_proj[local_idx]
        h = torch.einsum("th,tkih->tki", hidden_states, w_up)
        h = self.act_fn(h)
        w_down = self.down_proj[local_idx]
        out = torch.einsum("tki,tkhi->tkh", h, w_down)

        local_out = (out.to(top_k_weights.dtype) * masked_weights.unsqueeze(-1)).sum(dim=1)
        return local_out

    def _forward_chunked_dense(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        chunks = []
        for start in range(0, num_tokens, self.prefill_chunk_size):
            end = min(start + self.prefill_chunk_size, num_tokens)
            x_c = hidden_states[start:end]
            idx_c = top_k_index[start:end]
            w_c = top_k_weights[start:end]

            in_local = (idx_c >= self.local_start) & (idx_c < self.local_end)
            local_idx = (idx_c - self.local_start).clamp(0, self.local_num_experts - 1)
            masked_w = torch.where(in_local, w_c, torch.zeros_like(w_c))

            router_w = torch.zeros(
                (x_c.shape[0], self.local_num_experts),
                dtype=w_c.dtype,
                device=w_c.device,
            )
            router_w.scatter_add_(1, local_idx, masked_w)

            h = torch.einsum("ch,eih->eci", x_c, self.up_proj)
            h = self.act_fn(h)
            out_e = torch.einsum("eci,ehi->ech", h, self.down_proj)
            chunk_out = torch.einsum("ech,ce->ch", out_e.to(w_c.dtype), router_w)
            chunks.append(chunk_out)

        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.shape[0] <= 8:
            local_out = self._forward_gather(hidden_states, top_k_index, top_k_weights)
        else:
            local_out = self._forward_chunked_dense(hidden_states, top_k_index, top_k_weights)

        if self.world_size > 1 and dist.is_initialized():
            dist.all_reduce(local_out, op=dist.ReduceOp.SUM)

        return local_out.to(hidden_states.dtype)


def shard_nemotron_h_experts(
    model: nn.Module,
    rank: int,
    world_size: int,
    prefill_chunk_size: int = 256,
) -> int:
    replaced = 0
    for module in model.modules():
        experts = getattr(module, "experts", None)
        if (
            experts is not None
            and hasattr(experts, "up_proj")
            and hasattr(experts, "down_proj")
            and hasattr(experts, "num_experts")
            and not isinstance(experts, ShardedNemotronHExperts)
        ):
            module.experts = ShardedNemotronHExperts(
                experts,
                rank=rank,
                world_size=world_size,
                prefill_chunk_size=prefill_chunk_size,
            )
            del experts
            replaced += 1
    gc.collect()
    return replaced


def main() -> None:
    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("tpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    replaced = shard_nemotron_h_experts(model, rank, world_size)
    model.to(device)
    if rank == 0:
        print(f"[rank 0] Loaded and sharded {replaced} MoE layers onto 4x v6e.", flush=True)

    # Build deterministic ISL=1024 prompt
    prompt_text = ("Explain how hybrid Mamba-2 and MoE architectures work on TPUs. " * 120)
    ids = tokenizer(prompt_text, return_tensors=None)["input_ids"][:1024]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids, device=device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    prec_ctx = (
        torch.tpu.precision(torch.tpu.Precision.HIGHEST)
        if hasattr(torch, "tpu") and hasattr(torch.tpu, "precision")
        else contextlib.nullcontext()
    )

    with torch.inference_mode(), prec_ctx:
        # Warmup: 1 prefill + 8 decode tokens
        _ = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=8,
            min_new_tokens=8,
            do_sample=False,
            pad_token_id=pad_id,
        )
        torch.accelerator.synchronize()

        # Measured / profiled decode run: prefill ISL=1024 + 32 decode tokens
        t0 = time.perf_counter()
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=32,
            min_new_tokens=32,
            do_sample=False,
            pad_token_id=pad_id,
        )
        torch.accelerator.synchronize()
        elapsed = time.perf_counter() - t0

    if rank == 0:
        print(
            f"[rank 0] ISL=1024 OSL=32 elapsed={elapsed*1000:.2f} ms "
            f"(~{elapsed*1000/32:.2f} ms/tok incl prefill), out_len={out.shape[1]}",
            flush=True,
        )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
