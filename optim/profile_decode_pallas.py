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

"""Sparse 4-chip EP MoE decode block (256-aligned coarse DMA + K-chunked VREG-clean compute + cross-expert prefetch), Pallas TPU.

loaded: [kernel-optimization-index, hw-tpu-v6e, kernel-strategies,
         kernel-class-grouped-ragged-indirection, strat-mla-15, strat-mla-02,
         strat-sc-02, strat-mla-13, strat-sc-08, xprof-counters-that-mislead,
         concepts/grid_blockspec.md, concepts/matmul.md, concepts/pipelining.md,
         tpu_hardware_facts.md, kernel_design_method.md, pallas_code_style.md,
         design/pipelining.md, design/partitioning.md]
"""

# Dimensions.
#   E          local experts per rank (32)
#   K          top-k routing slots (6)
#   H          hidden dimension (2688 = 21 * 128)
#   I          intermediate dimension (1856 = 29 * 64)
#   L          hardware lane width read from pltpu.get_tpu_info().num_lanes (128 on v6e)
#   TILE_I     DMA tile extent along I for up_proj (512; 3x512 + 320 tail -> 4 tiles)
#   TILE_H     DMA tile extent along H for down_proj (512; 5x512 + 128 tail -> 6 tiles)
#   SUB_M      MXU compute sub-tile extent along M (256; matches v6e 256x256 MXU)
#   BK_UP      Phase-A reduction chunk size along H (256; 10x256 + 128 -> keeps VREGs <= 64)
#   ACC_CHUNK  Phase-B accumulator RMW chunk size along H (128; 16+16 = 32 VREGs)

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

TILE_I = 512
TILE_H = 512
SUB_M = 256
BK_UP = 256
ACC_CHUNK = 128


def _make_chunks(total: int, chunk: int) -> tuple[tuple[int, int], ...]:
  """Partition [0, total) into static (offset, size) chunks."""
  chunks = []
  off = 0
  while off < total:
    sz = min(chunk, total - off)
    chunks.append((off, sz))
    off += sz
  return tuple(chunks)


def _make_up_copy(up_hbm_ref, up_buf_ref, up_sem_ref, expert_idx, off, sz, slot):
  """Construct async HBM -> VMEM DMA handle for one up_proj tile."""
  # Transfer: HBM -> VMEM, shape (sz, H) bf16 into up_buf_ref[slot, 0:sz, :]
  return pltpu.make_async_copy(
      up_hbm_ref.at[expert_idx, pl.ds(off, sz), :],
      up_buf_ref.at[slot, pl.ds(0, sz), :],
      up_sem_ref.at[slot],
  )


def _make_down_copy(down_hbm_ref, down_buf_ref, down_sem_ref, expert_idx, off, sz, slot):
  """Construct async HBM -> VMEM DMA handle for one down_proj tile."""
  # Transfer: HBM -> VMEM, shape (sz, I) bf16 into down_buf_ref[slot, 0:sz, :]
  return pltpu.make_async_copy(
      down_hbm_ref.at[expert_idx, pl.ds(off, sz), :],
      down_buf_ref.at[slot, pl.ds(0, sz), :],
      down_sem_ref.at[slot],
  )


def kernel(
    # Scalar prefetch (Memory: SMEM).
    local_idx_smem_ref,       # [K] i32
    masked_weights_smem_ref,  # [K] f32
    # Inputs.
    x_vmem_ref,               # [1, H] bf16          resident across grid=(K,), Memory: VMEM
    up_hbm_ref,               # [E, I, H] bf16       whole array, Memory: HBM (pl.ANY)
    down_hbm_ref,             # [E, H, I] bf16       whole array, Memory: HBM (pl.ANY)
    # Outputs.
    out_vmem_ref,             # [1, H] f32           resident across grid=(K,), Memory: VMEM
    # Scratch (Memory: VMEM / SEMAPHORE / SMEM).
    up_buf_vmem_ref,          # [2, t_i, H] bf16     ping-pong buffer for up_proj
    down_buf_vmem_ref,        # [2, t_h, I] bf16     ping-pong buffer for down_proj
    x_mat_vmem_scratch,       # [H, L] bf16          broadcast input vector, resident across K
    h_vmem_scratch,           # [I, L] bf16          resident intermediate h
    acc_vmem_scratch,         # [H, L] f32           resident weighted output accumulator
    up_dma_sem,               # [2] DMA semaphore
    down_dma_sem,             # [2] DMA semaphore
    active_idx_smem,          # [K] i32              compacted active expert indices, Memory: SMEM
    active_w_smem,            # [K] f32              compacted active routing weights, Memory: SMEM
    n_act_smem,               # [1] i32              count of active routing slots, Memory: SMEM
):
  """Fused sparse MoE decode kernel with coarse 256-aligned DMA, K-chunked compute, and cross-expert prefetch."""
  # Grid index and shapes derived from refs (pallas_code_style.md §3, §7).
  k_step = pl.program_id(0)  # Scalar i32 runtime grid step in [0, K)
  K = local_idx_smem_ref.shape[0]
  _, I, H = up_hbm_ref.shape
  L = h_vmem_scratch.shape[1]
  t_i = up_buf_vmem_ref.shape[1]
  t_h = down_buf_vmem_ref.shape[1]

  up_tiles = _make_chunks(I, t_i)
  down_tiles = _make_chunks(H, t_h)
  k_up_chunks = _make_chunks(H, BK_UP)
  n_i = len(up_tiles)
  n_h = len(down_tiles)
  up_off0, up_sz0 = up_tiles[0]

  # Step 0 setup: branchless SMEM compaction of active slots, then start expert 0's
  # up_proj tile 0 BEFORE zeroing acc_vmem_scratch and broadcasting x_mat so the
  # HBM transfer overlaps _init(). Skips VMEM init completely when n_act == 0.
  @pl.when(k_step == 0)
  def _compact_and_init():
    cnt = jnp.int32(0)
    for j in range(K):
      w_j = masked_weights_smem_ref[j]  # Scalar f32, Memory: SMEM -> SREG
      idx_j = local_idx_smem_ref[j]     # Scalar i32, Memory: SMEM -> SREG
      # cnt <= j < K holds on every iteration, so unconditional write is bounds-safe.
      active_idx_smem[cnt] = idx_j
      active_w_smem[cnt] = w_j
      cnt = jnp.where(w_j != 0.0, cnt + jnp.int32(1), cnt)
    n_act_smem[0] = cnt

    @pl.when(cnt > 0)
    def _init_active():
      e0 = active_idx_smem[0]  # Scalar i32, Memory: SMEM -> SREG
      _make_up_copy(
          up_hbm_ref, up_buf_vmem_ref, up_dma_sem, e0, up_off0, up_sz0, 0
      ).start()
      acc_vmem_scratch[...] = jnp.zeros((H, L), dtype=jnp.float32)  # Shape: (H, L), Store: Regs -> VMEM
      x_row = x_vmem_ref[...]  # Shape: (1, H), Load: VMEM -> Registers
      x_mat_vmem_scratch[...] = jnp.broadcast_to(
          jnp.transpose(x_row, (1, 0)), (H, L)
      )  # Shape: (H, L), Store: Regs -> VMEM

  n_act = n_act_smem[0]  # Scalar i32, Memory: SMEM -> SREG

  # Zero-traffic skip for inactive slots (k_step >= n_act): no HBM DMAs issued.
  @pl.when(k_step < n_act)
  def _run_active_expert():
    expert_idx = active_idx_smem[k_step]  # Scalar i32, Memory: SMEM -> SREG
    weight = active_w_smem[k_step]        # Scalar f32, Memory: SMEM -> SREG

    up_copies = [None] * n_i
    down_copies = [None] * n_h

    # Reconstruct matching descriptor for tile 0 (already started in _init_active
    # for k_step == 0, or at the end of Phase B of k_step - 1 for k_step > 0).
    up_copies[0] = _make_up_copy(
        up_hbm_ref, up_buf_vmem_ref, up_dma_sem, expert_idx, up_off0, up_sz0, 0
    )

    # --- Phase A: up_proj[expert_idx] (I, H) @ x_mat (H, L) -> relu^2 -> h_vmem_scratch (I, L) ---
    for ti, (off_i, sz_i) in enumerate(up_tiles):
      if ti + 1 < n_i:
        next_off_i, next_sz_i = up_tiles[ti + 1]
        up_copies[ti + 1] = _make_up_copy(
            up_hbm_ref,
            up_buf_vmem_ref,
            up_dma_sem,
            expert_idx,
            next_off_i,
            next_sz_i,
            (ti + 1) % 2,
        )
        up_copies[ti + 1].start()
      else:
        # Cross-phase prefetch: overlap down_proj tile 0 with last up_proj tile compute.
        down_off0, down_sz0 = down_tiles[0]
        down_copies[0] = _make_down_copy(
            down_hbm_ref,
            down_buf_vmem_ref,
            down_dma_sem,
            expert_idx,
            down_off0,
            down_sz0,
            0,
        )
        down_copies[0].start()

      up_copies[ti].wait()
      slot = ti % 2

      # Decouple coarse DMA tile (sz_i <= 512) into SUB_M=256 compute sub-tiles with
      # BK_UP=256 K-chunking so live VREGs stay <= 64 (32 acc + 16 x_chunk = 48 VREGs).
      for r_off, r_sz in _make_chunks(sz_i, SUB_M):
        acc_up = jnp.zeros((r_sz, L), dtype=jnp.float32)  # Shape: (r_sz, L), Registers
        for k_off, k_sz in k_up_chunks:
          w_chunk = up_buf_vmem_ref[
              slot, pl.ds(r_off, r_sz), pl.ds(k_off, k_sz)
          ]  # Shape: (r_sz, k_sz), Load: VMEM -> Registers
          x_chunk = x_mat_vmem_scratch[
              pl.ds(k_off, k_sz), :
          ]  # Shape: (k_sz, L), Load: VMEM -> Registers
          acc_up = acc_up + lax.dot_general(
              w_chunk,
              x_chunk,
              (((1,), (0,)), ((), ())),
              preferred_element_type=jnp.float32,
          )  # Shape: (r_sz, L), MXU f32 accumulate
        # Cast to bf16 to match base.py einsum before relu^2.
        up_out = acc_up.astype(jnp.bfloat16)  # Shape: (r_sz, L), Registers
        h_sub = jnp.square(jax.nn.relu(up_out))  # Shape: (r_sz, L), Registers
        h_vmem_scratch[pl.ds(off_i + r_off, r_sz), :] = h_sub  # Store: Regs -> VMEM

    # --- Phase B: down_proj[expert_idx] (H, I) @ h_mat (I, L) -> weighted f32 accumulate ---
    # down_copies[0] was already started on the final iteration of Phase A.
    for th, (off_h, sz_h) in enumerate(down_tiles):
      if th + 1 < n_h:
        next_off_h, next_sz_h = down_tiles[th + 1]
        down_copies[th + 1] = _make_down_copy(
            down_hbm_ref,
            down_buf_vmem_ref,
            down_dma_sem,
            expert_idx,
            next_off_h,
            next_sz_h,
            (th + 1) % 2,
        )
        down_copies[th + 1].start()
      else:
        # Cross-expert prefetch: Phase A already drained up_buf_vmem_ref[0] / up_dma_sem[0],
        # and down_proj has no remaining DMAs, so prefetch next active expert's up_proj tile 0.
        @pl.when(k_step + 1 < n_act)
        def _prefetch_next_expert():
          next_expert = active_idx_smem[k_step + 1]  # Scalar i32, Memory: SMEM -> SREG
          _make_up_copy(
              up_hbm_ref, up_buf_vmem_ref, up_dma_sem, next_expert, up_off0, up_sz0, 0
          ).start()

      down_copies[th].wait()
      slot = th % 2

      # Sub-tile down_proj into SUB_M=256 rows (keeping full lane axis I=1856) and
      # accumulate into acc_vmem_scratch in ACC_CHUNK=128 rows (32 VREGs peak RMW).
      for r_off, r_sz in _make_chunks(sz_h, SUB_M):
        w_down_sub = down_buf_vmem_ref[
            slot, pl.ds(r_off, r_sz), :
        ]  # Shape: (r_sz, I), Load: VMEM -> Registers
        h_mat = h_vmem_scratch[...]  # Shape: (I, L), Load: VMEM -> Registers
        # Match base.py: down_proj einsum outputs bf16, then casts to f32 before weight multiply.
        down_out = lax.dot_general(
            w_down_sub,
            h_mat,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)  # Shape: (r_sz, L), Registers
        for a_off, a_sz in _make_chunks(r_sz, ACC_CHUNK):
          weighted_chunk = (
              down_out[a_off : a_off + a_sz, :].astype(jnp.float32) * weight
          )  # Shape: (a_sz, L), Registers
          dst_off = off_h + r_off + a_off
          acc_slice = acc_vmem_scratch[
              pl.ds(dst_off, a_sz), :
          ]  # Shape: (a_sz, L), Load: VMEM -> Registers
          acc_vmem_scratch[pl.ds(dst_off, a_sz), :] = (
              acc_slice + weighted_chunk
          )  # Store: Registers -> VMEM

  # Final step: zero-active fast path writes 10.75 KB zeros directly; active path extracts col 0.
  @pl.when(k_step == K - 1)
  def _finalize():
    @pl.when(n_act == 0)
    def _write_zeros():
      out_vmem_ref[...] = jnp.zeros((1, H), dtype=jnp.float32)  # Shape: (1, H), Store: Regs -> VMEM

    @pl.when(n_act > 0)
    def _write_acc():
      acc_full = acc_vmem_scratch[...]  # Shape: (H, L), Load: VMEM -> Registers
      out_vmem_ref[...] = jnp.transpose(acc_full[:, 0:1], (1, 0))  # Shape: (1, H), Store: Regs -> VMEM


def computation(
    hidden_states: jax.Array,
    up_proj: jax.Array,
    down_proj: jax.Array,
    local_idx: jax.Array,
    masked_weights: jax.Array,
) -> jax.Array:
  """Invoke fused sparse MoE decode Pallas kernel."""
  _, H = hidden_states.shape
  _, I, _ = up_proj.shape
  K = local_idx.shape[0]

  # Read hardware constants at run time (pallas_code_style.md §13).
  info = pltpu.get_tpu_info()
  num_lanes = info.num_lanes
  num_sublanes = info.num_sublanes
  if I % num_sublanes != 0 or H % num_lanes != 0:
    raise NotImplementedError(
        f"Expected I ({I}) % {num_sublanes} == 0 and H ({H}) % {num_lanes} == 0"
    )

  t_i = min(TILE_I, I)
  t_h = min(TILE_H, H)
  vmem_limit = min(info.vmem_capacity_bytes, 32 * 1024 * 1024)

  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=2,
      grid=(K,),
      in_specs=[
          pl.BlockSpec((1, H), lambda *_: (0, 0)),            # hidden_states -> VMEM (resident)
          pl.BlockSpec(memory_space=pl.ANY),                  # up_proj -> HBM
          pl.BlockSpec(memory_space=pl.ANY),                  # down_proj -> HBM
      ],
      out_specs=pl.BlockSpec((1, H), lambda *_: (0, 0)),      # local_out -> VMEM -> HBM once
      scratch_shapes=[
          pltpu.VMEM((2, t_i, H), up_proj.dtype),
          pltpu.VMEM((2, t_h, I), down_proj.dtype),
          pltpu.VMEM((H, num_lanes), hidden_states.dtype),
          pltpu.VMEM((I, num_lanes), up_proj.dtype),
          pltpu.VMEM((H, num_lanes), jnp.float32),
          pltpu.SemaphoreType.DMA((2,)),
          pltpu.SemaphoreType.DMA((2,)),
          pltpu.SMEM((K,), jnp.int32),
          pltpu.SMEM((K,), jnp.float32),
          pltpu.SMEM((1,), jnp.int32),
      ],
  )

  return pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((1, H), jnp.float32),
      grid_spec=grid_spec,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",),
          vmem_limit_bytes=vmem_limit,
      ),
      debug=False,
  )(local_idx, masked_weights, hidden_states, up_proj, down_proj)



_PALLAS_MOE_DECODE_OP = None
def get_pallas_moe_decode_op():
    global _PALLAS_MOE_DECODE_OP
    if _PALLAS_MOE_DECODE_OP is None:
        _PALLAS_MOE_DECODE_OP = torch.tpu.pallas.jax_op("pallas::nemotron_sparse_moe_decode", computation)
    return _PALLAS_MOE_DECODE_OP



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
        self._pallas_op = get_pallas_moe_decode_op()
        up_s = experts.up_proj.detach()[self.local_start : self.local_end].contiguous().clone()
        down_s = experts.down_proj.detach()[self.local_start : self.local_end].contiguous().clone()
        pad_i = (128 - (up_s.shape[1] % 128)) % 128
        if pad_i > 0:
            up_s = F.pad(up_s, (0, 0, 0, pad_i))
            down_s = F.pad(down_s, (0, pad_i))
        self.up_proj = nn.Parameter(up_s, requires_grad=False)
        self.down_proj = nn.Parameter(down_s, requires_grad=False)
        self.act_fn = experts.act_fn

    def _forward_decode(self, hidden_states, top_k_index, top_k_weights):
        in_local = (top_k_index >= self.local_start) & (top_k_index < self.local_end)
        local_idx = (top_k_index - self.local_start).clamp(0, self.local_num_experts - 1)
        masked_weights = torch.where(in_local, top_k_weights, torch.zeros_like(top_k_weights))
        return self._pallas_op(
            hidden_states,
            self.up_proj,
            self.down_proj,
            local_idx.to(torch.int32).reshape(-1),
            masked_weights.to(torch.float32).reshape(-1),
        )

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
