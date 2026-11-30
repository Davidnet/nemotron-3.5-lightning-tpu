"""Sparse MoE decode Pallas TPU kernels for Nemotron-3.5-Lightning (TP-in-experts k02/iter5 + EP k01/iter3).

Supports both MoE parallelism modes behind a runtime flag for A/B comparison:
- moe_mode="tp" (default, k02/iter5): 4-chip TP-in-experts, E=128 local experts/rank, K=6 always
  active, H=2688, I=512 (480 zero-padded to 512/rank). 23.98 us/call XProf on-device (0.5515 ms/tok
  across 23 MoE layers, 1,378.5 GB/s end-to-end / 1,452-1,488 GB/s burst, 0 VMEM spills, 0 copies).
- moe_mode="ep" (k01/iter3): 4-chip EP, E=32 local experts/rank, K=6 (0..6 active after local mask),
  H=2688, I=1920 (1856 zero-padded to 1920). 43.1 us/call mean XProf on-device (0.991 ms/tok).
"""

from __future__ import annotations

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

# ==============================================================================
# 1. TP-in-Experts Kernel (k02/iter5): E=128, K=6 always active, I=512, H=2688
# ==============================================================================

TP_TILE_H = 128
TP_MXU_PIPE_WINDOW = 4
TP_DOWN_PIPE_WINDOW = 4
TP_DOWN_TAIL_TILES = 7
TP_DOWN_TAIL_H = TP_DOWN_TAIL_TILES * TP_TILE_H


def _tp_start_full_expert_dmas(
    up_hbm_ref,
    down_hbm_ref,
    up_vmem_scratch,
    down_vmem_scratch,
    up_sem,
    down_sem,
    expert_idx,
    slot,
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
        src_ref=down_hbm_ref.at[pl.ds(expert_idx, 1), :, pl.ds(0, down_head_h)],
        dst_ref=down_vmem_scratch.at[pl.ds(slot, 1), :, pl.ds(0, down_head_h)],
        sem=down_sem.at[slot],
    ).start()
    pltpu.make_async_copy(
        src_ref=down_hbm_ref.at[pl.ds(expert_idx, 1), :, pl.ds(down_head_h, TP_DOWN_TAIL_H)],
        dst_ref=down_vmem_scratch.at[pl.ds(slot, 1), :, pl.ds(down_head_h, TP_DOWN_TAIL_H)],
        sem=down_tail_sem,
    ).start()


def kernel_tp(
    x_vmem_ref,          # [1, H] bf16      token hidden state, Memory: VMEM
    up_hbm_ref,          # [E, H, I] bf16   whole array, Memory: HBM (pl.ANY)
    down_hbm_ref,        # [E, I, H] bf16   whole array, Memory: HBM (pl.ANY)
    idx_smem_ref,        # [nk] i32         routed expert indices, Memory: SMEM
    weights_smem_ref,    # [nk] f32         routed expert weights, Memory: SMEM
    out_vmem_ref,        # [1, H] f32       persistent weighted output accumulator, Memory: VMEM
    up_vmem_scratch,     # [2, H, I] bf16   double-buffered expert up_proj, Memory: VMEM
    down_vmem_scratch,   # [2, I, H] bf16   double-buffered expert down_proj, Memory: VMEM
    dma_sems,            # [3, 2] DMA semaphores ([0]=up, [1]=down, [2,0]=down_tail), Memory: SEMAPHORE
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

    if nk > 2:
        @pl.when(k_i == 0)
        def _():
            e0 = idx_smem_ref[0]
            e1 = idx_smem_ref[1]
            _tp_start_full_expert_dmas(
                up_hbm_ref, down_hbm_ref, up_vmem_scratch, down_vmem_scratch,
                up_sem, down_sem, e0, 0,
            )
            _tp_start_full_expert_dmas(
                up_hbm_ref, down_hbm_ref, up_vmem_scratch, down_vmem_scratch,
                up_sem, down_sem, e1, 1,
            )
            out_vmem_ref[...] = jnp.zeros((1, H), dtype=jnp.float32)

        @pl.when((k_i > 0) & (k_i < nk - 2))
        def _():
            e_nxt = idx_smem_ref[k_i + 1]
            _tp_start_full_expert_dmas(
                up_hbm_ref, down_hbm_ref, up_vmem_scratch, down_vmem_scratch,
                up_sem, down_sem, e_nxt, nxt_slot,
            )

        @pl.when(k_i == nk - 2)
        def _():
            e_last = idx_smem_ref[k_i + 1]
            _tp_start_split_last_expert_dmas(
                up_hbm_ref, down_hbm_ref, up_vmem_scratch, down_vmem_scratch,
                up_sem, down_sem, down_tail_sem, e_last, nxt_slot, down_head_h,
            )
    else:
        @pl.when(k_i == 0)
        def _():
            e0 = idx_smem_ref[0]
            e1 = idx_smem_ref[1]
            _tp_start_full_expert_dmas(
                up_hbm_ref, down_hbm_ref, up_vmem_scratch, down_vmem_scratch,
                up_sem, down_sem, e0, 0,
            )
            _tp_start_split_last_expert_dmas(
                up_hbm_ref, down_hbm_ref, up_vmem_scratch, down_vmem_scratch,
                up_sem, down_sem, down_tail_sem, e1, 1, down_head_h,
            )
            out_vmem_ref[...] = jnp.zeros((1, H), dtype=jnp.float32)

    e_up = idx_smem_ref[k_i]
    pltpu.make_async_copy(
        src_ref=up_hbm_ref.at[pl.ds(e_up, 1)],
        dst_ref=up_vmem_scratch.at[pl.ds(cur_slot, 1)],
        sem=up_sem.at[cur_slot],
    ).wait()

    def _up_tile_dot(h_off: int):
        x_tile = x_vmem_ref[:, pl.ds(h_off, TP_TILE_H)]
        w_up_tile = up_vmem_scratch[cur_slot, pl.ds(h_off, TP_TILE_H), :]
        return jax.lax.dot_general(
            x_tile,
            w_up_tile,
            dimension_numbers=(((1,), (0,)), ((), ())),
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
            src_ref=down_hbm_ref.at[pl.ds(e_down, 1), :, pl.ds(0, down_head_h)],
            dst_ref=down_vmem_scratch.at[pl.ds(cur_slot, 1), :, pl.ds(0, down_head_h)],
            sem=down_sem.at[cur_slot],
        ).wait()

    w_cur = weights_smem_ref[k_i]

    def _down_tile_dot(h_off: int):
        w_down_tile = down_vmem_scratch[cur_slot, :, pl.ds(h_off, TP_TILE_H)]
        return jax.lax.dot_general(
            h_act,
            w_down_tile,
            dimension_numbers=(((1,), (0,)), ((), ())),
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
            src_ref=down_hbm_ref.at[pl.ds(e_tail, 1), :, pl.ds(down_head_h, TP_DOWN_TAIL_H)],
            dst_ref=down_vmem_scratch.at[pl.ds(cur_slot, 1), :, pl.ds(down_head_h, TP_DOWN_TAIL_H)],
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
    """Invoke TP-sharded sparse MoE decode Pallas kernel (E=128, K=6 always active, up=[E,H,I], down=[E,I,H])."""
    num_tokens, H = hidden_states.shape
    E, H_up, I = up_proj.shape
    E_down, I_down, H_down = down_proj.shape
    (K,) = top_k_idx.shape

    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    bf16_sublanes = tpu_info.get_sublane_tiling(hidden_states.dtype)

    if num_tokens != 1:
        raise NotImplementedError(f"Decode kernel expects batch*seq == 1, got {num_tokens}.")
    if (E_down, H_up, H_down, I_down) != (E, H, H, I):
        raise ValueError(
            f"Inconsistent shapes: hidden_states={hidden_states.shape}, "
            f"up_proj={up_proj.shape}, down_proj={down_proj.shape}."
        )
    if top_k_weights.shape != (K,):
        raise ValueError(f"Expected top_k_weights shape {(K,)}, got {top_k_weights.shape}.")
    if K < 2:
        raise NotImplementedError(f"Split final-expert pipeline expects K >= 2, got {K}.")

    min_h_tiles = max(TP_MXU_PIPE_WINDOW, TP_DOWN_PIPE_WINDOW + TP_DOWN_TAIL_TILES)
    down_head_h = H - TP_DOWN_TAIL_H
    if (
        H % TP_TILE_H != 0
        or H // TP_TILE_H < min_h_tiles
        or TP_TILE_H % num_lanes != 0
        or down_head_h % bf16_sublanes != 0
        or TP_DOWN_TAIL_H % bf16_sublanes != 0
        or I % num_lanes != 0
        or I % bf16_sublanes != 0
    ):
        raise NotImplementedError(
            f"Dimensions (H={H}, I={I}, TILE_H={TP_TILE_H}) must align to "
            f"TPU lanes={num_lanes}, sublanes={bf16_sublanes}, and min_h_tiles={min_h_tiles}."
        )

    vmem_limit = min(tpu_info.vmem_capacity_bytes, 32 * 1024 * 1024)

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
            pltpu.VMEM((2, H, I), jnp.bfloat16),
            pltpu.VMEM((2, I, H), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((3, 2)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit,
        ),
    )(hidden_states, up_proj, down_proj, top_k_idx, top_k_weights)


# ==============================================================================
# 2. EP Kernel (k01/iter3, retained behind flag for A/B): E=32, K=6, I=1920
# ==============================================================================

EP_TILE_I = 512
EP_TILE_H = 512
EP_SUB_M = 256
EP_BK_UP = 256
EP_ACC_CHUNK = 128


def _make_chunks(total: int, chunk: int) -> tuple[tuple[int, int], ...]:
    chunks = []
    off = 0
    while off < total:
        sz = min(chunk, total - off)
        chunks.append((off, sz))
        off += sz
    return tuple(chunks)


def _make_up_copy(up_hbm_ref, up_buf_ref, up_sem_ref, expert_idx, off, sz, slot):
    return pltpu.make_async_copy(
        up_hbm_ref.at[expert_idx, pl.ds(off, sz), :],
        up_buf_ref.at[slot, pl.ds(0, sz), :],
        up_sem_ref.at[slot],
    )


def _make_down_copy(down_hbm_ref, down_buf_ref, down_sem_ref, expert_idx, off, sz, slot):
    return pltpu.make_async_copy(
        down_hbm_ref.at[expert_idx, pl.ds(off, sz), :],
        down_buf_ref.at[slot, pl.ds(0, sz), :],
        down_sem_ref.at[slot],
    )


def kernel_ep(
    local_idx_smem_ref,
    masked_weights_smem_ref,
    x_vmem_ref,
    up_hbm_ref,
    down_hbm_ref,
    out_vmem_ref,
    up_buf_vmem_ref,
    down_buf_vmem_ref,
    x_mat_vmem_scratch,
    h_vmem_scratch,
    acc_vmem_scratch,
    up_dma_sem,
    down_dma_sem,
    active_idx_smem,
    active_w_smem,
    n_act_smem,
):
    k_step = pl.program_id(0)
    K = local_idx_smem_ref.shape[0]
    _, I, H = up_hbm_ref.shape
    L = h_vmem_scratch.shape[1]
    t_i = up_buf_vmem_ref.shape[1]
    t_h = down_buf_vmem_ref.shape[1]

    up_tiles = _make_chunks(I, t_i)
    down_tiles = _make_chunks(H, t_h)
    k_up_chunks = _make_chunks(H, EP_BK_UP)
    n_i = len(up_tiles)
    n_h = len(down_tiles)
    up_off0, up_sz0 = up_tiles[0]

    @pl.when(k_step == 0)
    def _compact_and_init():
        cnt = jnp.int32(0)
        for j in range(K):
            w_j = masked_weights_smem_ref[j]
            idx_j = local_idx_smem_ref[j]
            active_idx_smem[cnt] = idx_j
            active_w_smem[cnt] = w_j
            cnt = jnp.where(w_j != 0.0, cnt + jnp.int32(1), cnt)
        n_act_smem[0] = cnt

        @pl.when(cnt > 0)
        def _init_active():
            e0 = active_idx_smem[0]
            _make_up_copy(
                up_hbm_ref, up_buf_vmem_ref, up_dma_sem, e0, up_off0, up_sz0, 0
            ).start()
            acc_vmem_scratch[...] = jnp.zeros((H, L), dtype=jnp.float32)
            x_row = x_vmem_ref[...]
            x_mat_vmem_scratch[...] = jnp.broadcast_to(
                jnp.transpose(x_row, (1, 0)), (H, L)
            )

    n_act = n_act_smem[0]

    @pl.when(k_step < n_act)
    def _run_active_expert():
        expert_idx = active_idx_smem[k_step]
        weight = active_w_smem[k_step]

        up_copies = [None] * n_i
        down_copies = [None] * n_h
        up_copies[0] = _make_up_copy(
            up_hbm_ref, up_buf_vmem_ref, up_dma_sem, expert_idx, up_off0, up_sz0, 0
        )

        for ti, (off_i, sz_i) in enumerate(up_tiles):
            if ti + 1 < n_i:
                next_off_i, next_sz_i = up_tiles[ti + 1]
                up_copies[ti + 1] = _make_up_copy(
                    up_hbm_ref, up_buf_vmem_ref, up_dma_sem,
                    expert_idx, next_off_i, next_sz_i, (ti + 1) % 2,
                )
                up_copies[ti + 1].start()
            else:
                down_off0, down_sz0 = down_tiles[0]
                down_copies[0] = _make_down_copy(
                    down_hbm_ref, down_buf_vmem_ref, down_dma_sem,
                    expert_idx, down_off0, down_sz0, 0,
                )
                down_copies[0].start()

            up_copies[ti].wait()
            slot = ti % 2

            for r_off, r_sz in _make_chunks(sz_i, EP_SUB_M):
                acc_up = jnp.zeros((r_sz, L), dtype=jnp.float32)
                for k_off, k_sz in k_up_chunks:
                    w_chunk = up_buf_vmem_ref[slot, pl.ds(r_off, r_sz), pl.ds(k_off, k_sz)]
                    x_chunk = x_mat_vmem_scratch[pl.ds(k_off, k_sz), :]
                    acc_up = acc_up + lax.dot_general(
                        w_chunk, x_chunk, (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                up_out = acc_up.astype(jnp.bfloat16)
                h_sub = jnp.square(jax.nn.relu(up_out))
                h_vmem_scratch[pl.ds(off_i + r_off, r_sz), :] = h_sub

        for th, (off_h, sz_h) in enumerate(down_tiles):
            if th + 1 < n_h:
                next_off_h, next_sz_h = down_tiles[th + 1]
                down_copies[th + 1] = _make_down_copy(
                    down_hbm_ref, down_buf_vmem_ref, down_dma_sem,
                    expert_idx, next_off_h, next_sz_h, (th + 1) % 2,
                )
                down_copies[th + 1].start()
            else:
                @pl.when(k_step + 1 < n_act)
                def _prefetch_next_expert():
                    next_expert = active_idx_smem[k_step + 1]
                    _make_up_copy(
                        up_hbm_ref, up_buf_vmem_ref, up_dma_sem,
                        next_expert, up_off0, up_sz0, 0,
                    ).start()

            down_copies[th].wait()
            slot = th % 2

            for r_off, r_sz in _make_chunks(sz_h, EP_SUB_M):
                w_down_sub = down_buf_vmem_ref[slot, pl.ds(r_off, r_sz), :]
                h_mat = h_vmem_scratch[...]
                down_out = lax.dot_general(
                    w_down_sub, h_mat, (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)
                for a_off, a_sz in _make_chunks(r_sz, EP_ACC_CHUNK):
                    weighted_chunk = (
                        down_out[a_off : a_off + a_sz, :].astype(jnp.float32) * weight
                    )
                    dst_off = off_h + r_off + a_off
                    acc_slice = acc_vmem_scratch[pl.ds(dst_off, a_sz), :]
                    acc_vmem_scratch[pl.ds(dst_off, a_sz), :] = acc_slice + weighted_chunk

    @pl.when(k_step == K - 1)
    def _finalize():
        @pl.when(n_act == 0)
        def _write_zeros():
            out_vmem_ref[...] = jnp.zeros((1, H), dtype=jnp.float32)

        @pl.when(n_act > 0)
        def _write_acc():
            acc_full = acc_vmem_scratch[...]
            out_vmem_ref[...] = jnp.transpose(acc_full[:, 0:1], (1, 0))


def computation_ep(
    hidden_states: jax.Array,
    up_proj: jax.Array,
    down_proj: jax.Array,
    local_idx: jax.Array,
    masked_weights: jax.Array,
) -> jax.Array:
    """Invoke EP sparse MoE decode Pallas kernel (E=32, K=6 masked, I=1920)."""
    _, H = hidden_states.shape
    _, I, _ = up_proj.shape
    K = local_idx.shape[0]

    info = pltpu.get_tpu_info()
    num_lanes = info.num_lanes
    num_sublanes = info.num_sublanes
    if I % num_sublanes != 0 or H % num_lanes != 0:
        raise NotImplementedError(
            f"Expected I ({I}) % {num_sublanes} == 0 and H ({H}) % {num_lanes} == 0"
        )

    t_i = min(EP_TILE_I, I)
    t_h = min(EP_TILE_H, H)
    vmem_limit = min(info.vmem_capacity_bytes, 32 * 1024 * 1024)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(K,),
        in_specs=[
            pl.BlockSpec((1, H), lambda *_: (0, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec((1, H), lambda *_: (0, 0)),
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
        kernel_ep,
        out_shape=jax.ShapeDtypeStruct((1, H), jnp.float32),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit,
        ),
        debug=False,
    )(local_idx, masked_weights, hidden_states, up_proj, down_proj)


def computation_tp_prefill_gmm(
    hidden_states: jax.Array,   # [T, H] bf16/f32
    up_proj: jax.Array,         # [E, I, H] bf16/f32
    down_proj: jax.Array,       # [E, H, I] bf16/f32
    top_k_idx: jax.Array,       # [T, K] i32
    top_k_weights: jax.Array,   # [T, K] f32
) -> jax.Array:                 # [T, H] f32
    """Sparse MoE prefill via jax.lax.ragged_dot_general (zero weight transpose, sort -> up -> relu^2 -> down -> unsort -> f32 weight)."""
    T, H = hidden_states.shape
    E = up_proj.shape[0]
    K = top_k_idx.shape[1]
    M = T * K

    flat_experts = top_k_idx.reshape(M)
    sort_order = jnp.argsort(flat_experts)
    sorted_experts = flat_experts[sort_order]
    token_indices = sort_order // K
    group_sizes = jnp.bincount(sorted_experts, length=E).astype(jnp.int32)

    dnums = lax.RaggedDotDimensionNumbers(
        dot_dimension_numbers=(([1], [2]), ([], [])),
        lhs_ragged_dimensions=[0],
        rhs_group_dimensions=[0],
    )
    prec = lax.Precision.HIGHEST if hidden_states.dtype == jnp.float32 else None

    x_sorted = hidden_states[token_indices]  # [M, H]
    h = lax.ragged_dot_general(
        x_sorted,
        up_proj,
        group_sizes,
        dnums,
        precision=prec,
        preferred_element_type=hidden_states.dtype,
    )
    h = jax.nn.relu(h)
    h = h * h
    y_sorted = lax.ragged_dot_general(
        h,
        down_proj,
        group_sizes,
        dnums,
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    inv_order = jnp.argsort(sort_order)
    y_unsorted = y_sorted[inv_order].reshape(T, K, H)
    return jnp.sum(y_unsorted * top_k_weights[:, :, None].astype(jnp.float32), axis=1)


computation = computation_tp

_PALLAS_MOE_TP_DECODE_OP = None
_PALLAS_MOE_EP_DECODE_OP = None
_PALLAS_MOE_TP_PREFILL_OP = None


def get_pallas_moe_tp_prefill_op():
    """Register and return the torch.tpu.pallas.jax_op wrapper for TP-in-experts sparse MoE prefill."""
    global _PALLAS_MOE_TP_PREFILL_OP
    if _PALLAS_MOE_TP_PREFILL_OP is None:
        import torch
        import torch_tpu  # noqa: F401
        _PALLAS_MOE_TP_PREFILL_OP = torch.tpu.pallas.jax_op(
            "pallas::nemotron_tp_sparse_moe_prefill",
            computation_tp_prefill_gmm,
        )
    return _PALLAS_MOE_TP_PREFILL_OP


def get_pallas_moe_tp_decode_op():
    """Register and return the torch.tpu.pallas.jax_op wrapper for TP-in-experts sparse MoE decode."""
    global _PALLAS_MOE_TP_DECODE_OP
    if _PALLAS_MOE_TP_DECODE_OP is None:
        import torch
        import torch_tpu  # noqa: F401
        _PALLAS_MOE_TP_DECODE_OP = torch.tpu.pallas.jax_op(
            "pallas::nemotron_tp_sparse_moe_decode",
            computation_tp,
        )
    return _PALLAS_MOE_TP_DECODE_OP


def get_pallas_moe_ep_decode_op():
    """Register and return the torch.tpu.pallas.jax_op wrapper for EP sparse MoE decode."""
    global _PALLAS_MOE_EP_DECODE_OP
    if _PALLAS_MOE_EP_DECODE_OP is None:
        import torch
        import torch_tpu  # noqa: F401
        _PALLAS_MOE_EP_DECODE_OP = torch.tpu.pallas.jax_op(
            "pallas::nemotron_sparse_moe_decode",
            computation_ep,
        )
    return _PALLAS_MOE_EP_DECODE_OP


def get_pallas_moe_decode_op(moe_mode: str = "tp"):
    """Return the Pallas MoE decode custom op for moe_mode ('tp' or 'ep')."""
    mode = moe_mode.lower().strip()
    if mode == "tp":
        return get_pallas_moe_tp_decode_op()
    if mode == "ep":
        return get_pallas_moe_ep_decode_op()
    raise ValueError(f"Unsupported moe_mode={moe_mode!r}; expected 'tp' or 'ep'.")


def main():
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(42), 3)
    hidden_states = jax.random.normal(k0, (1, 2688), dtype=jnp.bfloat16)
    up_proj = jax.random.normal(k1, (128, 512, 2688), dtype=jnp.bfloat16) * jnp.bfloat16(0.02)
    down_proj = jax.random.normal(k2, (128, 2688, 512), dtype=jnp.bfloat16) * jnp.bfloat16(0.02)
    top_k_idx = jnp.array([99, 12, 124, 3, 67, 45], dtype=jnp.int32)
    top_k_weights = jnp.array([0.28, 0.22, 0.17, 0.14, 0.11, 0.08], dtype=jnp.float32)

    jitted = jax.jit(computation_tp)
    res = jax.block_until_ready(
        jitted(hidden_states, up_proj, down_proj, top_k_idx, top_k_weights)
    )
    print(f"TP Pallas MoE result shape={res.shape}, dtype={res.dtype}, sample={res[0, :5]}")


if __name__ == "__main__":
    main()
