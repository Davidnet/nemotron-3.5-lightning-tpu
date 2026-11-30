"""30K Prefill Bisection on tech_logs_30k (ISL=29,998):
Fast segmented prefill (uncompiled, TP=4) vs Native HF prefill (pipeline=4, 2048 chunks),
same weights, dt-limit fix=(0.0, inf), default BF16 precision.

Measures:
  3a. Per-layer (0..51, last position 29997) hidden-state relative RMS with layer type.
  3b. Per-position (every 512 tokens + last pos) final hidden-state relative RMS.
  3c. Post-prefill per-layer ssm_state, conv_state, and KV cache relative RMS (gathered across TP ranks).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401
from transformers import AutoModelForCausalLM

import nemotron_fast_decode as nfd
from nemotron_fast_decode import (
    NemotronFastDecoder,
    pin_rank_to_numa_physical_cores,
    shard_nemotron_h_experts_fast,
)
from run_native_hf_ctrlb import NativeHFPipelineStage, _StageDynamicCache

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    num = float(torch.linalg.vector_norm(af - bf).item())
    den = float(torch.linalg.vector_norm(bf).item())
    return num / (den + 1e-12)


def _abs_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a.float() - b.float()).reshape(-1)
    return float(torch.sqrt((diff * diff).mean()).item())


def _sample_positions(isl: int, stride: int = 512) -> list[int]:
    pos = list(range(0, isl, stride))
    if pos[-1] != isl - 1:
        pos.append(isl - 1)
    return pos


def run_native_hf_dump(
    prompt_ids: list[int],
    rank: int,
    world_size: int,
    device: torch.device,
    dump_prefix: str,
    prefill_chunk: int = 2048,
) -> None:
    isl = len(prompt_ids)
    sample_pos = _sample_positions(isl, 512)
    sample_set = set(sample_pos)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    dt_info = nfd.apply_nemotron_h_dt_limit_fix(model)
    assert dt_info["confirmed_0_inf"], f"dt_limit_fix failed: {dt_info}"
    layer_types = [blk.block_type for blk in model.model.layers]
    stage = NativeHFPipelineStage(model, rank=rank, world_size=world_size, device=device)
    del model
    gc.collect()

    local_last_hidden: dict[int, torch.Tensor] = {}
    final_pos_hidden: dict[int, torch.Tensor] = {}
    chunk_bounds = [0, 0, False]  # [seen, end, is_last]

    hooks = []
    for global_idx, blk in stage.local_layers:

        def _mk(g_idx: int):
            def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                if chunk_bounds[2]:
                    local_last_hidden[g_idx] = h[0, -1, :].float().cpu()
            return _hk

        hooks.append(blk.register_forward_hook(_mk(global_idx)))

    if rank == world_size - 1 and stage.norm_f is not None:
        def _norm_hk(_mod: Any, _inp: Any, out: Any) -> None:
            seen, end, _ = chunk_bounds
            for p in range(seen, end):
                if p in sample_set:
                    final_pos_hidden[p] = out[0, p - seen, :].float().cpu()
        hooks.append(stage.norm_f.register_forward_hook(_norm_hk))

    cache = _StageDynamicCache(stage.config)
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            seen = 0
            while seen < isl:
                end = min(seen + prefill_chunk, isl)
                is_last = end == isl
                chunk_bounds[0], chunk_bounds[1], chunk_bounds[2] = seen, end, is_last
                chunk_inp = torch.tensor([prompt_ids[seen:end]], dtype=torch.long, device=device)
                _ = stage.forward_step(
                    chunk_inp,
                    cache=cache,
                    use_cache=True,
                    past_seen_tokens=seen,
                    logits_slice_start=(end - seen - 1) if is_last else None,
                )
                cache.advance(end - seen)
                seen = end
            torch.accelerator.synchronize()
    finally:
        for h in hooks:
            h.remove()

    ssm_states: dict[int, torch.Tensor] = {}
    conv_states: dict[int, torch.Tensor] = {}
    k_caches: dict[int, torch.Tensor] = {}
    v_caches: dict[int, torch.Tensor] = {}
    for g_idx, blk in stage.local_layers:
        if blk.block_type == "linear_attention":
            ssm_states[g_idx] = cache.get_recurrent_state(g_idx, state_idx=0).float().cpu()
            conv_states[g_idx] = cache.get_conv_state(g_idx, state_idx=0).float().cpu()
        elif blk.block_type == "full_attention":
            layer_cache = cache.layers[g_idx]
            k_caches[g_idx] = layer_cache.keys[:, :, :isl, :].to(torch.bfloat16).cpu()
            v_caches[g_idx] = layer_cache.values[:, :, :isl, :].to(torch.bfloat16).cpu()

    out_path = f"{dump_prefix}_rank{rank}.pt"
    torch.save(
        {
            "rank": rank,
            "isl": isl,
            "layer_types": layer_types,
            "sample_pos": sample_pos,
            "last_hidden": local_last_hidden,
            "final_pos_hidden": final_pos_hidden,
            "ssm_states": ssm_states,
            "conv_states": conv_states,
            "k_caches": k_caches,
            "v_caches": v_caches,
        },
        out_path,
    )
    dist.barrier()
    if rank == 0:
        print(f"[bisect native_hf] Saved 4 rank dumps to {dump_prefix}_rank*.pt in {time.perf_counter()-t0:.1f}s", flush=True)


def run_fast_bisect(
    prompt_ids: list[int],
    rank: int,
    world_size: int,
    device: torch.device,
    dump_prefix: str,
    out_json: str,
    seg_size: int = 8192,
) -> None:
    isl = len(prompt_ids)
    sample_pos = _sample_positions(isl, 512)
    sample_set = set(sample_pos)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    dt_info = nfd.apply_nemotron_h_dt_limit_fix(model)
    assert dt_info["confirmed_0_inf"], f"dt_limit_fix failed: {dt_info}"
    layer_types = [blk.block_type for blk in model.model.layers]
    shard_nemotron_h_experts_fast(model, rank, world_size, moe_mode="tp")
    model.to(device)
    decoder = NemotronFastDecoder(
        model,
        max_cache_len=32768,
        compile_decode=False,
        compile_prefill=False,
        use_spmd_safe=True,
        fullgraph=True,
    )

    # Uncompiled segmented prefill loop matching _prefill_segment_impl exactly
    num_segs = (isl + seg_size - 1) // seg_size
    pad_len = num_segs * seg_size - isl
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    padded_ids = torch.cat([inp, torch.zeros((1, pad_len), dtype=inp.dtype, device=device)], dim=1) if pad_len > 0 else inp
    tail_valid = isl - (num_segs - 1) * seg_size
    seg_arange = torch.arange(seg_size, dtype=torch.long, device=device)

    fast_last_hidden: dict[int, torch.Tensor] = {}
    fast_final_pos_hidden: dict[int, torch.Tensor] = {}

    t0 = time.perf_counter()
    with torch.inference_mode():
        k_in = list(decoder.k_caches)
        v_in = list(decoder.v_caches)
        conv_in = list(decoder.conv_states)
        ssm_in = list(decoder.ssm_states)

        for seg_idx in range(num_segs):
            s0 = seg_idx * seg_size
            is_last_seg = seg_idx == num_segs - 1
            v_len_int = tail_valid if is_last_seg else seg_size
            seg_tok = padded_ids[:, s0 : s0 + seg_size].clone()
            seg_start = torch.tensor([s0], dtype=torch.long, device=device)
            valid_len = torch.tensor([v_len_int], dtype=torch.long, device=device)

            tok_valid = seg_arange < valid_len
            is_first_seg = seg_start == 0
            is_first_conv = is_first_seg.view(1, 1, 1)
            is_first_ssm = is_first_seg.view(1, 1, 1, 1)
            global_q_pos = seg_start + seg_arange
            write_positions = global_q_pos.clamp(0, decoder.max_cache_len - 1)
            valid_kv = (decoder.pos_arange.unsqueeze(0) <= global_q_pos.unsqueeze(1)) & (
                decoder.pos_arange.unsqueeze(0) < (seg_start + valid_len)
            )
            attn_mask_bool = valid_kv.view(1, 1, seg_size, decoder.max_cache_len)

            hidden_states = decoder.model.model.embeddings(seg_tok)
            for idx, blk in enumerate(decoder.model.model.layers):
                residual = hidden_states
                normed = blk.norm(hidden_states.to(dtype=blk.norm.weight.dtype))
                btype = blk.block_type
                if btype == "linear_attention":
                    slot = decoder.mamba_layer_to_slot[idx]
                    c_in = torch.where(is_first_conv, torch.zeros_like(conv_in[slot]), conv_in[slot])
                    s_in = torch.where(is_first_ssm, torch.zeros_like(ssm_in[slot]), ssm_in[slot])
                    out, nc, ns = decoder._mamba_prefill_segment_layer(
                        idx, blk.mixer, normed, c_in, s_in, tok_valid, valid_len, seg_size=seg_size
                    )
                    conv_in[slot] = nc
                    ssm_in[slot] = ns
                elif btype == "full_attention":
                    slot = decoder.attn_layer_to_slot[idx]
                    out, nk, nv = decoder._attn_prefill_segment_layer(
                        blk.mixer, normed, k_in[slot], v_in[slot], write_positions, tok_valid, attn_mask_bool, seg_size=seg_size
                    )
                    k_in[slot] = nk
                    v_in[slot] = nv
                else:
                    out = blk.mixer(normed)
                hidden_states = residual + out

                if is_last_seg and rank == 0:
                    fast_last_hidden[idx] = hidden_states[0, v_len_int - 1, :].float().cpu()

            normed_final = decoder.model.model.norm_f(hidden_states)
            if rank == 0:
                for p in range(s0, s0 + v_len_int):
                    if p in sample_set:
                        fast_final_pos_hidden[p] = normed_final[0, p - s0, :].float().cpu()

        torch.accelerator.synchronize()

    # Gather post-prefill states across TP ranks to compare against native HF
    # Save each rank's local states to disk, let rank 0 assemble (avoids large collective buffers)
    fast_rank_path = f"/tmp/bisect_fast_rank{rank}.pt"
    mamba_meta: dict[int, tuple[int, int]] = {}
    local_ssm: dict[int, torch.Tensor] = {}
    local_conv: dict[int, torch.Tensor] = {}
    local_k: dict[int, torch.Tensor] = {}
    local_v: dict[int, torch.Tensor] = {}
    for idx, blk in enumerate(decoder.model.model.layers):
        if blk.block_type == "linear_attention":
            slot = decoder.mamba_layer_to_slot[idx]
            local_ssm[idx] = ssm_in[slot].float().cpu()
            local_conv[idx] = conv_in[slot].float().cpu()
            mamba_meta[idx] = (int(blk.mixer.intermediate_size), int(blk.mixer.n_groups * blk.mixer.ssm_state_size))
        elif blk.block_type == "full_attention":
            slot = decoder.attn_layer_to_slot[idx]
            local_k[idx] = k_in[slot][:, :, :isl, :].to(torch.bfloat16).cpu()
            local_v[idx] = v_in[slot][:, :, :isl, :].to(torch.bfloat16).cpu()

    torch.save(
        {
            "ssm": local_ssm,
            "conv": local_conv,
            "mamba_meta": mamba_meta,
            "k": local_k,
            "v": local_v,
        },
        fast_rank_path,
    )
    dist.barrier()

    if rank == 0:
        # Load native HF dumps
        nat_last_hidden: dict[int, torch.Tensor] = {}
        nat_final_pos: dict[int, torch.Tensor] = {}
        nat_ssm: dict[int, torch.Tensor] = {}
        nat_conv: dict[int, torch.Tensor] = {}
        nat_k: dict[int, torch.Tensor] = {}
        nat_v: dict[int, torch.Tensor] = {}
        for r in range(world_size):
            d = torch.load(f"{dump_prefix}_rank{r}.pt", map_location="cpu")
            nat_last_hidden.update(d["last_hidden"])
            nat_final_pos.update(d["final_pos_hidden"])
            nat_ssm.update(d["ssm_states"])
            nat_conv.update(d["conv_states"])
            nat_k.update(d["k_caches"])
            nat_v.update(d["v_caches"])

        # Load fast rank dumps & reassemble TP-sharded states
        fast_ranks = [torch.load(f"/tmp/bisect_fast_rank{r}.pt", map_location="cpu") for r in range(world_size)]

        # 3a: Per-layer last-position relative RMS
        per_layer_3a = []
        print("\n=== 3a. PER-LAYER LAST-POSITION (pos=29997) RELATIVE RMS ===", flush=True)
        for idx in range(len(layer_types)):
            rr = _rel_rms(fast_last_hidden[idx], nat_last_hidden[idx])
            ar = _abs_rms(fast_last_hidden[idx], nat_last_hidden[idx])
            per_layer_3a.append(
                {
                    "layer": idx,
                    "type": layer_types[idx],
                    "rel_rms": round(rr, 6),
                    "abs_rms": round(ar, 6),
                }
            )
            print(f"  L{idx:02d} ({layer_types[idx]:16s}): rel_rms={rr:.6f}  abs_rms={ar:.6f}", flush=True)

        # 3b: Per-position final hidden state relative RMS (every 512 tokens)
        per_pos_3b = []
        print("\n=== 3b. PER-POSITION FINAL HIDDEN STATE (every 512 tok) RELATIVE RMS ===", flush=True)
        for p in sample_pos:
            rr = _rel_rms(fast_final_pos_hidden[p], nat_final_pos[p])
            ar = _abs_rms(fast_final_pos_hidden[p], nat_final_pos[p])
            per_pos_3b.append({"pos": p, "rel_rms": round(rr, 6), "abs_rms": round(ar, 6)})
            print(f"  pos={p:5d}: rel_rms={rr:.6f}  abs_rms={ar:.6f}", flush=True)

        # 3c: Post-prefill states (ssm, conv, K, V)
        mamba_states_3c = []
        print("\n=== 3c. POST-PREFILL MAMBA STATES (ssm_state & conv_state) RELATIVE RMS ===", flush=True)
        for idx in sorted(nat_ssm.keys()):
            ssm_full = torch.cat([fr["ssm"][idx] for fr in fast_ranks], dim=1)
            # conv_state per rank has [x_shard, B_shard, C_shard]
            xs, Bs, Cs = [], [], []
            for fr in fast_ranks:
                x_sz, bc_sz = fr["mamba_meta"][idx]
                c_r = fr["conv"][idx]
                xs.append(c_r[:, :x_sz, :])
                Bs.append(c_r[:, x_sz : x_sz + bc_sz, :])
                Cs.append(c_r[:, x_sz + bc_sz : x_sz + 2 * bc_sz, :])
            conv_full = torch.cat([torch.cat(xs, dim=1), torch.cat(Bs, dim=1), torch.cat(Cs, dim=1)], dim=1)

            ssm_rr = _rel_rms(ssm_full, nat_ssm[idx])
            conv_rr = _rel_rms(conv_full, nat_conv[idx])
            mamba_states_3c.append(
                {"layer": idx, "ssm_rel_rms": round(ssm_rr, 6), "conv_rel_rms": round(conv_rr, 6)}
            )
            print(f"  L{idx:02d} (mamba): ssm_rel_rms={ssm_rr:.6f}  conv_rel_rms={conv_rr:.6f}", flush=True)

        attn_kv_3c = []
        print("\n=== 3c. POST-PREFILL ATTENTION KV CACHE RELATIVE RMS ===", flush=True)
        for idx in sorted(nat_k.keys()):
            k_full = torch.cat([fr["k"][idx] for fr in fast_ranks], dim=1)
            v_full = torch.cat([fr["v"][idx] for fr in fast_ranks], dim=1)
            k_rr = _rel_rms(k_full, nat_k[idx])
            v_rr = _rel_rms(v_full, nat_v[idx])
            attn_kv_3c.append({"layer": idx, "k_rel_rms": round(k_rr, 6), "v_rel_rms": round(v_rr, 6)})
            print(f"  L{idx:02d} (attn ): k_rel_rms={k_rr:.6f}  v_rel_rms={v_rr:.6f}", flush=True)

        out = {
            "prompt": "tech_logs_30k",
            "isl": isl,
            "seg_size": seg_size,
            "per_layer_3a": per_layer_3a,
            "per_pos_3b": per_pos_3b,
            "mamba_states_3c": mamba_states_3c,
            "attn_kv_3c": attn_kv_3c,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(out, indent=2) + "\n")
    dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["native_hf", "fast"], required=True)
    hf_home = os.environ.get("HF_HOME", "/mnt/data/hf_cache")
    parser.add_argument("--oracle-json", default=os.path.join(hf_home, "oracle_30k_3p.json"))
    parser.add_argument("--dump-prefix", default=os.path.join(hf_home, "bisect_native_30k"))
    parser.add_argument("--seg-size", type=int, default=8192)
    parser.add_argument("--prefill-chunk", type=int, default=2048)
    parser.add_argument("--output-json", default="bisect_30k_prefill.json")
    args = parser.parse_args()

    dist.init_process_group(backend="tpu")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("tpu")
    pin_rank_to_numa_physical_cores(rank=rank, world_size=world_size, cores_per_rank=16, numa_node=0)

    oracle = json.loads(Path(args.oracle_json).read_text())
    prompt_ids = oracle["prompts"][0]["prompt_ids"]
    assert oracle["prompts"][0]["name"] == "tech_logs_30k"

    if args.arm == "native_hf":
        run_native_hf_dump(prompt_ids, rank, world_size, device, args.dump_prefix, prefill_chunk=args.prefill_chunk)
    else:
        run_fast_bisect(prompt_ids, rank, world_size, device, args.dump_prefix, args.output_json, seg_size=args.seg_size)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
