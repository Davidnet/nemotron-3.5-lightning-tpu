"""Real Independent Control B (v3, 3,073 tokens): 100% unmodified native Hugging Face
NemotronHForCausalLM (uncompiled, eager, no Fast* modules, no TP sharding), pipeline-parallel
across 4 TPU v6e chips (13 native HF layers/chip, ~16.5 GB/chip) with dt-limit fix=(0.0, inf).

Evaluates BOTH on the exact 3,073 teacher-forced positions from --load-ref-tokens:
  1. Native HF Eager Precision.HIGHEST Oracle (use_cache=False)
  2. Real Independent Native HF Control B (use_cache=True step-by-step, default BF16)

Saves per-token oracle + Control B records and computes full Gate 1 v3 band (TF top-1,
mean/L1 router slot overlap, margin distribution incl. max and p99).
"""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import gc
import json
import os
import statistics
import time
from typing import Any

os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.nemotron_h.modeling_nemotron_h import (
    DynamicCache,
    create_causal_mask,
    create_recurrent_attention_mask,
)

from audit_parity_coverage import build_gate1_prompts, build_gate1_v3_prompts
import nemotron_fast_decode as nfd
from nemotron_fast_decode import pin_rank_to_numa_physical_cores

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def _highest_ctx():
    if hasattr(torch, "tpu") and hasattr(torch.tpu, "precision"):
        return torch.tpu.precision(torch.tpu.Precision.HIGHEST)
    return contextlib.nullcontext()


def _send_hidden_stage(
    hidden: torch.Tensor, src_rank: int, rank: int, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Bit-exact transfer of hidden_states from src_rank to all ranks via all_reduce(x + 0 + 0 + 0)."""
    buf = hidden.contiguous() if rank == src_rank else torch.zeros(shape, dtype=dtype, device=device)
    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
    return buf


class _StageDynamicCache(DynamicCache):
    """DynamicCache whose get_seq_length() stays synchronized across pipeline stages."""

    def __init__(self, config: Any):
        super().__init__(config=config)
        self._stage_seq_len = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._stage_seq_len

    def advance(self, n: int) -> None:
        self._stage_seq_len += n


class NativeHFPipelineStage:
    """Holds 13 unmodified native HF NemotronHBlock layers on one TPU chip."""

    def __init__(self, model: Any, rank: int, world_size: int, device: torch.device):
        assert world_size == 4
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.config = model.config
        self.hidden_size = int(model.config.hidden_size)
        n_layers = len(model.model.layers)
        assert n_layers % world_size == 0
        per_rank = n_layers // world_size
        self.layer_start = rank * per_rank
        self.layer_end = (rank + 1) * per_rank

        self.embeddings = model.model.embeddings.to(device) if rank == 0 else None
        self.norm_f = model.model.norm_f.to(device) if rank == world_size - 1 else None
        self.lm_head = model.lm_head.to(device) if rank == world_size - 1 else None

        self.local_layers: list[tuple[int, Any]] = []
        self.local_moe_layers: list[tuple[int, Any]] = []
        for idx in range(self.layer_start, self.layer_end):
            blk = model.model.layers[idx].to(device)
            self.local_layers.append((idx, blk))
            if hasattr(getattr(blk, "mixer", None), "gate"):
                self.local_moe_layers.append((idx, blk.mixer.gate))

        # Drop all non-local modules from CPU RAM immediately
        del model
        gc.collect()

    def forward_step(
        self,
        input_ids: torch.Tensor,
        cache: DynamicCache | None,
        use_cache: bool,
        past_seen_tokens: int,
        logits_slice_start: int | None = None,
    ) -> torch.Tensor | None:
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        shape = (bsz, seq_len, self.hidden_size)
        dtype = torch.bfloat16

        position_ids = (
            torch.arange(seq_len, dtype=torch.long, device=self.device) + past_seen_tokens
        ).unsqueeze(0)
        if seq_len > 1:
            # Explicit 4D bool causal mask covering all past + current KV positions.
            # Avoids create_causal_mask inspecting an unpopulated rank-0 cache layer on ranks 1..3
            # and prevents sdpa_attention_forward from falling back to is_causal with K/V truncation.
            q_pos = position_ids[0].unsqueeze(1)
            kv_pos = torch.arange(past_seen_tokens + seq_len, dtype=torch.long, device=self.device).unsqueeze(0)
            full_attn_mask: torch.Tensor | None = (kv_pos <= q_pos).view(1, 1, seq_len, past_seen_tokens + seq_len)
        else:
            full_attn_mask = None
        causal_mask_mapping = {
            "full_attention": full_attn_mask,
            "linear_attention": None,
        }

        if self.rank == 0:
            assert self.embeddings is not None
            h = self.embeddings(input_ids)
        else:
            h = torch.empty(shape, dtype=dtype, device=self.device)

        for stage in range(self.world_size):
            if stage > 0:
                h = _send_hidden_stage(h, stage - 1, self.rank, shape, dtype, self.device)
            if self.rank == stage:
                for _idx, blk in self.local_layers:
                    h = blk(
                        h,
                        attention_mask=causal_mask_mapping.get(blk.block_type),
                        position_ids=position_ids,
                        cache=cache,
                        use_cache=use_cache,
                    )

        if self.rank == self.world_size - 1:
            assert self.norm_f is not None and self.lm_head is not None
            h = self.norm_f(h)
            if logits_slice_start is not None:
                h = h[:, logits_slice_start:, :]
            return self.lm_head(h).float()
        return None


def _run_prompt_oracle(
    pipe: NativeHFPipelineStage, full_inp: torch.Tensor, isl: int
) -> tuple[torch.Tensor | None, dict[int, list[list[int]]]]:
    """Native HF eager Precision.HIGHEST chunked oracle (use_cache=False)."""
    local_routes: dict[int, list[list[int]]] = {}
    hooks = []
    for idx, gate in pipe.local_moe_layers:
        def _mk(layer_i: int):
            def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                # NemotronHTopkRouter.forward returns (router_logits, topk_weights, topk_indices)
                topk_idx = out[2]
                local_routes[layer_i] = topk_idx[isl - 1 :].detach().cpu().tolist()
            return _hk
        hooks.append(gate.register_forward_hook(_mk(idx)))
    try:
        with torch.inference_mode(), _highest_ctx():
            logits = pipe.forward_step(
                full_inp, cache=None, use_cache=False, past_seen_tokens=0, logits_slice_start=isl - 1
            )
            torch.accelerator.synchronize()
    finally:
        for h in hooks:
            h.remove()
    return (logits[0] if logits is not None else None), local_routes


def _run_prompt_ctrlb(
    pipe: NativeHFPipelineStage, prompt_ids: list[int], ref_toks: list[int], device: torch.device
) -> tuple[torch.Tensor | None, dict[int, list[list[int]]]]:
    """Real Independent Control B: native HF eager BF16, uncompiled, use_cache=True step-by-step."""
    isl = len(prompt_ids)
    osl = len(ref_toks)
    local_routes: dict[int, list[list[int]]] = {idx: [] for idx, _ in pipe.local_moe_layers}
    hooks = []
    for idx, gate in pipe.local_moe_layers:
        def _mk(layer_i: int):
            def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                topk_idx = out[2]
                local_routes[layer_i].append(topk_idx[-1].detach().cpu().tolist())
            return _hk
        hooks.append(gate.register_forward_hook(_mk(idx)))

    cache = _StageDynamicCache(config=pipe.config)
    step_logits: list[torch.Tensor] = []
    try:
        with torch.inference_mode():
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            lg0 = pipe.forward_step(inp, cache=cache, use_cache=True, past_seen_tokens=0, logits_slice_start=isl - 1)
            cache.advance(isl)
            if lg0 is not None:
                step_logits.append(lg0[0, -1, :])

            for step_i in range(osl - 1):
                tok_t = torch.tensor([[ref_toks[step_i]]], dtype=torch.long, device=device)
                lg = pipe.forward_step(
                    tok_t, cache=cache, use_cache=True, past_seen_tokens=isl + step_i, logits_slice_start=0
                )
                cache.advance(1)
                if lg is not None:
                    step_logits.append(lg[0, -1, :])
            torch.accelerator.synchronize()
    finally:
        for h in hooks:
            h.remove()

    return (torch.stack(step_logits, dim=0) if step_logits else None), local_routes


def _gather_routes_to_last_rank(
    local_routes: dict[int, list[list[int]]], world_size: int
) -> dict[int, list[list[int]]]:
    gathered: list[dict[int, list[list[int]]]] = [None] * world_size  # type: ignore[list-item]
    dist.all_gather_object(gathered, local_routes)
    merged: dict[int, list[list[int]]] = {}
    for d in gathered:
        merged.update(d)
    return merged


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["v2", "v3"], default="v3")
    parser.add_argument("--load-ref-tokens", required=True)
    parser.add_argument("--output-json", default="v3_native_hf_ctrlb.json")
    args = parser.parse_args()

    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("tpu")
    pin_rank_to_numa_physical_cores(rank=rank, world_size=world_size, cores_per_rank=16, numa_node=0)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    dt_limit_info = nfd.apply_nemotron_h_dt_limit_fix(model)
    moe_layer_indices = [
        idx for idx, blk in enumerate(model.model.layers) if hasattr(getattr(blk, "mixer", None), "gate")
    ]
    native_class_names = sorted({type(blk.mixer).__name__ for blk in model.model.layers})
    lm_head_cls = type(model.lm_head).__name__
    if rank == 0:
        print(
            f"[rank 0] Native HF 4-stage pipeline: mixers={native_class_names}, lm_head={lm_head_cls}, "
            f"moe_layers={len(moe_layer_indices)}, dt_limit_fix={dt_limit_info['confirmed_0_inf']}",
            flush=True,
        )

    pipe = NativeHFPipelineStage(model, rank=rank, world_size=world_size, device=device)
    prompts = build_gate1_v3_prompts(tokenizer) if args.suite == "v3" else build_gate1_prompts(tokenizer, 2048)
    saved_ref = json.load(open(args.load_ref_tokens))
    ref_outputs = [saved_ref[p["name"]] for p in prompts]

    # Accumulate metrics on rank == world_size - 1 (where logits live)
    num_moe = len(moe_layer_indices)
    total_steps = 0
    top1_matches = 0
    max_abs_diff = 0.0
    prompt_rms_diffs: list[float] = []
    flips: list[dict[str, Any]] = []
    token_records: list[list[Any]] = []
    layer_exact = [0] * num_moe
    layer_slot_ov = [0] * num_moe
    per_prompt: dict[str, dict[str, Any]] = {}

    t_all = time.perf_counter()
    for p_idx, (p, ref_toks) in enumerate(zip(prompts, ref_outputs)):
        tp0 = time.perf_counter()
        isl = p["isl"]
        osl = p["osl"]
        full_inp = torch.tensor([p["input_ids"] + ref_toks[:-1]], dtype=torch.long, device=device)

        ref_logits, ref_routes_loc = _run_prompt_oracle(pipe, full_inp, isl=isl)
        ref_routes_map = _gather_routes_to_last_rank(ref_routes_loc, world_size)

        cb_logits, cb_routes_loc = _run_prompt_ctrlb(pipe, p["input_ids"], ref_toks, device=device)
        cb_routes_map = _gather_routes_to_last_rank(cb_routes_loc, world_size)

        if rank == world_size - 1:
            assert ref_logits is not None and cb_logits is not None
            diff = (cb_logits - ref_logits).abs()
            p_max = float(diff.max().item())
            p_rms = float(torch.sqrt((diff * diff).mean()).item())
            max_abs_diff = max(max_abs_diff, p_max)
            prompt_rms_diffs.append(p_rms)

            ref_top2 = torch.topk(ref_logits, k=2, dim=-1)
            ref_top1 = ref_top2.indices[:, 0].cpu().tolist()
            ref_margins = (ref_top2.values[:, 0] - ref_top2.values[:, 1]).cpu().tolist()
            cb_top1 = cb_logits.argmax(dim=-1).cpu().tolist()

            p_matches = 0
            for s in range(osl):
                total_steps += 1
                r_tok = int(ref_top1[s])
                c_tok = int(cb_top1[s])
                m_val = round(float(ref_margins[s]), 6)
                token_records.append([p["name"], s, r_tok, c_tok, m_val])
                if c_tok == r_tok:
                    top1_matches += 1
                    p_matches += 1
                else:
                    flips.append(
                        {"prompt": p["name"], "step": s, "eager_tok": r_tok, "arm_tok": c_tok, "margin": m_val}
                    )

            p_l_exact = [0] * num_moe
            p_l_ov = [0] * num_moe
            for li, m_idx in enumerate(moe_layer_indices):
                rr = ref_routes_map[m_idx]
                cr = cb_routes_map[m_idx]
                for s in range(osl):
                    r_set = set(rr[s])
                    c_set = set(cr[s])
                    ov = len(r_set & c_set)
                    layer_slot_ov[li] += ov
                    p_l_ov[li] += ov
                    if ov == 6 and len(r_set) == len(c_set):
                        layer_exact[li] += 1
                        p_l_exact[li] += 1

            per_prompt[p["name"]] = {
                "tokens": osl,
                "tf_top1_matches": f"{p_matches}/{osl}",
                "tf_top1_pct": round(100.0 * p_matches / osl, 3),
                "num_flips": osl - p_matches,
                "logit_rms_diff": round(p_rms, 5),
                "logit_max_abs_diff": round(p_max, 5),
                "l1_exact_6of6_pct": round(100.0 * p_l_exact[0] / osl, 3),
                "l1_slot_overlap_pct": round(100.0 * p_l_ov[0] / (osl * 6), 3),
                "mean_exact_6of6_pct": round(statistics.mean(100.0 * c / osl for c in p_l_exact), 3),
                "mean_slot_overlap_pct": round(statistics.mean(100.0 * c / (osl * 6) for c in p_l_ov), 3),
            }
            print(
                f"[rank {rank}] Completed {p_idx+1}/{len(prompts)} ({p['name']}, isl={isl}, osl={osl}) "
                f"in {time.perf_counter()-tp0:.1f}s | TF={p_matches}/{osl} ({per_prompt[p['name']]['tf_top1_pct']}%)",
                flush=True,
            )

        del ref_logits, cb_logits
        gc.collect()

    if rank == world_size - 1:
        margins_sorted = sorted(f["margin"] for f in flips)
        per_layer = []
        for li, m_idx in enumerate(moe_layer_indices):
            per_layer.append(
                {
                    "moe_slot": li,
                    "model_layer": m_idx,
                    "exact_top6_set_pct": round(100.0 * layer_exact[li] / total_steps, 3),
                    "slot_overlap_pct": round(100.0 * layer_slot_ov[li] / (total_steps * 6), 3),
                }
            )
        exact_pcts = [row["exact_top6_set_pct"] for row in per_layer]
        slot_pcts = [row["slot_overlap_pct"] for row in per_layer]

        arm_summary = {
            "arm": "native_hf_control_b_unsharded_eager_bf16",
            "total_tf_tokens": total_steps,
            "tf_top1_matches": f"{top1_matches}/{total_steps}",
            "tf_top1_pct": round(100.0 * top1_matches / total_steps, 3),
            "num_flips": len(flips),
            "logit_mean_rms_diff": round(statistics.mean(prompt_rms_diffs), 5),
            "logit_max_abs_diff": round(max_abs_diff, 5),
            "flip_margin_stats": {
                "count": len(margins_sorted),
                "min": margins_sorted[0] if margins_sorted else 0.0,
                "p50": round(_percentile(margins_sorted, 0.50), 6),
                "p90": round(_percentile(margins_sorted, 0.90), 6),
                "p95": round(_percentile(margins_sorted, 0.95), 6),
                "p99": round(_percentile(margins_sorted, 0.99), 6),
                "max": margins_sorted[-1] if margins_sorted else 0.0,
            },
            "margin_exact_counts": {f"{k:.4f}": v for k, v in sorted(Counter(margins_sorted).items())},
            "router_top6_summary": {
                "mean_exact_top6_set_pct": round(statistics.mean(exact_pcts), 3),
                "min_exact_top6_set_pct": round(min(exact_pcts), 3),
                "mean_slot_overlap_pct": round(statistics.mean(slot_pcts), 3),
                "min_slot_overlap_pct": round(min(slot_pcts), 3),
                "l1_exact_top6_set_pct": per_layer[0]["exact_top6_set_pct"],
                "l1_slot_overlap_pct": per_layer[0]["slot_overlap_pct"],
            },
            "per_layer_router_top6": per_layer,
            "per_prompt": per_prompt,
            "flips": flips,
            "token_records": token_records,
        }
        res = {
            "suite": args.suite,
            "num_prompts": len(prompts),
            "total_tf_tokens": total_steps,
            "native_hf_mixers": native_class_names,
            "native_hf_lm_head": lm_head_cls,
            "dt_limit_fix": dt_limit_info,
            "elapsed_s": round(time.perf_counter() - t_all, 1),
            "arms": {"native_hf_control_b": arm_summary},
        }
        print("\n=== NATIVE_HF_CONTROL_B_SUMMARY ===", flush=True)
        print(
            f"  native_hf_control_b: TF_top1={arm_summary['tf_top1_matches']} ({arm_summary['tf_top1_pct']}%), "
            f"rms={arm_summary['logit_mean_rms_diff']}, L1_slot={per_layer[0]['slot_overlap_pct']}%, "
            f"mean_slot={arm_summary['router_top6_summary']['mean_slot_overlap_pct']}%, "
            f"flip_margins={arm_summary['flip_margin_stats']}",
            flush=True,
        )
        with open(args.output_json, "w") as f:
            json.dump(res, f, indent=2)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
