"""30K Long-Context Parity Check (3 prompts x 256 tokens = 768 tokens):
  1. --arm oracle_and_native_bf16 :
     - Oracle: native HF eager, Precision.HIGHEST, dt-limit fix=(0.0, inf), 2048-tok causal
       chunks through _StageDynamicCache (single-call use_cache=False at 30K requires ~115 GB
       FP32 attention matrix on 1 chip, >32 GB v6e HBM). Generates 256 greedy tokens per prompt
       and records full-vocab logits + all 23 MoE layers' top-6 router indices.
     - Native HF BF16 control: same 4-stage native HF eager model, default BF16 precision,
       dt-limit fix=(0.0, inf), teacher-forced on the oracle's exact 256 positions per prompt,
       recording logits + all 23 MoE layers' top-6 router indices and scoring vs oracle.
  2. --arm fast :
     - NemotronFastDecoder(max_cache_len=32768) with current production defaults
       (NEMOTRON_PREFILL_HIGHEST=0, NEMOTRON_PREFILL_AR_BF16=1, sparse MoE prefill),
       teacher-forced on the same 3x256=768 positions, recording logits + all 23 MoE layers'
       top-6 router indices, scoring vs oracle, and computing paired McNemar vs native HF BF16.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
from pathlib import Path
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

import nemotron_fast_decode as nfd
from nemotron_fast_decode import (
    FastTPNemotronHMoE,
    NemotronFastDecoder,
    pin_rank_to_numa_physical_cores,
    shard_nemotron_h_experts_fast,
)
from eval_longctx_32k import build_30k_prompt_ids
from run_native_hf_ctrlb import NativeHFPipelineStage, _StageDynamicCache

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def _highest_ctx():
    if hasattr(torch, "tpu") and hasattr(torch.tpu, "precision"):
        return torch.tpu.precision(torch.tpu.Precision.HIGHEST)
    return contextlib.nullcontext()


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 5)


def _exact_mcnemar_p(n10: int, n01: int) -> float:
    n_disc = n10 + n01
    if n_disc == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
    return round(min(1.0, 2.0 * tail), 6)


def _wrap_to_target_isl(tokenizer: Any, body: str, question: str, target_isl: int) -> list[int]:
    q_ids = tokenizer(question, add_special_tokens=False)["input_ids"]
    body_ids = tokenizer(body, add_special_tokens=False)["input_ids"]
    probe_wrap = tokenizer.apply_chat_template(
        [{"role": "user", "content": "PLACEHOLDER"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    wrap_overhead = len(tokenizer(probe_wrap, return_tensors=None)["input_ids"]) - 1
    need_body = max(128, target_isl - len(q_ids) - wrap_overhead)
    while len(body_ids) < need_body:
        body_ids = body_ids + body_ids
    trimmed_body = tokenizer.decode(body_ids[:need_body], skip_special_tokens=True)
    full_chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": trimmed_body + question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tokenizer(full_chat, return_tensors=None)["input_ids"]
    return ids[:target_isl]


def build_three_30k_prompts(tokenizer: Any, target_isl: int = 30000) -> list[dict[str, Any]]:
    """Build 3 distinct ~30K prompts:
      0. tech_logs_30k     : exact same ISL=29,998 prompt from eval_longctx_32k.py
      1. codebase_audit_30k: Python distributed systems modules + bug/architecture analysis
      2. research_report_30k: climate & energy-grid engineering report + quantitative synthesis
    """
    # Prompt 0: exact same prompt as eval_longctx_32k.py
    p0_ids = build_30k_prompt_ids(tokenizer, target_isl=target_isl)

    # Prompt 1: multi-module Python systems codebase
    code_blocks = []
    for i in range(1, 550):
        code_blocks.append(
            f"# module_{i:03d}.py\n"
            f"class PartitionRouter{i}:\n"
            f"    def __init__(self, shards: int = {(i % 8) + 2}, timeout_ms: int = {100 + (i * 7) % 400}):\n"
            f"        self.shards = shards\n"
            f"        self.timeout_ms = timeout_ms\n"
            f"        self.inflight = {{}}\n"
            f"        self.retry_budget = {(i % 5) + 1}\n\n"
            f"    def route_key(self, tenant_id: str, seq: int) -> int:\n"
            f"        h = (hash(tenant_id) ^ (seq * 2654435761)) & 0xFFFFFFFF\n"
            f"        return h % self.shards\n\n"
            f"    def mark_complete(self, req_id: str, latency_ms: float) -> bool:\n"
            f"        entry = self.inflight.pop(req_id, None)\n"
            f"        if entry is None:\n"
            f"            return False\n"
            f"        return latency_ms <= self.timeout_ms\n\n"
        )
        if i == 271:
            code_blocks.append(
                "# CRITICAL_PATCH_NOTE: In PartitionRouter271, route_key uses Python's randomized\n"
                "# hash(tenant_id) which differs across worker processes unless PYTHONHASHSEED is fixed.\n"
                "# Production incident INC-8842 occurred on 2026-10-14 due to split-brain routing on shard 3.\n"
                "# Approved replacement: hashlib.blake2b(tenant_id.encode(), digest_size=8).\n\n"
            )
    p1_question = (
        "\n\nBased on the Python modules above, identify the incident ID and root cause documented "
        "in PartitionRouter271, state the approved replacement hash function, and explain why "
        "cross-process hash inconsistency causes split-brain routing in stateful sharded services."
    )
    p1_ids = _wrap_to_target_isl(tokenizer, "".join(code_blocks), p1_question, target_isl)

    # Prompt 2: scientific / energy-grid engineering report
    report_blocks = []
    regions = ["Nordic-North", "Iberia-West", "Alpine-Central", "Baltic-South", "Celtic-East"]
    for i in range(1, 650):
        reg = regions[i % len(regions)]
        cap_mw = 420 + (i * 19) % 850
        curtail = round(1.2 + ((i * 13) % 47) * 0.1, 1)
        report_blocks.append(
            f"Dispatch Bulletin {i:03d} ({reg}): Interconnector telemetry recorded {cap_mw} MW "
            f"of renewable generation with {curtail}% curtailment during peak ramp intervals. "
            f"Battery energy storage units maintained frequency within 49.94–50.06 Hz while "
            f"synchronous condensers supplied inertia across 400 kV transmission corridors.\n"
        )
        if i == 418:
            report_blocks.append(
                "SPECIAL AUDIT FINDING #904: Substation Valais-North recorded a transformer thermal "
                "derating of 18.5% at 17:40 CET, triggering a 312 MW reserve activation from the "
                "Cleuson-Dixence pumped-hydro complex under Emergency Protocol E-12.\n"
            )
    p2_question = (
        "\n\nFrom the dispatch bulletins above, report the exact details of Special Audit Finding #904 "
        "(substation, thermal derating percentage, reserve activation MW, facility, and protocol) "
        "and explain how pumped-hydro storage and battery units complement each other during grid ramps."
    )
    p2_ids = _wrap_to_target_isl(tokenizer, "".join(report_blocks), p2_question, target_isl)

    return [
        {"name": "tech_logs_30k", "prompt_ids": p0_ids},
        {"name": "codebase_audit_30k", "prompt_ids": p1_ids},
        {"name": "research_report_30k", "prompt_ids": p2_ids},
    ]


def _gather_routes_to_last_rank(
    local_routes: dict[int, list[list[int]]], world_size: int
) -> dict[int, list[list[int]]]:
    gathered: list[dict[int, list[list[int]]]] = [None] * world_size  # type: ignore[list-item]
    dist.all_gather_object(gathered, local_routes)
    merged: dict[int, list[list[int]]] = {}
    for d in gathered:
        merged.update(d)
    return merged


def _run_native_hf_prompt(
    stage: NativeHFPipelineStage,
    prompt_ids: list[int],
    osl: int,
    rank: int,
    world_size: int,
    device: torch.device,
    use_highest: bool,
    ref_tokens: list[int] | None = None,
    prefill_chunk: int = 2048,
) -> tuple[torch.Tensor | None, list[int], list[float], dict[int, list[list[int]]]]:
    """Run one ~30K prompt on NativeHFPipelineStage (chunked through _StageDynamicCache).
    If ref_tokens is None: greedy generation (oracle mode).
    If ref_tokens is given: teacher-forced on ref_tokens (control mode).
    Returns (logits[osl, V] on last rank else None, pred_tokens[osl], margins[osl], merged_routes_on_last_rank).
    """
    isl = len(prompt_ids)
    local_routes: dict[int, list[list[int]]] = {idx: [] for idx, _ in stage.local_moe_layers}
    record_flag = [False]
    hooks = []
    for idx, gate in stage.local_moe_layers:
        def _mk(layer_i: int):
            def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                if record_flag[0]:
                    topk_idx = out[2]
                    local_routes[layer_i].append(topk_idx[-1].detach().cpu().tolist())
            return _hk
        hooks.append(gate.register_forward_hook(_mk(idx)))

    cache = _StageDynamicCache(stage.config)
    logits_list: list[torch.Tensor] = []
    pred_tokens: list[int] = []
    margins: list[float] = []
    ctx = _highest_ctx() if use_highest else contextlib.nullcontext()

    try:
        with torch.inference_mode(), ctx:
            seen = 0
            while seen < isl:
                end = min(seen + prefill_chunk, isl)
                is_last = end == isl
                record_flag[0] = is_last
                chunk_inp = torch.tensor([prompt_ids[seen:end]], dtype=torch.long, device=device)
                logits = stage.forward_step(
                    chunk_inp,
                    cache=cache,
                    use_cache=True,
                    past_seen_tokens=seen,
                    logits_slice_start=(end - seen - 1) if is_last else None,
                )
                cache.advance(end - seen)
                seen = end

            # Step 0 (from last prefill token)
            if rank == world_size - 1:
                assert logits is not None
                lg = logits[0, -1, :].float()
                top2 = torch.topk(lg, k=2)
                tok = int(top2.indices[0].item())
                margin = float((top2.values[0] - top2.values[1]).item())
                logits_list.append(lg.to(torch.bfloat16).cpu())
                pred_tokens.append(tok)
                margins.append(round(margin, 5))
                tok_t = torch.tensor([tok], dtype=torch.int32, device=device)
            else:
                tok_t = torch.zeros((1,), dtype=torch.int32, device=device)
            dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
            next_tok = int(tok_t.item()) if ref_tokens is None else ref_tokens[0]

            # Steps 1..osl-1
            record_flag[0] = True
            for step in range(1, osl):
                step_inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                logits = stage.forward_step(
                    step_inp,
                    cache=cache,
                    use_cache=True,
                    past_seen_tokens=isl + step - 1,
                    logits_slice_start=0,
                )
                cache.advance(1)
                if rank == world_size - 1:
                    assert logits is not None
                    lg = logits[0, -1, :].float()
                    top2 = torch.topk(lg, k=2)
                    tok = int(top2.indices[0].item())
                    margin = float((top2.values[0] - top2.values[1]).item())
                    logits_list.append(lg.to(torch.bfloat16).cpu())
                    pred_tokens.append(tok)
                    margins.append(round(margin, 5))
                    tok_t = torch.tensor([tok], dtype=torch.int32, device=device)
                else:
                    tok_t = torch.zeros((1,), dtype=torch.int32, device=device)
                dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
                next_tok = int(tok_t.item()) if ref_tokens is None else ref_tokens[step]

            torch.accelerator.synchronize()
    finally:
        for h in hooks:
            h.remove()
        del cache

    merged_routes = _gather_routes_to_last_rank(local_routes, world_size)
    stacked_logits = torch.stack(logits_list, dim=0) if logits_list else None
    return stacked_logits, pred_tokens, margins, merged_routes


def _score_arm_vs_oracle(
    arm_name: str,
    prompts_oracle: list[dict[str, Any]],
    oracle_logits_by_prompt: dict[str, torch.Tensor],
    arm_preds_by_prompt: dict[str, list[int]],
    arm_logits_by_prompt: dict[str, torch.Tensor],
    arm_routes_by_prompt: dict[str, dict[int, list[list[int]]]],
    moe_layer_indices: list[int],
) -> dict[str, Any]:
    num_moe = len(moe_layer_indices)
    total_steps = 0
    total_matches = 0
    layer_exact = [0] * num_moe
    layer_slot_ov = [0] * num_moe
    all_flips: list[dict[str, Any]] = []
    prompt_rms_list: list[float] = []
    max_abs_all = 0.0
    per_prompt: dict[str, dict[str, Any]] = {}
    token_records: list[dict[str, Any]] = []

    for po in prompts_oracle:
        pname = po["name"]
        ref_toks: list[int] = po["oracle_tokens"]
        ref_margins: list[float] = po["oracle_margins"]
        ref_routes: dict[str, list[list[int]]] = po["oracle_routes"]
        osl = len(ref_toks)
        arm_toks = arm_preds_by_prompt[pname]
        arm_routes = arm_routes_by_prompt[pname]

        ref_lg = oracle_logits_by_prompt[pname].float()
        arm_lg = arm_logits_by_prompt[pname].float()
        diff = (arm_lg - ref_lg).abs()
        step_rms_t = torch.sqrt((diff * diff).mean(dim=-1))
        step_rms = [round(float(x), 5) for x in step_rms_t.tolist()]
        p_rms = float(step_rms_t.mean().item())
        p_max = float(diff.max().item())
        prompt_rms_list.append(p_rms)
        max_abs_all = max(max_abs_all, p_max)

        p_matches = 0
        p_flips = []
        for s in range(osl):
            ok = arm_toks[s] == ref_toks[s]
            total_steps += 1
            if ok:
                total_matches += 1
                p_matches += 1
            else:
                fl = {
                    "prompt": pname,
                    "step": s,
                    "oracle_tok": ref_toks[s],
                    "arm_tok": arm_toks[s],
                    "margin": ref_margins[s],
                }
                all_flips.append(fl)
                p_flips.append(fl)
            token_records.append(
                {
                    "prompt": pname,
                    "step": s,
                    "oracle_tok": ref_toks[s],
                    "arm_tok": arm_toks[s],
                    "match": ok,
                    "margin": ref_margins[s],
                }
            )

        p_l_exact = [0] * num_moe
        p_l_ov = [0] * num_moe
        for li, m_idx in enumerate(moe_layer_indices):
            rr = ref_routes[str(m_idx)]
            cr = arm_routes[m_idx]
            assert len(rr) == osl and len(cr) == osl, (
                f"Route len mismatch layer {m_idx}: oracle={len(rr)}, arm={len(cr)}, osl={osl}"
            )
            for s in range(osl):
                r_set = set(rr[s])
                c_set = set(cr[s])
                ov = len(r_set & c_set)
                layer_slot_ov[li] += ov
                p_l_ov[li] += ov
                if ov == 6 and len(r_set) == len(c_set):
                    layer_exact[li] += 1
                    p_l_exact[li] += 1

        p_margins = sorted(f["margin"] for f in p_flips)
        per_prompt[pname] = {
            "isl": po["isl"],
            "osl": osl,
            "tf_top1_matches": f"{p_matches}/{osl}",
            "tf_top1_pct": round(100.0 * p_matches / osl, 3),
            "num_flips": len(p_flips),
            "flip_margin_p50": _percentile(p_margins, 0.50),
            "flip_margin_p99": _percentile(p_margins, 0.99),
            "flip_margin_max": round(p_margins[-1], 5) if p_margins else 0.0,
            "logit_rms_diff": round(p_rms, 5),
            "logit_step0_rms_diff": step_rms[0],
            "logit_rms_by_bin_32": {
                f"{b*32:03d}-{b*32+31:03d}": round(statistics.mean(step_rms[b*32:(b+1)*32]), 5)
                for b in range(osl // 32)
            },
            "logit_per_step_rms": step_rms,
            "logit_max_abs_diff": round(p_max, 5),
            "l1_slot_overlap_pct": round(100.0 * p_l_ov[0] / (osl * 6), 3),
            "l1_exact_6of6_pct": round(100.0 * p_l_exact[0] / osl, 3),
            "mean_slot_overlap_pct": round(statistics.mean(100.0 * c / (osl * 6) for c in p_l_ov), 3),
            "mean_exact_6of6_pct": round(statistics.mean(100.0 * c / osl for c in p_l_exact), 3),
        }

    margins_sorted = sorted(f["margin"] for f in all_flips)
    per_layer = [
        {
            "moe_slot": li,
            "model_layer": m_idx,
            "slot_overlap_pct": round(100.0 * layer_slot_ov[li] / (total_steps * 6), 3),
            "exact_top6_set_pct": round(100.0 * layer_exact[li] / total_steps, 3),
        }
        for li, m_idx in enumerate(moe_layer_indices)
    ]
    return {
        "arm": arm_name,
        "total_tokens": total_steps,
        "tf_top1_matches": f"{total_matches}/{total_steps}",
        "tf_top1_pct": round(100.0 * total_matches / total_steps, 3),
        "num_flips": len(all_flips),
        "flip_margin_p50": _percentile(margins_sorted, 0.50),
        "flip_margin_p90": _percentile(margins_sorted, 0.90),
        "flip_margin_p99": _percentile(margins_sorted, 0.99),
        "flip_margin_max": round(margins_sorted[-1], 5) if margins_sorted else 0.0,
        "flip_margins_all": margins_sorted,
        "logit_mean_rms_diff": round(statistics.mean(prompt_rms_list), 5),
        "logit_step0_mean_rms_diff": round(
            statistics.mean(v["logit_step0_rms_diff"] for v in per_prompt.values()), 5
        ),
        "logit_rms_by_bin_32": {
            bk: round(statistics.mean(v["logit_rms_by_bin_32"][bk] for v in per_prompt.values()), 5)
            for bk in next(iter(per_prompt.values()))["logit_rms_by_bin_32"].keys()
        },
        "logit_max_abs_diff": round(max_abs_all, 5),
        "l1_slot_overlap_pct": per_layer[0]["slot_overlap_pct"],
        "l1_exact_6of6_pct": per_layer[0]["exact_top6_set_pct"],
        "mean_slot_overlap_pct": round(statistics.mean(x["slot_overlap_pct"] for x in per_layer), 3),
        "mean_exact_6of6_pct": round(statistics.mean(x["exact_top6_set_pct"] for x in per_layer), 3),
        "per_prompt": per_prompt,
        "per_layer": per_layer,
        "flips": all_flips,
        "token_records": token_records,
    }


def _build_fast_prefill_8192_and_routes(decoder: NemotronFastDecoder, seg_len: int = 8192):
    """Compiled prefill segment (seg_len=8192 or 2048) using exact production FastTPNemotronHMoE.forward
    while also returning each MoE layer's int32[6] topk_indices at last_idx."""
    spmd_dec = (
        torch.tpu.distributed.spmd_safe
        if (hasattr(torch, "tpu") and hasattr(torch.tpu, "distributed"))
        else None
    )

    seg_pos_buf = torch.arange(seg_len, dtype=torch.long, device=decoder.device)

    def _raw(
        seg_tokens: torch.Tensor,
        seg_start: torch.Tensor,
        valid_len: torch.Tensor,
        *states: torch.Tensor,
    ):
        na = decoder.num_attn_layers
        nm = decoder.num_mamba_layers
        k_in = states[0:na]
        v_in = states[na : 2 * na]
        conv_in = states[2 * na : 2 * na + nm]
        ssm_in = states[2 * na + nm : 2 * na + 2 * nm]

        k_out: list[torch.Tensor] = [None] * na  # type: ignore[list-item]
        v_out: list[torch.Tensor] = [None] * na  # type: ignore[list-item]
        conv_out_list: list[torch.Tensor] = [None] * nm  # type: ignore[list-item]
        ssm_out_list: list[torch.Tensor] = [None] * nm  # type: ignore[list-item]
        moe_routes: list[torch.Tensor] = []

        seg_pos = seg_pos_buf
        global_q_pos = seg_start + seg_pos
        tok_valid = seg_pos < valid_len
        is_first_seg = seg_start == 0
        is_first_conv = is_first_seg.view(1, 1, 1)
        is_first_ssm = is_first_seg.view(1, 1, 1, 1)
        write_positions = global_q_pos.clamp(0, decoder.max_cache_len - 1)
        valid_kv = (decoder.pos_arange.unsqueeze(0) <= global_q_pos.unsqueeze(1)) & (
            decoder.pos_arange.unsqueeze(0) < (seg_start + valid_len)
        )
        attn_mask_bool = valid_kv.view(1, 1, seg_len, decoder.max_cache_len)
        last_idx = (valid_len - 1).clamp(0, seg_len - 1)

        hidden_states = decoder.model.model.embeddings(seg_tokens)
        for idx, blk in enumerate(decoder.model.model.layers):
            residual = hidden_states
            normed = blk.norm(hidden_states.to(dtype=blk.norm.weight.dtype))
            btype = blk.block_type
            if btype == "linear_attention":
                slot = decoder.mamba_layer_to_slot[idx]
                c_in = torch.where(is_first_conv, torch.zeros_like(conv_in[slot]), conv_in[slot])
                s_in = torch.where(is_first_ssm, torch.zeros_like(ssm_in[slot]), ssm_in[slot])
                out, nc, ns = decoder._mamba_prefill_segment_layer(
                    idx, blk.mixer, normed, c_in, s_in, tok_valid, valid_len, seg_size=seg_len
                )
                conv_out_list[slot] = nc
                ssm_out_list[slot] = ns
            elif btype == "full_attention":
                slot = decoder.attn_layer_to_slot[idx]
                out, nk, nv = decoder._attn_prefill_segment_layer(
                    blk.mixer, normed, k_in[slot], v_in[slot], write_positions, tok_valid, attn_mask_bool, seg_size=seg_len
                )
                k_out[slot] = nk
                v_out[slot] = nv
            else:
                mixer = blk.mixer
                assert isinstance(mixer, FastTPNemotronHMoE)
                _, _, topk_indices = nfd._route_exact_fp32(mixer.gate, normed)
                moe_routes.append(topk_indices.index_select(0, last_idx).to(torch.int32).reshape(-1))
                out = mixer(normed)
            hidden_states = residual + out

        last_hidden = hidden_states.index_select(1, last_idx)
        last_hidden = decoder.model.model.norm_f(last_hidden)
        return (last_hidden, *k_out, *v_out, *conv_out_list, *ssm_out_list, *moe_routes)

    if spmd_dec is not None:
        _raw = spmd_dec(_raw)
    return torch.compile(_raw, backend="tpu", dynamic=False, fullgraph=True)


def _build_fast_decode_and_routes(decoder: NemotronFastDecoder):
    """Compiled T=1 decode step using exact production FastTPNemotronHMoE decode path
    while also returning each MoE layer's int32[6] topk_indices."""
    spmd_dec = (
        torch.tpu.distributed.spmd_safe
        if (hasattr(torch, "tpu") and hasattr(torch.tpu, "distributed"))
        else None
    )

    def _raw(token_id: torch.Tensor, cache_pos: torch.Tensor, *states: torch.Tensor):
        na = decoder.num_attn_layers
        nm = decoder.num_mamba_layers
        k_in = states[0:na]
        v_in = states[na : 2 * na]
        conv_in = states[2 * na : 2 * na + nm]
        ssm_in = states[2 * na + nm : 2 * na + 2 * nm]

        k_out: list[torch.Tensor] = [None] * na  # type: ignore[list-item]
        v_out: list[torch.Tensor] = [None] * na  # type: ignore[list-item]
        conv_out_list: list[torch.Tensor] = [None] * nm  # type: ignore[list-item]
        ssm_out_list: list[torch.Tensor] = [None] * nm  # type: ignore[list-item]
        moe_routes: list[torch.Tensor] = []

        hidden_states = decoder.model.model.embeddings(token_id)
        safe_cache_pos = cache_pos.clamp(0, decoder.max_cache_len - 1)
        valid = decoder.pos_arange <= safe_cache_pos
        attn_mask = torch.where(
            valid,
            torch.zeros(1, dtype=hidden_states.dtype, device=hidden_states.device),
            torch.full((1,), -1e9, dtype=hidden_states.dtype, device=hidden_states.device),
        ).view(1, 1, 1, decoder.max_cache_len)

        for idx, blk in enumerate(decoder.model.model.layers):
            residual = hidden_states
            normed = blk.norm(hidden_states.to(dtype=blk.norm.weight.dtype))
            btype = blk.block_type
            if btype == "linear_attention":
                slot = decoder.mamba_layer_to_slot[idx]
                out, nc, ns = decoder._mamba_decode_layer(
                    idx, blk.mixer, normed, conv_in[slot], ssm_in[slot]
                )
                conv_out_list[slot] = nc
                ssm_out_list[slot] = ns
            elif btype == "full_attention":
                slot = decoder.attn_layer_to_slot[idx]
                out, nk, nv = decoder._attn_decode_layer(
                    blk.mixer, normed, k_in[slot], v_in[slot], cache_pos, attn_mask
                )
                k_out[slot] = nk
                v_out[slot] = nv
            else:
                mixer = blk.mixer
                assert isinstance(mixer, FastTPNemotronHMoE)
                _, _, topk_indices = nfd._route_exact_fp32(mixer.gate, normed)
                moe_routes.append(topk_indices.to(torch.int32).reshape(-1))
                out = mixer(normed)
            hidden_states = residual + out

        hidden_states = decoder.model.model.norm_f(hidden_states)
        logits = decoder.model.lm_head(hidden_states)
        next_pos = cache_pos + decoder._one_pos
        return (logits, next_pos, *k_out, *v_out, *conv_out_list, *ssm_out_list, *moe_routes)

    if spmd_dec is not None:
        _raw = spmd_dec(_raw)
    return torch.compile(_raw, backend="tpu", dynamic=False, fullgraph=True)


def run_oracle_and_native_bf16(
    target_isl: int,
    osl: int,
    rank: int,
    world_size: int,
    device: torch.device,
    oracle_json: str,
    oracle_logits_pt: str,
    native_bf16_json: str,
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    prompts = build_three_30k_prompts(tokenizer, target_isl=target_isl)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    dt_info = nfd.apply_nemotron_h_dt_limit_fix(model)
    assert dt_info["confirmed_0_inf"], f"dt_limit_fix failed: {dt_info}"
    moe_layer_indices = [i for i, b in enumerate(model.model.layers) if b.block_type == "moe"]
    stage = NativeHFPipelineStage(model, rank=rank, world_size=world_size, device=device)
    del model
    gc.collect()

    prompts_oracle: list[dict[str, Any]] = []
    oracle_logits_by_prompt: dict[str, torch.Tensor] = {}
    native_preds_by_prompt: dict[str, list[int]] = {}
    native_logits_by_prompt: dict[str, torch.Tensor] = {}
    native_routes_by_prompt: dict[str, dict[int, list[list[int]]]] = {}

    t_all = time.perf_counter()
    for p_idx, p in enumerate(prompts):
        pname = p["name"]
        pids = p["prompt_ids"]
        t0 = time.perf_counter()
        o_lg, o_toks, o_margins, o_routes = _run_native_hf_prompt(
            stage, pids, osl, rank, world_size, device, use_highest=True, ref_tokens=None
        )
        t_oracle = round(time.perf_counter() - t0, 1)
        # Broadcast oracle tokens from last rank to all ranks for teacher-forcing
        tok_buf = torch.tensor(
            o_toks if rank == world_size - 1 else [0] * osl, dtype=torch.int32, device=device
        )
        dist.all_reduce(tok_buf, op=dist.ReduceOp.SUM)
        ref_toks_all = tok_buf.cpu().tolist()

        if rank == world_size - 1:
            assert o_lg is not None
            oracle_logits_by_prompt[pname] = o_lg
            prompts_oracle.append(
                {
                    "name": pname,
                    "isl": len(pids),
                    "osl": osl,
                    "prompt_ids": pids,
                    "oracle_tokens": o_toks,
                    "oracle_margins": o_margins,
                    "oracle_routes": {str(k): v for k, v in o_routes.items()},
                    "oracle_elapsed_s": t_oracle,
                }
            )
            print(
                f"[oracle HIGHEST] {p_idx+1}/3 {pname} (isl={len(pids)}, osl={osl}) done in {t_oracle}s",
                flush=True,
            )

        t1 = time.perf_counter()
        n_lg, n_toks, _, n_routes = _run_native_hf_prompt(
            stage, pids, osl, rank, world_size, device, use_highest=False, ref_tokens=ref_toks_all
        )
        t_nat = round(time.perf_counter() - t1, 1)
        if rank == world_size - 1:
            assert n_lg is not None
            native_preds_by_prompt[pname] = n_toks
            native_logits_by_prompt[pname] = n_lg
            native_routes_by_prompt[pname] = n_routes
            matches = sum(1 for a, b in zip(n_toks, o_toks) if a == b)
            print(
                f"[native_hf BF16] {p_idx+1}/3 {pname}: TF={matches}/{osl} ({100.0*matches/osl:.2f}%) in {t_nat}s",
                flush=True,
            )

    dist.barrier()
    if rank == world_size - 1:
        oracle_out = {
            "model_id": MODEL_ID,
            "oracle_mode": "native_hf_eager_precision_highest_2048_chunked_cache",
            "use_cache_false_note": (
                "Single-call use_cache=False at ISL=30000 allocates a ~115.2 GB FP32 attention "
                "score tensor on 1 chip (>32 GB v6e HBM); prompt is fed in 2048-token causal "
                "chunks through _StageDynamicCache under Precision.HIGHEST (mathematically equivalent)."
            ),
            "dt_limit_fix": dt_info,
            "moe_layer_indices": moe_layer_indices,
            "logits_pt": oracle_logits_pt,
            "prompts": prompts_oracle,
            "total_elapsed_s": round(time.perf_counter() - t_all, 1),
        }
        Path(oracle_json).parent.mkdir(parents=True, exist_ok=True)
        Path(oracle_json).write_text(json.dumps(oracle_out, indent=2) + "\n")
        torch.save(oracle_logits_by_prompt, oracle_logits_pt)

        native_score = _score_arm_vs_oracle(
            "native_hf_bf16",
            prompts_oracle,
            oracle_logits_by_prompt,
            native_preds_by_prompt,
            native_logits_by_prompt,
            native_routes_by_prompt,
            moe_layer_indices,
        )
        Path(native_bf16_json).parent.mkdir(parents=True, exist_ok=True)
        Path(native_bf16_json).write_text(json.dumps(native_score, indent=2) + "\n")
        print(
            f"\n=== 30K NATIVE HF BF16 vs HIGHEST ORACLE (768 tok) ===\n"
            f"TF={native_score['tf_top1_matches']} ({native_score['tf_top1_pct']}%) "
            f"flips={native_score['num_flips']} p99={native_score['flip_margin_p99']} "
            f"max={native_score['flip_margin_max']} L1_ov={native_score['l1_slot_overlap_pct']}% "
            f"mean_ov={native_score['mean_slot_overlap_pct']}% rms={native_score['logit_mean_rms_diff']}",
            flush=True,
        )
    dist.barrier()


def run_fast_and_compare(
    oracle_json: str,
    native_bf16_json: str,
    max_cache_len: int,
    rank: int,
    world_size: int,
    device: torch.device,
    out_summary_json: str,
    prefill_seg_size: int = 8192,
) -> None:
    oracle = json.loads(Path(oracle_json).read_text())
    native_score = json.loads(Path(native_bf16_json).read_text())
    prompts_oracle: list[dict[str, Any]] = oracle["prompts"]
    moe_layer_indices: list[int] = oracle["moe_layer_indices"]
    num_moe = len(moe_layer_indices)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    dt_info = nfd.apply_nemotron_h_dt_limit_fix(model)
    assert dt_info["confirmed_0_inf"], f"dt_limit_fix failed: {dt_info}"
    shard_nemotron_h_experts_fast(model, rank, world_size, moe_mode="tp")
    model.to(device)
    decoder = NemotronFastDecoder(
        model,
        max_cache_len=max_cache_len,
        compile_decode=False,
        use_spmd_safe=True,
        fullgraph=True,
    )
    prefill_8192_fn = _build_fast_prefill_8192_and_routes(decoder, seg_len=prefill_seg_size)
    decode_step_fn = _build_fast_decode_and_routes(decoder)

    fast_preds_by_prompt: dict[str, list[int]] = {}
    fast_logits_by_prompt: dict[str, torch.Tensor] = {}
    fast_routes_by_prompt: dict[str, dict[int, list[list[int]]]] = {}
    seg_size = prefill_seg_size
    na, nm = decoder.num_attn_layers, decoder.num_mamba_layers
    n_state = 2 * na + 2 * nm

    t_all = time.perf_counter()
    with torch.inference_mode():
        for p_idx, po in enumerate(prompts_oracle):
            pname = po["name"]
            pids: list[int] = po["prompt_ids"]
            ref_toks: list[int] = po["oracle_tokens"]
            isl = len(pids)
            osl = len(ref_toks)
            t0 = time.perf_counter()

            # Reset static caches
            for t in decoder.k_caches:
                t.zero_()
            for t in decoder.v_caches:
                t.zero_()
            for t in decoder.conv_states:
                t.zero_()
            for t in decoder.ssm_states:
                t.zero_()

            inp = torch.tensor([pids], dtype=torch.long, device=device)
            num_segs = (isl + seg_size - 1) // seg_size
            pad_len = num_segs * seg_size - isl
            if pad_len > 0:
                padded_ids = torch.cat(
                    [inp, torch.zeros((1, pad_len), dtype=inp.dtype, device=device)], dim=1
                )
            else:
                padded_ids = inp
            tail_valid = isl - (num_segs - 1) * seg_size
            full_valid_t = torch.tensor([seg_size], dtype=torch.long, device=device)
            tail_valid_t = torch.tensor([tail_valid], dtype=torch.long, device=device)
            seg_starts = [torch.tensor([k * seg_size], dtype=torch.long, device=device) for k in range(num_segs)]

            use_prefill_highest = os.environ.get("NEMOTRON_PREFILL_HIGHEST", "0") == "1"
            prefill_ctx = _highest_ctx() if use_prefill_highest else contextlib.nullcontext()
            states = (*decoder.k_caches, *decoder.v_caches, *decoder.conv_states, *decoder.ssm_states)
            last_hidden = None
            step0_routes = None
            with prefill_ctx:
                for seg_idx in range(num_segs):
                    s0 = seg_idx * seg_size
                    seg_tok = padded_ids[:, s0 : s0 + seg_size].clone()
                    v_t = tail_valid_t if seg_idx == num_segs - 1 else full_valid_t
                    seg_out = prefill_8192_fn(seg_tok, seg_starts[seg_idx], v_t, *states)
                    last_hidden = seg_out[0]
                    states = seg_out[1 : 1 + n_state]
                    step0_routes = seg_out[1 + n_state : 1 + n_state + num_moe]

                assert last_hidden is not None and step0_routes is not None
                logits = decoder.model.lm_head(last_hidden)
            cache_pos = torch.tensor([isl], dtype=torch.long, device=device)

            preds: list[int] = []
            lg_list: list[torch.Tensor] = []
            routes_map: dict[int, list[list[int]]] = {m_idx: [] for m_idx in moe_layer_indices}

            # Step 0
            lg = logits[0, -1, :].float()
            preds.append(int(lg.argmax().item()))
            if rank == 0:
                lg_list.append(lg.to(torch.bfloat16).cpu())
                for li, m_idx in enumerate(moe_layer_indices):
                    routes_map[m_idx].append(step0_routes[li].cpu().tolist())

            # Steps 1..osl-1
            for step in range(osl - 1):
                tok_t = torch.tensor([[ref_toks[step]]], dtype=torch.long, device=device)
                step_out = decode_step_fn(tok_t, cache_pos, *states)
                logits = step_out[0]
                cache_pos = step_out[1]
                states = step_out[2 : 2 + n_state]
                step_routes = step_out[2 + n_state : 2 + n_state + num_moe]
                lg = logits[0, -1, :].float()
                preds.append(int(lg.argmax().item()))
                if rank == 0:
                    lg_list.append(lg.to(torch.bfloat16).cpu())
                    for li, m_idx in enumerate(moe_layer_indices):
                        routes_map[m_idx].append(step_routes[li].cpu().tolist())

            torch.accelerator.synchronize()
            if rank == 0:
                fast_preds_by_prompt[pname] = preds
                fast_logits_by_prompt[pname] = torch.stack(lg_list, dim=0)
                fast_routes_by_prompt[pname] = routes_map
                m = sum(1 for a, b in zip(preds, ref_toks) if a == b)
                print(
                    f"[fast_32k] {p_idx+1}/3 {pname}: TF={m}/{osl} ({100.0*m/osl:.2f}%) in {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    dist.barrier()
    if rank == 0:
        oracle_logits_by_prompt = torch.load(oracle["logits_pt"], map_location="cpu")
        fast_score = _score_arm_vs_oracle(
            "fast_32k",
            prompts_oracle,
            oracle_logits_by_prompt,
            fast_preds_by_prompt,
            fast_logits_by_prompt,
            fast_routes_by_prompt,
            moe_layer_indices,
        )

        # Paired McNemar: fast_32k vs native_hf_bf16 against oracle
        f_recs = fast_score["token_records"]
        n_recs = native_score["token_records"]
        assert len(f_recs) == len(n_recs)
        n11 = n10 = n01 = n00 = 0
        per_prompt_paired: dict[str, dict[str, Any]] = {}
        fast_only_flips: list[dict[str, Any]] = []
        native_only_flips: list[dict[str, Any]] = []

        by_p: dict[str, list[int]] = {}
        for fr, nr in zip(f_recs, n_recs):
            assert fr["prompt"] == nr["prompt"] and fr["step"] == nr["step"]
            pn = fr["prompt"]
            if pn not in by_p:
                by_p[pn] = [0, 0, 0, 0]
            fm, nm_ = bool(fr["match"]), bool(nr["match"])
            if fm and nm_:
                n11 += 1; by_p[pn][0] += 1
            elif fm and not nm_:
                n10 += 1; by_p[pn][1] += 1
                native_only_flips.append({
                    "prompt": pn, "step": fr["step"], "margin": fr["margin"],
                    "oracle_tok": fr["oracle_tok"], "native_tok": nr["arm_tok"],
                })
            elif not fm and nm_:
                n01 += 1; by_p[pn][2] += 1
                fast_only_flips.append({
                    "prompt": pn, "step": fr["step"], "margin": fr["margin"],
                    "oracle_tok": fr["oracle_tok"], "fast_tok": fr["arm_tok"],
                })
            else:
                n00 += 1; by_p[pn][3] += 1

        for pn, (p11, p10, p01, p00) in by_p.items():
            per_prompt_paired[pn] = {
                "n11": p11, "n10_fast_only_right": p10, "n01_native_only_right": p01, "n00": p00,
                "mcnemar_exact_p": _exact_mcnemar_p(p10, p01),
            }

        mcnemar_p = _exact_mcnemar_p(n10, n01)
        delta_pp = round(fast_score["tf_top1_pct"] - native_score["tf_top1_pct"], 3)
        # Verdict: pass if fast is >= native_hf_bf16 OR statistically indistinguishable (p >= 0.05)
        if fast_score["tf_top1_pct"] >= native_score["tf_top1_pct"] or mcnemar_p >= 0.05:
            verdict = "PASS"
            verdict_reason = (
                f"fast_32k ({fast_score['tf_top1_matches']} = {fast_score['tf_top1_pct']}%) is "
                f"{'closer/equal to' if delta_pp >= 0 else 'statistically indistinguishable from'} "
                f"native_hf_bf16 ({native_score['tf_top1_matches']} = {native_score['tf_top1_pct']}%, "
                f"delta={delta_pp:+.3f} pp, exact McNemar p={mcnemar_p})."
            )
        else:
            verdict = "OPEN_ISSUE"
            verdict_reason = (
                f"fast_32k ({fast_score['tf_top1_matches']} = {fast_score['tf_top1_pct']}%) is "
                f"measurably further from the 30K HIGHEST oracle than native_hf_bf16 "
                f"({native_score['tf_top1_matches']} = {native_score['tf_top1_pct']}%, "
                f"delta={delta_pp:+.3f} pp, exact McNemar p={mcnemar_p})."
            )

        # Drop bulky per-token records from summary (keep flips & diverging positions)
        fast_compact = {k: v for k, v in fast_score.items() if k != "token_records"}
        native_compact = {k: v for k, v in native_score.items() if k != "token_records"}
        summary = {
            "model_id": MODEL_ID,
            "max_cache_len": max_cache_len,
            "prefill_seg_size": prefill_seg_size,
            "prefill_ar_bf16": os.environ.get("NEMOTRON_PREFILL_AR_BF16", "1") == "1",
            "prefill_highest": os.environ.get("NEMOTRON_PREFILL_HIGHEST", "0") == "1",
            "oracle_mode": oracle["oracle_mode"],
            "use_cache_false_note": oracle["use_cache_false_note"],
            "total_prompts": len(prompts_oracle),
            "total_tokens": fast_score["total_tokens"],
            "verdict": verdict,
            "verdict_reason": verdict_reason,
            "paired_fast_vs_native_hf_bf16": {
                "n11_both_right": n11,
                "n10_fast_only_right": n10,
                "n01_native_only_right": n01,
                "n00_both_wrong": n00,
                "tf_delta_pp": delta_pp,
                "mcnemar_exact_two_sided_p": mcnemar_p,
                "per_prompt": per_prompt_paired,
                "fast_only_flips_count": len(fast_only_flips),
                "native_only_flips_count": len(native_only_flips),
                "fast_only_flips": fast_only_flips,
                "native_only_flips": native_only_flips,
            },
            "fast_32k_vs_oracle": fast_compact,
            "native_hf_bf16_vs_oracle": native_compact,
            "fast_elapsed_s": round(time.perf_counter() - t_all, 1),
        }
        Path(out_summary_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_summary_json).write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"\n=== 30K LONG-CONTEXT CHECK SUMMARY (768 tok) ===\n"
            f"VERDICT: {verdict} — {verdict_reason}\n"
            f"fast_32k      : TF={fast_score['tf_top1_matches']} ({fast_score['tf_top1_pct']}%) "
            f"p99={fast_score['flip_margin_p99']} max={fast_score['flip_margin_max']} "
            f"L1_ov={fast_score['l1_slot_overlap_pct']}% mean_ov={fast_score['mean_slot_overlap_pct']}% "
            f"rms={fast_score['logit_mean_rms_diff']}\n"
            f"native_hf_bf16: TF={native_score['tf_top1_matches']} ({native_score['tf_top1_pct']}%) "
            f"p99={native_score['flip_margin_p99']} max={native_score['flip_margin_max']} "
            f"L1_ov={native_score['l1_slot_overlap_pct']}% mean_ov={native_score['mean_slot_overlap_pct']}% "
            f"rms={native_score['logit_mean_rms_diff']}\n"
            f"Paired McNemar: n11={n11} n10={n10} n01={n01} n00={n00} p={mcnemar_p}",
            flush=True,
        )
    dist.barrier()


def run_native_bf16_only(
    oracle_json: str,
    rank: int,
    world_size: int,
    device: torch.device,
    out_native_json: str,
) -> None:
    oracle = json.loads(Path(oracle_json).read_text())
    prompts_oracle: list[dict[str, Any]] = oracle["prompts"]
    moe_layer_indices: list[int] = oracle["moe_layer_indices"]

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    dt_info = nfd.apply_nemotron_h_dt_limit_fix(model)
    assert dt_info["confirmed_0_inf"], f"dt_limit_fix failed: {dt_info}"
    stage = NativeHFPipelineStage(model, rank=rank, world_size=world_size, device=device)
    del model
    gc.collect()

    native_preds_by_prompt: dict[str, list[int]] = {}
    native_logits_by_prompt: dict[str, torch.Tensor] = {}
    native_routes_by_prompt: dict[str, dict[int, list[list[int]]]] = {}

    for p_idx, po in enumerate(prompts_oracle):
        pname = po["name"]
        pids = po["prompt_ids"]
        ref_toks = po["oracle_tokens"]
        osl = len(ref_toks)
        t0 = time.perf_counter()
        n_lg, n_toks, _, n_routes = _run_native_hf_prompt(
            stage, pids, osl, rank, world_size, device, use_highest=False, ref_tokens=ref_toks
        )
        if rank == world_size - 1:
            assert n_lg is not None
            native_preds_by_prompt[pname] = n_toks
            native_logits_by_prompt[pname] = n_lg
            native_routes_by_prompt[pname] = n_routes
            matches = sum(1 for a, b in zip(n_toks, ref_toks) if a == b)
            print(
                f"[native_hf_only] {p_idx+1}/3 {pname}: TF={matches}/{osl} ({100.0*matches/osl:.2f}%) in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    dist.barrier()
    if rank == world_size - 1:
        oracle_logits_by_prompt = torch.load(oracle["logits_pt"], map_location="cpu")
        native_score = _score_arm_vs_oracle(
            "native_hf_bf16",
            prompts_oracle,
            oracle_logits_by_prompt,
            native_preds_by_prompt,
            native_logits_by_prompt,
            native_routes_by_prompt,
            moe_layer_indices,
        )
        compact = {k: v for k, v in native_score.items() if k != "token_records"}
        Path(out_native_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_native_json).write_text(json.dumps(compact, indent=2) + "\n")
        print(
            f"\n=== NATIVE HF BF16 STEP-0 & BINNED RMS ===\n"
            f"TF={native_score['tf_top1_matches']} ({native_score['tf_top1_pct']}%) "
            f"step0_mean_rms={native_score['logit_step0_mean_rms_diff']} "
            f"mean_rms={native_score['logit_mean_rms_diff']}\n"
            f"bins={native_score['logit_rms_by_bin_32']}",
            flush=True,
        )
    dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["oracle_and_native_bf16", "native_bf16_only", "fast"], required=True)
    parser.add_argument("--target-isl", type=int, default=30000)
    parser.add_argument("--osl", type=int, default=256)
    parser.add_argument("--max-cache-len", type=int, default=32768)
    parser.add_argument("--prefill-seg-size", type=int, default=8192)
    hf_home = os.environ.get("HF_HOME", "/mnt/data/hf_cache")
    parser.add_argument("--oracle-json", default=os.path.join(hf_home, "oracle_30k_3p.json"))
    parser.add_argument("--oracle-logits-pt", default=os.path.join(hf_home, "oracle_30k_logits.pt"))
    parser.add_argument("--native-bf16-json", default=os.path.join(hf_home, "native_bf16_30k_3p.json"))
    parser.add_argument("--output-json", default="summary_30k_check.json")
    args = parser.parse_args()

    dist.init_process_group(backend="tpu")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("tpu")
    pin_rank_to_numa_physical_cores(rank=rank, world_size=world_size, cores_per_rank=16, numa_node=0)

    if args.arm == "oracle_and_native_bf16":
        run_oracle_and_native_bf16(
            args.target_isl,
            args.osl,
            rank,
            world_size,
            device,
            args.oracle_json,
            args.oracle_logits_pt,
            args.native_bf16_json,
        )
    elif args.arm == "native_bf16_only":
        run_native_bf16_only(
            args.oracle_json,
            rank,
            world_size,
            device,
            args.output_json,
        )
    else:
        run_fast_and_compare(
            args.oracle_json,
            args.native_bf16_json,
            args.max_cache_len,
            rank,
            world_size,
            device,
            args.output_json,
            prefill_seg_size=args.prefill_seg_size,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
