"""Step 3: Teacher-forced parity noise-floor controls on the 6-prompt / 769-token Gate 1 suite.

Compares against the Oracle (`eager HIGHEST`, chunked `use_cache=False`):
- `fast_path`: `NemotronFastDecoder` (`prefill` under `HIGHEST` + compiled BF16 `_step_logits` + Pallas `k02/iter5` MoE)
- `control_a`: eager default precision (`use_cache=False`, chunked) vs eager `HIGHEST`
  (measures both `control_a_pure_default` with default precision everywhere and
  `control_a_fp32_router` with default BF16 layers + exact FP32 router)
- `control_b`: eager BF16 recurrent (`use_cache=True`, step-by-step `past_key_values` decode,
  no `torch.compile`, no Pallas) vs eager `HIGHEST`

Reports side by side across all 769 teacher-forced decode positions:
1. Teacher-forced top-1 agreement (`matches / 769`, `%`), mean logit RMS diff, max abs diff
2. Complete uncapped margin histogram (`eager_top1 - eager_top2`) at all top-1 flips
3. Per-layer router top-6 set agreement across all 23 MoE layers (`exact 6/6 set match %`
   and `slot overlap |A & B|/6 %`)
"""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import gc
import inspect
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_tpu  # noqa: F401
from transformers import AutoModelForCausalLM, AutoTokenizer

from audit_parity_coverage import build_gate1_prompts, build_gate1_v3_prompts
import nemotron_fast_decode as nfd
from nemotron_fast_decode import (
    FastShardedNemotronHExperts,
    FastTPNemotronHMoE,
    NemotronFastDecoder,
    pin_rank_to_numa_physical_cores,
    set_pallas_moe_decode_enabled,
    shard_nemotron_h_experts_fast,
)

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def _hf_selective_state_update(
    state, hidden_states, dt, A, B, C, D=None, dt_bias=None, dt_softplus=False, z=None,
    readout_fp32: bool = False, **kwargs,
):
    """Copy of transformers 5.24.1 mamba2_selective_state_update (torch fallback) with an optional
    FP32 readout: the state stays FP32 through the C contraction (exact VPU multiply-reduce)."""
    batch_size, num_heads, head_dim = hidden_states.shape
    num_groups = B.shape[1]
    state_size = B.shape[-1]
    if dt_bias is not None:
        dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = dt[..., None]
    dA = torch.exp(dt.float() * A.float()).to(device=state.device)
    B = B.reshape(batch_size, num_groups, 1, state_size)
    B = B.expand(batch_size, num_groups, num_heads // num_groups, state_size).contiguous()
    B = B.reshape(batch_size, num_heads, 1, state_size)
    dB = dt * B
    dBx = (dB * hidden_states[..., None]).to(device=state.device)
    ssm_states = state * dA + dBx
    state.copy_(ssm_states.to(state.dtype))
    C = C.reshape(batch_size, num_groups, 1, state_size)
    C = C.expand(batch_size, num_groups, num_heads // num_groups, state_size).contiguous()
    C = C.reshape(batch_size, num_heads, state_size)
    if readout_fp32:
        out = (ssm_states.float() * C.float()[:, :, None, :]).sum(dim=-1)
        if D is not None:
            out = out + hidden_states.float() * D.float()
        if z is not None:
            out = out * F.silu(z.float())
        return out.to(hidden_states.dtype)
    ssm_states = ssm_states.to(device=C.device, dtype=C.dtype)
    out = torch.bmm(
        ssm_states.view(batch_size * num_heads, head_dim, state_size),
        C.view(batch_size * num_heads, state_size, 1),
    ).view(batch_size, num_heads, head_dim)
    if D is not None:
        out = (out + hidden_states * D).to(out.dtype)
    if z is not None:
        out = out * F.silu(z)
    return out.to(hidden_states.dtype)


@contextlib.contextmanager
def _hf_readout_fp32_patch():
    import transformers.models.nemotron_h.modeling_nemotron_h as nh

    orig = nh.mamba2_selective_state_update
    nh.mamba2_selective_state_update = lambda *a, **k: _hf_selective_state_update(*a, readout_fp32=True, **k)
    try:
        yield
    finally:
        nh.mamba2_selective_state_update = orig


def _verify_hf_copy_matches(device: torch.device) -> float:
    """The BF16-readout copy must reproduce HF's own function bit-for-bit, else the FP32 arm is not a clean A/B."""
    import transformers.models.nemotron_h.modeling_nemotron_h as nh

    g = torch.Generator().manual_seed(0)
    b, h, d, s, ng = 1, 64, 64, 128, 8
    mk = lambda *shape, dt=torch.bfloat16: torch.randn(*shape, generator=g).to(dt).to(device)
    st0 = mk(b, h, d, s, dt=torch.float32)
    args = (mk(b, h, d), mk(b, h, d), -torch.rand(h, d, s, generator=g).to(device), mk(b, ng, s), mk(b, ng, s))
    D = torch.randn(h, d, generator=g).to(device)
    dtb = mk(h, d)
    st_a, st_b = st0.clone(), st0.clone()
    with torch.inference_mode():
        o_ref = nh.mamba2_selective_state_update(st_a, *args, D, z=None, dt_bias=dtb, dt_softplus=True)
        o_cpy = _hf_selective_state_update(st_b, *args, D, z=None, dt_bias=dtb, dt_softplus=True)
    return float(max((o_ref.float() - o_cpy.float()).abs().max().item(), (st_a - st_b).abs().max().item()))


def _highest_ctx():
    return torch.tpu.precision(torch.tpu.Precision.HIGHEST)


def _build_compiled_step_logits_and_routes(decoder: NemotronFastDecoder):
    """Compile a diagnostic decode step identical to decoder._step_logits that also returns
    each MoE layer's int32[6] topk_indices tensor without graph breaks.
    """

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
                orig_shape = normed.shape
                _, topk_weights, topk_indices = nfd._route_exact_fp32(mixer.gate, normed)
                moe_routes.append(topk_indices.to(torch.int32).reshape(-1))
                flat_x = normed.view(-1, normed.shape[-1])
                routed_x = mixer.fc1_latent_proj(flat_x)
                routed_partial = mixer.experts(routed_x, topk_indices, topk_weights)
                routed_partial = mixer.fc2_latent_proj(routed_partial)
                shared_partial = mixer.shared_experts(flat_x).to(torch.float32)
                total_partial = routed_partial + shared_partial
                if mixer.world_size > 1 and dist.is_initialized():
                    dist.all_reduce(total_partial, op=dist.ReduceOp.SUM)
                out = total_partial.to(normed.dtype).view(*orig_shape)
            hidden_states = residual + out

        hidden_states = decoder.model.model.norm_f(hidden_states)
        logits = decoder.model.lm_head(hidden_states)
        next_pos = cache_pos + decoder._one_pos
        return (logits, next_pos, *k_out, *v_out, *conv_out_list, *ssm_out_list, *moe_routes)

    if hasattr(torch, "tpu") and hasattr(torch.tpu, "distributed"):
        spmd_dec = getattr(torch.tpu.distributed, "spmd_safe", None)
        if spmd_dec is not None:
            _raw = spmd_dec(_raw)
    return torch.compile(_raw, backend="tpu", dynamic=False, fullgraph=True)


def _build_compiled_prefill_segment_and_routes(decoder: NemotronFastDecoder):
    """Compiled segmented prefill graphs (per bucket) that also emit last-valid-token MoE routes."""
    spmd_dec = None
    if hasattr(torch, "tpu") and hasattr(torch.tpu, "distributed"):
        spmd_dec = getattr(torch.tpu.distributed, "spmd_safe", None)

    def _make(seg_len: int):
        seg_arange: torch.Tensor = decoder._seg_buffers[seg_len]["seg_arange"]  # type: ignore[assignment]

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

            tok_valid = seg_arange < valid_len
            is_first_seg = seg_start == 0
            is_first_conv = is_first_seg.view(1, 1, 1)
            is_first_ssm = is_first_seg.view(1, 1, 1, 1)
            global_q_pos = seg_start + seg_arange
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
                    orig_shape = normed.shape
                    _, topk_weights, topk_indices = nfd._route_exact_fp32(mixer.gate, normed)
                    moe_routes.append(topk_indices.index_select(0, last_idx).to(torch.int32).reshape(-1))
                    flat_x = normed.view(-1, normed.shape[-1])
                    routed_x = mixer.fc1_latent_proj(flat_x)
                    routed_partial = mixer.experts(routed_x, topk_indices, topk_weights)
                    routed_partial = mixer.fc2_latent_proj(routed_partial)
                    shared_partial = mixer.shared_experts(flat_x).to(torch.float32)
                    total_partial = routed_partial + shared_partial
                    if mixer.world_size > 1 and dist.is_initialized():
                        dist.all_reduce(total_partial, op=dist.ReduceOp.SUM)
                    out = total_partial.to(normed.dtype).view(*orig_shape)
                hidden_states = residual + out

            last_hidden = hidden_states.index_select(1, last_idx)
            last_hidden = decoder.model.model.norm_f(last_hidden)
            return (last_hidden, *k_out, *v_out, *conv_out_list, *ssm_out_list, *moe_routes)

        if spmd_dec is not None:
            _raw = spmd_dec(_raw)
        return torch.compile(_raw, backend="tpu", dynamic=False, fullgraph=True)

    return {seg_sz: _make(seg_sz) for seg_sz in decoder.prefill_segment_buckets}


class _ArmAccumulator:
    def __init__(self, name: str, moe_layer_indices: list[int]):
        self.name = name
        self.moe_layer_indices = moe_layer_indices
        self.num_moe = len(moe_layer_indices)
        self.total_steps = 0
        self.top1_matches = 0
        self.max_abs_diff = 0.0
        self.prompt_rms_diffs: list[float] = []
        self.flips: list[dict[str, Any]] = []
        self.layer_exact_set_matches = [0] * self.num_moe
        self.layer_slot_overlap_sum = [0] * self.num_moe
        self.per_prompt: dict[str, dict[str, Any]] = {}
        self.token_records: list[list[Any]] = []

    def update_prompt(
        self,
        prompt_name: str,
        ref_logits: torch.Tensor,       # f32[osl, V]
        arm_logits: torch.Tensor,       # f32[osl, V]
        ref_routes: list[list[list[int]]],  # [23][osl][6]
        arm_routes: list[list[list[int]]],  # [23][osl][6]
    ) -> None:
        osl = int(ref_logits.shape[0])
        diff = (arm_logits - ref_logits).abs()
        p_max = float(diff.max().item())
        p_rms = float(torch.sqrt((diff * diff).mean()).item())
        self.max_abs_diff = max(self.max_abs_diff, p_max)
        self.prompt_rms_diffs.append(p_rms)

        ref_top2 = torch.topk(ref_logits, k=2, dim=-1)
        ref_top1 = ref_top2.indices[:, 0].cpu().tolist()
        ref_margins = (ref_top2.values[:, 0] - ref_top2.values[:, 1]).cpu().tolist()
        arm_top1 = arm_logits.argmax(dim=-1).cpu().tolist()

        p_matches = 0
        for s in range(osl):
            self.total_steps += 1
            r_tok = int(ref_top1[s])
            a_tok = int(arm_top1[s])
            m_val = round(float(ref_margins[s]), 6)
            self.token_records.append([prompt_name, s, r_tok, a_tok, m_val])
            if a_tok == r_tok:
                self.top1_matches += 1
                p_matches += 1
            else:
                self.flips.append(
                    {
                        "prompt": prompt_name,
                        "step": s,
                        "eager_tok": r_tok,
                        "arm_tok": a_tok,
                        "margin": m_val,
                    }
                )

        p_layer_exact = [0] * self.num_moe
        p_layer_ov = [0] * self.num_moe
        for l_idx in range(self.num_moe):
            for s in range(osl):
                r_set = set(ref_routes[l_idx][s])
                a_set = set(arm_routes[l_idx][s])
                ov = len(r_set & a_set)
                self.layer_slot_overlap_sum[l_idx] += ov
                p_layer_ov[l_idx] += ov
                if ov == 6 and len(r_set) == len(a_set):
                    self.layer_exact_set_matches[l_idx] += 1
                    p_layer_exact[l_idx] += 1

        self.per_prompt[prompt_name] = {
            "tokens": osl,
            "tf_top1_matches": f"{p_matches}/{osl}",
            "tf_top1_pct": round(100.0 * p_matches / max(1, osl), 3),
            "num_flips": osl - p_matches,
            "logit_rms_diff": round(p_rms, 5),
            "logit_max_abs_diff": round(p_max, 5),
            "l1_exact_6of6_pct": round(100.0 * p_layer_exact[0] / max(1, osl), 3),
            "l1_slot_overlap_pct": round(100.0 * p_layer_ov[0] / max(1, osl * 6), 3),
            "mean_exact_6of6_pct": round(
                statistics.mean(100.0 * c / max(1, osl) for c in p_layer_exact), 3
            ),
            "mean_slot_overlap_pct": round(
                statistics.mean(100.0 * c / max(1, osl * 6) for c in p_layer_ov), 3
            ),
        }

    def finalize(self) -> dict[str, Any]:
        margins = [f["margin"] for f in self.flips]
        bins = [
            ("==0.0 (tie)", lambda m: m == 0.0),
            ("(0.0, 0.125]", lambda m: 0.0 < m <= 0.125),
            ("(0.125, 0.25]", lambda m: 0.125 < m <= 0.25),
            ("(0.25, 0.50]", lambda m: 0.25 < m <= 0.50),
            ("(0.50, 0.75]", lambda m: 0.50 < m <= 0.75),
            ("(0.75, 1.00]", lambda m: 0.75 < m <= 1.00),
            ("(1.00, 2.00]", lambda m: 1.00 < m <= 2.00),
            (">2.00", lambda m: m > 2.00),
        ]
        margin_hist = {label: sum(1 for m in margins if pred(m)) for label, pred in bins}
        exact_margin_counts = {
            f"{k:.4f}": v for k, v in sorted(Counter(margins).items())
        }

        per_layer = []
        for l_i, model_layer_idx in enumerate(self.moe_layer_indices):
            exact_pct = 100.0 * self.layer_exact_set_matches[l_i] / max(1, self.total_steps)
            slot_pct = 100.0 * self.layer_slot_overlap_sum[l_i] / max(1, self.total_steps * 6)
            per_layer.append(
                {
                    "moe_slot": l_i,
                    "model_layer": model_layer_idx,
                    "exact_top6_set_matches": f"{self.layer_exact_set_matches[l_i]}/{self.total_steps}",
                    "exact_top6_set_pct": round(exact_pct, 3),
                    "slot_overlap_pct": round(slot_pct, 3),
                }
            )

        exact_pcts = [row["exact_top6_set_pct"] for row in per_layer]
        slot_pcts = [row["slot_overlap_pct"] for row in per_layer]

        return {
            "arm": self.name,
            "total_tf_tokens": self.total_steps,
            "tf_top1_matches": f"{self.top1_matches}/{self.total_steps}",
            "tf_top1_pct": round(100.0 * self.top1_matches / max(1, self.total_steps), 3),
            "num_flips": len(self.flips),
            "logit_mean_rms_diff": round(statistics.mean(self.prompt_rms_diffs), 5),
            "logit_max_abs_diff": round(self.max_abs_diff, 5),
            "margin_histogram_binned": margin_hist,
            "margin_exact_counts": exact_margin_counts,
            "router_top6_summary": {
                "mean_exact_top6_set_pct": round(statistics.mean(exact_pcts), 3),
                "min_exact_top6_set_pct": round(min(exact_pcts), 3),
                "median_exact_top6_set_pct": round(statistics.median(exact_pcts), 3),
                "max_exact_top6_set_pct": round(max(exact_pcts), 3),
                "mean_slot_overlap_pct": round(statistics.mean(slot_pcts), 3),
                "min_slot_overlap_pct": round(min(slot_pcts), 3),
            },
            "per_layer_router_top6": per_layer,
            "per_prompt": self.per_prompt,
            "flips": self.flips,
            "token_records": self.token_records,
        }


def paired_compare_arms(
    name_a: str, arm_a: dict[str, Any], name_b: str, arm_b: dict[str, Any]
) -> dict[str, Any]:
    """Paired token-level comparison between two arms evaluated on the same oracle trajectory.

    Reports arm-vs-arm top-1 disagreements, 2x2 contingency table vs oracle, exact two-sided
    McNemar binomial p-value, and continuity-corrected McNemar chi-squared.
    """
    rec_a = arm_a.get("token_records") or []
    rec_b = arm_b.get("token_records") or []
    if len(rec_a) != len(rec_b) or len(rec_a) == 0:
        raise ValueError(f"Mismatched or empty token_records: len(A)={len(rec_a)}, len(B)={len(rec_b)}")

    n = len(rec_a)
    n11 = n10 = n01 = n00 = 0
    n00_same_wrong = n00_diff_wrong = 0
    oracle_tok_mismatches = 0
    disagreements: list[dict[str, Any]] = []

    for ra, rb in zip(rec_a, rec_b):
        p_a, s_a, o_a, tok_a, m_a = ra
        p_b, s_b, o_b, tok_b, m_b = rb
        if p_a != p_b or s_a != s_b:
            raise ValueError(f"Alignment mismatch: ({p_a}, {s_a}) vs ({p_b}, {s_b})")
        if o_a != o_b:
            oracle_tok_mismatches += 1
        a_ok = tok_a == o_a
        b_ok = tok_b == o_b
        if a_ok and b_ok:
            n11 += 1
        elif a_ok and not b_ok:
            n10 += 1
        elif not a_ok and b_ok:
            n01 += 1
        else:
            n00 += 1
            if tok_a == tok_b:
                n00_same_wrong += 1
            else:
                n00_diff_wrong += 1

        if tok_a != tok_b:
            disagreements.append(
                {
                    "prompt": p_a,
                    "step": s_a,
                    "oracle_tok": o_a,
                    "arm_a_tok": tok_a,
                    "arm_b_tok": tok_b,
                    "arm_a_match": a_ok,
                    "arm_b_match": b_ok,
                    "oracle_margin": m_a,
                }
            )

    # Exact two-sided McNemar binomial p-value on discordant pairs (b=n10, c=n01)
    b, c = n10, n01
    discordant = b + c
    if discordant == 0:
        mcnemar_exact_p = 1.0
        mcnemar_chi2_cc = 0.0
    else:
        k_min = min(b, c)
        tail = sum(math.comb(discordant, k) for k in range(k_min + 1)) / (2**discordant)
        mcnemar_exact_p = min(1.0, 2.0 * tail)
        mcnemar_chi2_cc = (max(0.0, abs(b - c) - 1.0) ** 2) / discordant

    disagree_margins = [d["oracle_margin"] for d in disagreements]
    disagreements_sorted = sorted(disagreements, key=lambda d: d["oracle_margin"], reverse=True)
    return {
        "arm_a": name_a,
        "arm_b": name_b,
        "total_tokens": n,
        "oracle_tok_mismatches_between_runs": oracle_tok_mismatches,
        "arm_a_tf_top1_pct": round(100.0 * (n11 + n10) / n, 3),
        "arm_b_tf_top1_pct": round(100.0 * (n11 + n01) / n, 3),
        "delta_a_minus_b_pp": round(100.0 * (n10 - n01) / n, 3),
        "arm_vs_arm_disagreements": len(disagreements),
        "arm_vs_arm_disagreement_pct": round(100.0 * len(disagreements) / n, 3),
        "arm_vs_arm_max_oracle_margin": max(disagree_margins, default=0.0),
        "contingency_vs_oracle": {
            "both_match_n11": n11,
            "a_only_match_n10": n10,
            "b_only_match_n01": n01,
            "both_flip_n00": n00,
            "both_flip_same_wrong": n00_same_wrong,
            "both_flip_diff_wrong": n00_diff_wrong,
        },
        "mcnemar_discordant_pairs": discordant,
        "mcnemar_exact_two_sided_p": round(mcnemar_exact_p, 6),
        "mcnemar_chi2_continuity_corrected": round(mcnemar_chi2_cc, 4),
        "top_disagreements": disagreements_sorted[:15],
    }


def _capture_chunked_eager(
    model: torch.nn.Module,
    moe_modules: list[FastShardedNemotronHExperts],
    full_inp: torch.Tensor,
    isl: int,
    use_highest: bool,
    force_pure_default_router: bool = False,
) -> tuple[torch.Tensor, list[list[list[int]]]]:
    captured: list[list[list[int]]] = [[] for _ in range(len(moe_modules))]

    def _mk_hook(li: int):
        def _hk(_mod: Any, args: tuple[Any, ...], _out: Any) -> None:
            topk_idx = args[1][isl - 1 :, :].detach().cpu().tolist()
            captured[li] = topk_idx

        return _hk

    hooks = [m.register_forward_hook(_mk_hook(i)) for i, m in enumerate(moe_modules)]
    orig_route_fn = nfd._route_exact_fp32

    if force_pure_default_router:
        def _route_pure_default(gate: torch.nn.Module, hidden_states: torch.Tensor):
            x_f32 = hidden_states.view(-1, gate.hidden_dim).to(torch.float32)
            w_f32 = gate.weight.to(torch.float32)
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

        nfd._route_exact_fp32 = _route_pure_default

    set_pallas_moe_decode_enabled(model, False)
    try:
        ctx = _highest_ctx() if use_highest else contextlib.nullcontext()
        with torch.inference_mode(), ctx:
            logits = model(input_ids=full_inp, use_cache=False).logits[0, isl - 1 :, :].float()
            torch.accelerator.synchronize()
    finally:
        nfd._route_exact_fp32 = orig_route_fn
        for h in hooks:
            h.remove()
        set_pallas_moe_decode_enabled(model, True)
    return logits, captured


def _capture_recurrent_eager_bf16(
    model: torch.nn.Module,
    moe_modules: list[FastShardedNemotronHExperts],
    prompt_ids: list[int],
    ref_toks: list[int],
    device: torch.device,
    accepts_cache_pos: bool,
) -> tuple[torch.Tensor, list[list[list[int]]]]:
    isl = len(prompt_ids)
    osl = len(ref_toks)
    num_moe = len(moe_modules)
    routes_per_layer: list[list[list[int]]] = [[] for _ in range(num_moe)]

    def _mk_hook(li: int):
        def _hk(_mod: Any, args: tuple[Any, ...], _out: Any) -> None:
            topk_idx = args[1]
            # Prefill takes the last prompt position [-1]; 1-token recurrent steps take [0]
            last_row = topk_idx[-1].detach().cpu().tolist()
            routes_per_layer[li].append(last_row)

        return _hk

    hooks = [m.register_forward_hook(_mk_hook(i)) for i, m in enumerate(moe_modules)]
    set_pallas_moe_decode_enabled(model, False)
    step_logits: list[torch.Tensor] = []
    try:
        with torch.inference_mode():
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            out = model(input_ids=inp, use_cache=True)
            past_kv = out.past_key_values if hasattr(out, "past_key_values") else out.cache
            step_logits.append(out.logits[0, -1, :].float())

            for step_i in range(osl - 1):
                tok_t = torch.tensor([[ref_toks[step_i]]], dtype=torch.long, device=device)
                kwargs: dict[str, Any] = {
                    "input_ids": tok_t,
                    "past_key_values": past_kv,
                    "use_cache": True,
                }
                if accepts_cache_pos:
                    kwargs["cache_position"] = torch.tensor(
                        [isl + step_i], dtype=torch.long, device=device
                    )
                out = model(**kwargs)
                past_kv = out.past_key_values if hasattr(out, "past_key_values") else out.cache
                step_logits.append(out.logits[0, -1, :].float())
            torch.accelerator.synchronize()
    finally:
        for h in hooks:
            h.remove()
        set_pallas_moe_decode_enabled(model, True)

    return torch.stack(step_logits, dim=0), routes_per_layer


def _capture_fast_path(
    decoder: NemotronFastDecoder,
    step_logits_and_routes_fn: Any,
    moe_modules: list[FastShardedNemotronHExperts],
    prompt_ids: list[int],
    ref_toks: list[int],
    device: torch.device,
    verify_equivalence: bool = False,
    prefill_segment_and_routes_fn: Any = None,
) -> tuple[torch.Tensor, list[list[list[int]]], float]:
    osl = len(ref_toks)
    num_moe = len(moe_modules)
    routes_per_layer: list[list[list[int]]] = [[] for _ in range(num_moe)]
    max_probe_logit_diff = 0.0

    with torch.inference_mode():
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        prefill_highest = os.environ.get("NEMOTRON_PREFILL_HIGHEST", "0").strip() not in ("0", "false", "False")
        prefill_ctx = _highest_ctx() if prefill_highest else contextlib.nullcontext()

        if decoder.segmented_prefill and prefill_segment_and_routes_fn is not None:
            seq_len = int(inp.shape[1])
            with prefill_ctx:
                if verify_equivalence:
                    ref_first_logits, _ = decoder.prefill(inp)
                states = (
                    *decoder.k_caches,
                    *decoder.v_caches,
                    *decoder.conv_states,
                    *decoder.ssm_states,
                )
                n_state_tensors = len(states)
                seg_size = decoder.select_prefill_segment_size(seq_len)
                seg_routes_fn = prefill_segment_and_routes_fn[seg_size]
                last_hidden = None
                last_routes = None
                for seg_start_int in range(0, seq_len, seg_size):
                    valid_int = min(seg_size, seq_len - seg_start_int)
                    seg_slice = inp[:, seg_start_int : seg_start_int + valid_int]
                    if valid_int < seg_size:
                        seg_tokens = torch.nn.functional.pad(seg_slice, (0, seg_size - valid_int), value=0).contiguous()
                    else:
                        seg_tokens = seg_slice.contiguous()
                    seg_start_t = torch.tensor([seg_start_int], dtype=torch.long, device=device)
                    valid_len_t = torch.tensor([valid_int], dtype=torch.long, device=device)
                    seg_out = seg_routes_fn(seg_tokens, seg_start_t, valid_len_t, *states)
                    last_hidden = seg_out[0]
                    states = seg_out[1 : 1 + n_state_tensors]
                    last_routes = seg_out[1 + n_state_tensors :]
                assert last_hidden is not None and last_routes is not None
                first_logits = decoder.model.lm_head(last_hidden)
                if verify_equivalence:
                    d_pre = float((first_logits.float() - ref_first_logits.float()).abs().max().item())
                    max_probe_logit_diff = max(max_probe_logit_diff, d_pre)
                na = decoder.num_attn_layers
                nm = decoder.num_mamba_layers
                decoder.k_caches = list(states[0:na])
                decoder.v_caches = list(states[na : 2 * na])
                decoder.conv_states = list(states[2 * na : 2 * na + nm])
                decoder.ssm_states = list(states[2 * na + nm : 2 * na + 2 * nm])
                for li, rt in enumerate(last_routes):
                    routes_per_layer[li].append(rt.detach().cpu().tolist())
        else:
            def _mk_prefill_hook(li: int):
                def _hk(_mod: Any, args: tuple[Any, ...], _out: Any) -> None:
                    routes_per_layer[li].append(args[1][-1].detach().cpu().tolist())

                return _hk

            hooks = [m.register_forward_hook(_mk_prefill_hook(i)) for i, m in enumerate(moe_modules)]
            try:
                with prefill_ctx:
                    first_logits, seq_len = decoder.prefill(inp)
            finally:
                for h in hooks:
                    h.remove()

        fast_step_logits = [first_logits[0, -1, :].float()]
        cache_pos = torch.tensor([seq_len], dtype=torch.long, device=device)
        states = (
            *decoder.k_caches,
            *decoder.v_caches,
            *decoder.conv_states,
            *decoder.ssm_states,
        )
        decoder.k_caches, decoder.v_caches, decoder.conv_states, decoder.ssm_states = [], [], [], []
        n_state_tensors = len(states)

        for step_i in range(osl - 1):
            tok_t = torch.tensor([[ref_toks[step_i]]], dtype=torch.long, device=device)
            if verify_equivalence and step_i < 4:
                ref_step = decoder._step_logits(tok_t, cache_pos, *states)
            step_out = step_logits_and_routes_fn(tok_t, cache_pos, *states)
            lg = step_out[0]
            if verify_equivalence and step_i < 4:
                d = float((lg.float() - ref_step[0].float()).abs().max().item())
                max_probe_logit_diff = max(max_probe_logit_diff, d)
            cache_pos = step_out[1]
            states = step_out[2 : 2 + n_state_tensors]
            moe_r_tensors = step_out[2 + n_state_tensors :]
            fast_step_logits.append(lg[0, -1, :].float())
            for li, rt in enumerate(moe_r_tensors):
                routes_per_layer[li].append(rt.detach().cpu().tolist())

        torch.accelerator.synchronize()
        na = decoder.num_attn_layers
        nm = decoder.num_mamba_layers
        decoder.k_caches = list(states[0:na])
        decoder.v_caches = list(states[na : 2 * na])
        decoder.conv_states = list(states[2 * na : 2 * na + nm])
        decoder.ssm_states = list(states[2 * na + nm : 2 * na + 2 * nm])

    return torch.stack(fast_step_logits, dim=0), routes_per_layer, max_probe_logit_diff


def _sample_hbm_headroom() -> dict[str, Any]:
    """Query live per-chip HBM usage via tpu-info (rank 0 only)."""
    tpu_info_bin = os.path.join(os.path.dirname(sys.executable), "tpu-info")
    if not os.path.exists(tpu_info_bin):
        tpu_info_bin = "tpu-info"
    try:
        out = subprocess.check_output(
            [tpu_info_bin, "--metric", "hbm_usage"], text=True, stderr=subprocess.STDOUT, timeout=15
        )
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    chips: list[dict[str, float]] = []
    for m in re.finditer(r"([0-9.]+)\s*GiB\s*/\s*([0-9.]+)\s*GiB", out):
        used = float(m.group(1))
        total = float(m.group(2))
        chips.append({"chip": len(chips), "used_gib": round(used, 3), "total_gib": round(total, 3), "free_gib": round(total - used, 3)})
    if not chips:
        return {"raw": out.strip()}
    return {
        "chips": chips,
        "max_used_gib": max(c["used_gib"] for c in chips),
        "min_free_gib": min(c["free_gib"] for c in chips),
        "total_gib_per_chip": chips[0]["total_gib"],
    }


def _static_cache_bytes(decoder: NemotronFastDecoder) -> dict[str, Any]:
    nb = lambda ts: sum(t.numel() * t.element_size() for t in ts)
    k_b, v_b = nb(decoder.k_caches), nb(decoder.v_caches)
    c_b, s_b = nb(decoder.conv_states), nb(decoder.ssm_states)
    tot = k_b + v_b + c_b + s_b
    return {
        "kv_mb": round((k_b + v_b) / 1e6, 2),
        "conv_mb": round(c_b / 1e6, 2),
        "ssm_mb": round(s_b / 1e6, 2),
        "total_static_cache_mb": round(tot / 1e6, 2),
        "total_static_cache_gib": round(tot / (1024**3), 4),
    }


# Frozen Gate 1 v2 band from independent unsharded plain HF eager Control B
# (job-20261129015229-fb4a8e: TF 98.70%, mean slot 96.63%, L1 slot 99.55%, max margin 1.000).
# Control B must remain independent (plain unsharded HF eager, no RowParallelLinearTP or fast-path code).
GATE1_V2_FROZEN_BAND: dict[str, Any] = {
    "source_job_id": "job-20261129015229-fb4a8e",
    "tf_top1_pct_min": 98.20,
    "mean_slot_overlap_pct_min": 95.63,
    "l1_slot_overlap_pct_min": 98.55,
    "max_flip_margin_max": 1.000,
    "require_confirmed_0_inf": True,
}


def evaluate_frozen_gate1_v2(
    arm_summary: dict[str, Any], dt_limit_info: dict[str, Any]
) -> dict[str, Any]:
    """Evaluate a fast-path arm summary against the frozen independent Gate 1 v2 band."""
    tf_pct = float(arm_summary["tf_top1_pct"])
    mean_slot = float(arm_summary["router_top6_summary"]["mean_slot_overlap_pct"])
    l1_slot = float(arm_summary["per_layer_router_top6"][0]["slot_overlap_pct"])
    flips = arm_summary.get("flips") or []
    max_margin = max((float(f["margin"]) for f in flips), default=0.0)
    confirmed_0_inf = bool(dt_limit_info.get("confirmed_0_inf", False))

    checks = {
        "tf_top1_pct": {
            "measured": tf_pct,
            "threshold": f">= {GATE1_V2_FROZEN_BAND['tf_top1_pct_min']}",
            "pass": tf_pct >= GATE1_V2_FROZEN_BAND["tf_top1_pct_min"],
        },
        "mean_slot_overlap_pct": {
            "measured": mean_slot,
            "threshold": f">= {GATE1_V2_FROZEN_BAND['mean_slot_overlap_pct_min']}",
            "pass": mean_slot >= GATE1_V2_FROZEN_BAND["mean_slot_overlap_pct_min"],
        },
        "l1_slot_overlap_pct": {
            "measured": l1_slot,
            "threshold": f">= {GATE1_V2_FROZEN_BAND['l1_slot_overlap_pct_min']}",
            "pass": l1_slot >= GATE1_V2_FROZEN_BAND["l1_slot_overlap_pct_min"],
        },
        "max_flip_margin": {
            "measured": round(max_margin, 6),
            "threshold": f"<= {GATE1_V2_FROZEN_BAND['max_flip_margin_max']}",
            "pass": max_margin <= GATE1_V2_FROZEN_BAND["max_flip_margin_max"],
        },
        "confirmed_0_inf": {
            "measured": confirmed_0_inf,
            "threshold": "== True",
            "pass": confirmed_0_inf is True,
        },
    }
    return {
        "band": GATE1_V2_FROZEN_BAND,
        "verdict": "PASS" if all(c["pass"] for c in checks.values()) else "FAIL",
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", default="parity_noisefloor_result.json")
    parser.add_argument(
        "--arms",
        default="fast",
        help="Comma list from: fast, ctrl_a, ctrl_b, ctrl_b_fp32. Default 'fast' evaluates against the frozen independent Gate 1 v2 band.",
    )
    parser.add_argument(
        "--fix-dt-limit",
        choices=["0", "1"],
        default="1",
        help="1 = apply NemotronH time_step_limit=(0.0, inf) fix to all Mamba layers; 0 = leave unpatched.",
    )
    parser.add_argument(
        "--only-prompts",
        default="",
        help="Optional comma-separated subset of Gate 1 prompt names (e.g. near_max_cache_2048).",
    )
    parser.add_argument(
        "--max-cache-len",
        type=int,
        default=8192,
        help="Static KV cache length for NemotronFastDecoder (default: 8192).",
    )
    parser.add_argument(
        "--boundary-smoke",
        action="store_true",
        help="Also run an ISL=(max_cache_len-128), OSL=129 decoder.generate() boundary smoke + HBM check.",
    )
    parser.add_argument(
        "--long-context-isl",
        type=int,
        default=0,
        help="Optional extra long-context parity prompt ISL (e.g. 7500) evaluated vs eager HIGHEST oracle.",
    )
    parser.add_argument(
        "--long-context-osl",
        type=int,
        default=256,
        help="OSL for --long-context-isl parity prompt (default: 256).",
    )
    parser.add_argument(
        "--suite",
        choices=["v2", "v3"],
        default="v2",
        help="Prompt suite: v2 = 6 prompts / 769 tokens; v3 = 18 prompts / 3,073 tokens (incl. ISL=4600 & 7200).",
    )
    parser.add_argument(
        "--save-ref-tokens",
        default="",
        help="Optional JSON path to save oracle ref_outputs trajectory for paired cross-job comparisons.",
    )
    parser.add_argument(
        "--load-ref-tokens",
        default="",
        help="Optional JSON path to load oracle ref_outputs trajectory instead of regenerating.",
    )
    parser.add_argument(
        "--compare-jsons",
        nargs=2,
        metavar=("JSON_A", "JSON_B"),
        default=None,
        help="CPU-only paired comparison + McNemar test between two saved parity JSONs.",
    )
    parser.add_argument("--arm-a", default="fast_path", help="Arm key in JSON_A for --compare-jsons.")
    parser.add_argument("--arm-b", default="control_b_recurrent_bf16", help="Arm key in JSON_B for --compare-jsons.")
    args = parser.parse_args()

    if args.compare_jsons is not None:
        da = json.load(open(args.compare_jsons[0]))
        db = json.load(open(args.compare_jsons[1]))
        ka = args.arm_a if args.arm_a in da["arms"] else next(iter(da["arms"]))
        kb = args.arm_b if args.arm_b in db["arms"] else next(iter(db["arms"]))
        paired = paired_compare_arms(ka, da["arms"][ka], kb, db["arms"][kb])
        print(json.dumps(paired, indent=2))
        if args.output_json and args.output_json != "parity_noisefloor_result.json":
            with open(args.output_json, "w") as f:
                json.dump(paired, f, indent=2)
        return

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
    fix_dt = args.fix_dt_limit == "1"
    if fix_dt:
        dt_limit_info = nfd.apply_nemotron_h_dt_limit_fix(model)
    else:
        cur = sorted(
            {
                tuple(str(float(x)) for x in blk.mixer.time_step_limit)
                for blk in model.model.layers
                if getattr(blk, "block_type", None) == "linear_attention"
            }
        )
        dt_limit_info = {
            "num_mamba_layers": sum(
                1 for blk in model.model.layers if getattr(blk, "block_type", None) == "linear_attention"
            ),
            "config_time_step_limit": [str(float(v)) for v in model.config.time_step_limit],
            "before_unique": [list(t) for t in cur],
            "after_unique": [list(t) for t in cur],
            "confirmed_0_inf": False,
        }
    if rank == 0:
        print(f"[rank 0] dt_limit_fix={fix_dt} info={dt_limit_info}", flush=True)
    shard_nemotron_h_experts_fast(model, rank, world_size, moe_mode="tp", fix_dt_limit=False)
    model.to(device)

    arms = set(args.arms.split(","))
    need_fast = ("fast" in arms) or args.boundary_smoke or (args.long_context_isl > 0)
    decoder = NemotronFastDecoder(
        model,
        max_cache_len=args.max_cache_len,
        compile_decode=need_fast,
        compile_prefill=need_fast,
        use_spmd_safe=True,
        fullgraph=True,
    )
    step_logits_and_routes_fn = _build_compiled_step_logits_and_routes(decoder) if need_fast else None
    prefill_segment_and_routes_fn = (
        _build_compiled_prefill_segment_and_routes(decoder) if (need_fast and decoder.segmented_prefill) else None
    )
    cache_bytes_info = _static_cache_bytes(decoder)
    dist.barrier()
    hbm_headroom: dict[str, Any] = {}
    if rank == 0:
        hbm_headroom["after_init_static_cache"] = _sample_hbm_headroom()
        print(
            f"[rank 0] max_cache_len={decoder.max_cache_len} static_cache={cache_bytes_info} "
            f"hbm_init={hbm_headroom['after_init_static_cache']}",
            flush=True,
        )

    moe_layer_indices: list[int] = []
    moe_modules: list[FastShardedNemotronHExperts] = []
    for idx, blk in enumerate(model.model.layers):
        if isinstance(getattr(blk, "mixer", None), FastTPNemotronHMoE):
            moe_layer_indices.append(idx)
            moe_modules.append(blk.mixer.experts)

    accepts_cache_pos = "cache_position" in inspect.signature(model.forward).parameters
    prompts = (
        build_gate1_v3_prompts(tokenizer)
        if args.suite == "v3"
        else build_gate1_prompts(tokenizer, max_cache_len=2048)
    )
    if args.only_prompts.strip():
        wanted = {s.strip() for s in args.only_prompts.split(",") if s.strip()}
        prompts = [p for p in prompts if p["name"] in wanted]
        if not prompts:
            raise ValueError(f"--only-prompts matched none: {wanted}")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # 1. Generate (or load) deterministic reference token trajectory under eager HIGHEST
    t0 = time.perf_counter()
    if args.load_ref_tokens:
        saved = json.load(open(args.load_ref_tokens))
        ref_outputs = [saved[p["name"]] for p in prompts]
        if rank == 0:
            print(
                f"[rank 0] Loaded {len(prompts)}-prompt ({sum(len(r) for r in ref_outputs)} tok) "
                f"oracle trajectory from {args.load_ref_tokens}",
                flush=True,
            )
    else:
        ref_outputs: list[list[int]] = []
        set_pallas_moe_decode_enabled(model, False)
        try:
            with torch.inference_mode(), _highest_ctx():
                for p in prompts:
                    inp = torch.tensor([p["input_ids"]], dtype=torch.long, device=device)
                    out = model.generate(
                        input_ids=inp,
                        attention_mask=torch.ones_like(inp),
                        max_new_tokens=p["osl"],
                        min_new_tokens=p["osl"],
                        do_sample=False,
                        pad_token_id=pad_id,
                    )
                    torch.accelerator.synchronize()
                    ref_outputs.append(out[0, p["isl"] :].cpu().tolist())
        finally:
            set_pallas_moe_decode_enabled(model, True)
        if rank == 0:
            print(
                f"[rank 0] Generated {len(prompts)}-prompt ({sum(len(r) for r in ref_outputs)} tok) "
                f"eager HIGHEST trajectory in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if args.save_ref_tokens:
                with open(args.save_ref_tokens, "w") as f:
                    json.dump({p["name"]: r for p, r in zip(prompts, ref_outputs)}, f)

    acc_fast = _ArmAccumulator("fast_path_tp_pallas", moe_layer_indices)
    acc_ctrl_a_pure = _ArmAccumulator("control_a_eager_default_chunked", moe_layer_indices)
    acc_ctrl_a_fp32r = _ArmAccumulator("control_a_eager_default_fp32router_chunked", moe_layer_indices)
    acc_ctrl_b = _ArmAccumulator("control_b_eager_bf16_recurrent", moe_layer_indices)
    acc_ctrl_b_fp32 = _ArmAccumulator("control_b_eager_recurrent_readout_fp32", moe_layer_indices)
    arms = set(args.arms.split(","))
    hf_copy_max_diff = _verify_hf_copy_matches(device) if "ctrl_b_fp32" in arms else None
    router_mode = os.environ.get("NEMOTRON_PREFILL_ROUTER_MODE", "mxu").strip()
    moe_blks = [b for b in model.model.layers if isinstance(getattr(b, "mixer", None), FastTPNemotronHMoE)]
    router_dtypes = {
        "prefill_router_mode": router_mode,
        "num_moe_layers": len(moe_blks),
        "norm_weight_dtypes": sorted({str(b.norm.weight.dtype) for b in moe_blks}),
        "gate_weight_dtypes": sorted({str(b.mixer.gate.weight.dtype) for b in moe_blks}),
        "gate_bias_dtypes": sorted({str(b.mixer.gate.e_score_correction_bias.dtype) for b in moe_blks}),
    }
    if rank == 0:
        print(
            f"[rank 0] arms={sorted(arms)} fast_readout_fp32={decoder.ssm_readout_fp32} "
            f"router={router_dtypes} "
            f"hf_copy_max_diff={hf_copy_max_diff} TORCHINDUCTOR_CACHE_DIR={os.environ.get('TORCHINDUCTOR_CACHE_DIR')}",
            flush=True,
        )
    if hf_copy_max_diff is not None and hf_copy_max_diff != 0.0:
        raise RuntimeError(f"HF selective_state_update copy does not match HF bit-for-bit: {hf_copy_max_diff}")

    max_probe_diff_all = 0.0
    for p_idx, (p, ref_toks) in enumerate(zip(prompts, ref_outputs)):
        tp0 = time.perf_counter()
        isl = p["isl"]
        full_ids = p["input_ids"] + ref_toks[:-1]
        full_inp = torch.tensor([full_ids], dtype=torch.long, device=device)

        ref_logits, ref_routes = _capture_chunked_eager(
            model, moe_modules, full_inp, isl=isl, use_highest=True, force_pure_default_router=False
        )
        if "ctrl_a" in arms:
            a_pure_logits, a_pure_routes = _capture_chunked_eager(
                model, moe_modules, full_inp, isl=isl, use_highest=False, force_pure_default_router=True
            )
            a_fp32r_logits, a_fp32r_routes = _capture_chunked_eager(
                model, moe_modules, full_inp, isl=isl, use_highest=False, force_pure_default_router=False
            )
            acc_ctrl_a_pure.update_prompt(p["name"], ref_logits, a_pure_logits, ref_routes, a_pure_routes)
            acc_ctrl_a_fp32r.update_prompt(p["name"], ref_logits, a_fp32r_logits, ref_routes, a_fp32r_routes)
            del a_pure_logits, a_fp32r_logits
        if "ctrl_b" in arms:
            b_logits, b_routes = _capture_recurrent_eager_bf16(
                model, moe_modules, p["input_ids"], ref_toks, device=device, accepts_cache_pos=accepts_cache_pos
            )
            acc_ctrl_b.update_prompt(p["name"], ref_logits, b_logits, ref_routes, b_routes)
            del b_logits
        if "ctrl_b_fp32" in arms:
            with _hf_readout_fp32_patch():
                b2_logits, b2_routes = _capture_recurrent_eager_bf16(
                    model, moe_modules, p["input_ids"], ref_toks, device=device, accepts_cache_pos=accepts_cache_pos
                )
            acc_ctrl_b_fp32.update_prompt(p["name"], ref_logits, b2_logits, ref_routes, b2_routes)
            del b2_logits
        if "fast" in arms:
            f_logits, f_routes, p_diff = _capture_fast_path(
                decoder,
                step_logits_and_routes_fn,
                moe_modules,
                p["input_ids"],
                ref_toks,
                device=device,
                verify_equivalence=(p_idx == 0),
                prefill_segment_and_routes_fn=prefill_segment_and_routes_fn,
            )
            max_probe_diff_all = max(max_probe_diff_all, p_diff)
            acc_fast.update_prompt(p["name"], ref_logits, f_logits, ref_routes, f_routes)
            del f_logits

        del ref_logits
        gc.collect()
        if rank == 0:
            print(
                f"[rank 0] Completed prompt {p_idx+1}/{len(prompts)} ({p['name']}, isl={isl}, osl={p['osl']}) "
                f"in {time.perf_counter()-tp0:.1f}s (probe_logit_diff={max_probe_diff_all})",
                flush=True,
            )

    dist.barrier()
    if rank == 0:
        hbm_headroom["after_gate1_v2"] = _sample_hbm_headroom()
        print(f"[rank 0] hbm_after_gate1={hbm_headroom['after_gate1_v2']}", flush=True)

    boundary_smoke_info: dict[str, Any] | None = None
    if args.boundary_smoke:
        b_prompts = build_gate1_prompts(tokenizer, max_cache_len=decoder.max_cache_len)
        bp = b_prompts[-1]
        b_inp = torch.tensor([bp["input_ids"]], dtype=torch.long, device=device)
        dist.barrier()
        tb0 = time.perf_counter()
        b_gen = decoder.generate(b_inp, max_new_tokens=bp["osl"], temperature=0.0, ignore_eos=True)
        torch.accelerator.synchronize()
        tb_elapsed = time.perf_counter() - tb0
        dist.barrier()
        if rank == 0:
            hbm_headroom["after_boundary_smoke"] = _sample_hbm_headroom()
            uniq6 = len({tuple(b_gen[i : i + 6]) for i in range(max(1, len(b_gen) - 5))})
            boundary_smoke_info = {
                "prompt_name": bp["name"],
                "isl": bp["isl"],
                "osl": bp["osl"],
                "generated_tokens": len(b_gen),
                "max_cache_pos_written": bp["isl"] + len(b_gen) - 2,
                "elapsed_s": round(tb_elapsed, 3),
                "distinct_6gram_ratio": round(uniq6 / max(1, len(b_gen) - 5), 4),
            }
            print(
                f"[rank 0] boundary_smoke={boundary_smoke_info} hbm_after_boundary={hbm_headroom['after_boundary_smoke']}",
                flush=True,
            )

    long_context_parity: dict[str, Any] | None = None
    if args.long_context_isl > 0:
        lc_isl = int(args.long_context_isl)
        lc_osl = int(args.long_context_osl)
        lc_prompts = build_gate1_prompts(tokenizer, max_cache_len=lc_isl + 128)
        lc_p = lc_prompts[-1]
        lc_p["name"] = f"long_context_isl{lc_isl}_osl{lc_osl}"
        lc_p["osl"] = lc_osl
        assert lc_p["isl"] == lc_isl, f"Expected lc_isl={lc_isl}, got {lc_p['isl']}"
        tlc0 = time.perf_counter()
        set_pallas_moe_decode_enabled(model, False)
        try:
            with torch.inference_mode(), _highest_ctx():
                lc_inp = torch.tensor([lc_p["input_ids"]], dtype=torch.long, device=device)
                lc_out = model.generate(
                    input_ids=lc_inp,
                    attention_mask=torch.ones_like(lc_inp),
                    max_new_tokens=lc_osl,
                    min_new_tokens=lc_osl,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
                torch.accelerator.synchronize()
                lc_ref_toks = lc_out[0, lc_isl:].cpu().tolist()
        finally:
            set_pallas_moe_decode_enabled(model, True)

        lc_full_inp = torch.tensor([lc_p["input_ids"] + lc_ref_toks[:-1]], dtype=torch.long, device=device)
        lc_ref_logits, lc_ref_routes = _capture_chunked_eager(
            model, moe_modules, lc_full_inp, isl=lc_isl, use_highest=True, force_pure_default_router=False
        )
        lc_fast_logits, lc_fast_routes, _ = _capture_fast_path(
            decoder,
            step_logits_and_routes_fn,
            moe_modules,
            lc_p["input_ids"],
            lc_ref_toks,
            device=device,
            verify_equivalence=False,
            prefill_segment_and_routes_fn=prefill_segment_and_routes_fn,
        )
        acc_lc = _ArmAccumulator(lc_p["name"], moe_layer_indices)
        acc_lc.update_prompt(lc_p["name"], lc_ref_logits, lc_fast_logits, lc_ref_routes, lc_fast_routes)
        del lc_ref_logits, lc_fast_logits
        gc.collect()
        if rank == 0:
            long_context_parity = acc_lc.finalize()
            long_context_parity["isl"] = lc_isl
            long_context_parity["osl"] = lc_osl
            long_context_parity["elapsed_s"] = round(time.perf_counter() - tlc0, 1)
            long_context_parity["gate1_v2_frozen_check"] = evaluate_frozen_gate1_v2(
                long_context_parity, dt_limit_info
            )
            print(
                f"[rank 0] long_context_parity ({lc_p['name']}): "
                f"TF_top1={long_context_parity['tf_top1_matches']} ({long_context_parity['tf_top1_pct']}%), "
                f"rms={long_context_parity['logit_mean_rms_diff']}, "
                f"L1_slot={long_context_parity['per_layer_router_top6'][0]['slot_overlap_pct']}%, "
                f"mean_slot={long_context_parity['router_top6_summary']['mean_slot_overlap_pct']}%, "
                f"margins={long_context_parity['margin_exact_counts']}, "
                f"verdict={long_context_parity['gate1_v2_frozen_check']['verdict']}",
                flush=True,
            )

    if rank == 0:
        arm_results = {}
        gate1_v2_frozen = None
        if "fast" in arms:
            fast_key = "fast_path_readout_fp32" if decoder.ssm_readout_fp32 else "fast_path"
            arm_results[fast_key] = acc_fast.finalize()
            gate1_v2_frozen = evaluate_frozen_gate1_v2(arm_results[fast_key], dt_limit_info)
        if "ctrl_a" in arms:
            arm_results["control_a_pure_default"] = acc_ctrl_a_pure.finalize()
            arm_results["control_a_fp32_router"] = acc_ctrl_a_fp32r.finalize()
        if "ctrl_b" in arms:
            arm_results["control_b_recurrent_bf16"] = acc_ctrl_b.finalize()
            print(
                "[rank 0] WARNING: in-run ctrl_b ran on a TP-sharded model; Gate 1 v2 verdict uses the frozen "
                "independent unsharded HF eager Control B band (job-20261129015229-fb4a8e).",
                flush=True,
            )
        if "ctrl_b_fp32" in arms:
            arm_results["control_b_recurrent_readout_fp32"] = acc_ctrl_b_fp32.finalize()
        paired_comparisons: dict[str, Any] = {}
        arm_keys = list(arm_results.keys())
        for i in range(len(arm_keys)):
            for j in range(i + 1, len(arm_keys)):
                ka, kb = arm_keys[i], arm_keys[j]
                paired_comparisons[f"{ka}__vs__{kb}"] = paired_compare_arms(
                    ka, arm_results[ka], kb, arm_results[kb]
                )
        res = {
            "suite": args.suite,
            "num_prompts": len(prompts),
            "total_tf_tokens": sum(p["osl"] for p in prompts),
            "max_cache_len": decoder.max_cache_len,
            "static_cache_bytes": cache_bytes_info,
            "hbm_headroom": hbm_headroom,
            "boundary_smoke": boundary_smoke_info,
            "num_moe_layers": len(moe_layer_indices),
            "moe_model_layer_indices": moe_layer_indices,
            "dt_limit_fix": dt_limit_info,
            "route_probe_max_logit_diff_vs_step_logits": max_probe_diff_all,
            "fast_ssm_readout_fp32": decoder.ssm_readout_fp32,
            "fast_conv_state_fp32": decoder.conv_state_fp32,
            "prefill_router_mode": router_mode,
            "router_dtypes": router_dtypes,
            "prefill_highest": os.environ.get("NEMOTRON_PREFILL_HIGHEST", "0").strip() not in ("0", "false", "False"),
            "hf_copy_max_diff": hf_copy_max_diff,
            "torchinductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
            "gate1_v2_frozen": gate1_v2_frozen,
            "long_context_parity": long_context_parity,
            "paired_comparisons": paired_comparisons,
            "arms": arm_results,
        }
        print("\n=== PARITY_NOISEFLOOR_SUMMARY ===")
        for k, v in res["arms"].items():
            print(
                f"  {k:32s}: TF_top1={v['tf_top1_matches']} ({v['tf_top1_pct']}%), "
                f"rms={v['logit_mean_rms_diff']}, max_abs={v['logit_max_abs_diff']}, "
                f"router_exact_6of6={v['router_top6_summary']['mean_exact_top6_set_pct']}%, "
                f"router_slot_overlap={v['router_top6_summary']['mean_slot_overlap_pct']}%, "
                f"margins={v['margin_exact_counts']}",
                flush=True,
            )
        if gate1_v2_frozen is not None:
            print(f"  GATE1_V2_FROZEN_VERDICT: {gate1_v2_frozen['verdict']} {gate1_v2_frozen['checks']}", flush=True)
        with open(args.output_json, "w") as f:
            json.dump(res, f, indent=2)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
