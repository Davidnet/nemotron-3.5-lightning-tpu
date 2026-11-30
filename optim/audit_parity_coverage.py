"""Multi-prompt greedy parity + MoE expert-coverage audit (New Gate 1) for NemotronFastDecoder.

Evaluates 6 diverse prompts (769 generated greedy tokens total, including a near-boundary
prompt at ISL=1920, OSL=129 that writes up to cache_pos=2047 == max_cache_len - 1):
1. Autoregressive greedy token parity: NemotronFastDecoder vs uncompiled PyTorch eager
   model.generate() under Precision.HIGHEST.
2. Teacher-forced decode step parity across all 769 decode positions: top-1 agreement,
   logit max_abs / mean_rms diff, and exact eager (top1 - top2) logit margin at any flip.
3. MoE routing & Rank-3 tail-channel coverage across all 23 MoE layers x 128 experts
   (2,944 expert slots), plus n-gram repetition check to verify non-degenerate outputs.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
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

from nemotron_fast_decode import (
    FastShardedNemotronHExperts,
    NemotronFastDecoder,
    set_pallas_moe_decode_enabled,
    shard_nemotron_h_experts_fast,
)

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def build_gate1_prompts(tokenizer: Any, max_cache_len: int = 2048) -> list[dict[str, Any]]:
    """Construct 6 diverse prompts covering math, CoT, code, systems, JSON/multilingual, and cache boundary."""
    chat_specs = [
        (
            "chat_math_off",
            "Solve step by step: A freight train leaves Brussels at 08:15 at 72 km/h. "
            "An express train leaves the same station on a parallel track at 09:05 at 112 km/h. "
            "At what clock time does the express overtake the freight train, and how far from Brussels?",
            False,
            128,
        ),
        (
            "chat_cot_on",
            "Fourswitches A, B, C, D each start OFF. You flip every switch whose 1-based index divides k, "
            "for k = 1, 2, 3, 4, and then flip B and C one extra time. Which switches end ON, and why?",
            True,
            128,
        ),
        (
            "chat_code_off",
            "Write a clean Python 3 class `BoundedLRUCache` using `collections.OrderedDict` with `get`, "
            "`put`, and `peek_oldest` methods in O(1) time, plus 4 concise unit assertions.",
            False,
            128,
        ),
        (
            "chat_systems_on",
            "Compare Expert Parallelism (EP) versus Tensor Parallelism inside MoE experts (TP-in-experts) "
            "for batch-size-1 autoregressive LLM decoding on a 4-chip 2x2 torus accelerator.",
            True,
            128,
        ),
        (
            "multilingual_json_off",
            "Return a JSON object with keys `summary_es`, `summary_fr`, `summary_de`, and `boiling_points_k` "
            "explaining why water boils at a lower temperature at 3,500 meters altitude than at sea level, "
            "and listing nitrogen, oxygen, and water normal boiling points in Kelvin.",
            False,
            128,
        ),
    ]

    prompts: list[dict[str, Any]] = []
    for name, msg, thinking, osl in chat_specs:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        ids = tokenizer(rendered, return_tensors=None)["input_ids"]
        prompts.append(
            {
                "name": name,
                "thinking": thinking,
                "input_ids": ids,
                "isl": len(ids),
                "osl": osl,
            }
        )

    # Prompt 6: diverse technical corpus truncated to exact ISL = max_cache_len - 128 = 1920,
    # with OSL = 129 so decode step 128 writes cache_pos = 1920 + 127 = 2047 (exact boundary).
    diverse_blocks = [
        "Section 1 (Thermodynamics & Fluid Mechanics): Compressible nozzle flow transitions from subsonic "
        "to supersonic velocity only at a converging-diverging throat when the back-pressure ratio reaches "
        "the critical value governed by the heat-capacity ratio gamma. ",
        "Section 2 (Compiler Register Allocation): Chaitin-Briggs graph-coloring interference graphs spill "
        "high-degree live ranges to stack or scratchpad memory when K architectural registers cannot color "
        "the clique induced by nested software-pipelined modulo schedules. ",
        "Section 3 (Distributed Consensus): Raft separates leader election, log replication, and safety "
        "by requiring a candidate's last log term and index to be at least as up-to-date as any majority "
        "quorum voter's log before granting a vote. ",
        "Section 4 (Biochemistry & Enzyme Kinetics): Competitive inhibitors raise the apparent Michaelis "
        "constant Km without altering Vmax, whereas uncompetitive inhibitors bind exclusively to the "
        "enzyme-substrate complex and depress both apparent Km and Vmax proportionally. ",
        "Section 5 (Number Theory & Cryptography): Montgomery modular multiplication replaces trial division "
        "by an odd modulus N with bit-shifts modulo R = 2^k, accelerating elliptic-curve scalar ladders. ",
        "Section 6 (Geophysics & Plate Tectonics): Subduction of cold oceanic lithosphere drives slab-pull "
        "forces, mantle wedge partial melting via volatile fluxing, and calc-alkaline volcanic arcs. ",
    ]
    long_doc = "".join(diverse_blocks * 12)
    long_chat = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": (
                    f"{long_doc}\n\nProvide a concise 6-bullet synthesis covering one key quantitative or "
                    "structural principle from each of the six sections above."
                ),
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    suffix_ids = tokenizer(
        "\n\nProvide a concise 6-bullet synthesis covering each of the six sections above.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n",
        return_tensors=None,
        add_special_tokens=False,
    )["input_ids"]
    full_long_ids = tokenizer(long_chat, return_tensors=None)["input_ids"]
    target_isl = max_cache_len - 128  # 1920 when max_cache_len == 2048, 8064 when 8192
    while len(full_long_ids) < target_isl:
        full_long_ids = full_long_ids + full_long_ids
    keep_head = target_isl - len(suffix_ids)
    boundary_ids = full_long_ids[:keep_head] + suffix_ids
    assert len(boundary_ids) == target_isl, f"Expected {target_isl}, got {len(boundary_ids)}"

    prompts.append(
        {
            "name": f"near_max_cache_{max_cache_len}",
            "thinking": False,
            "input_ids": boundary_ids,
            "isl": len(boundary_ids),
            "osl": 129,  # writes cache_pos = 1920..2047 (exact final KV slot!)
        }
    )
    return prompts


def build_gate1_v3_prompts(tokenizer: Any) -> list[dict[str, Any]]:
    """Extended ~3,073-token parity suite (18 prompts):
    - 6 original Gate 1 v2 prompts (769 tokens, incl. ISL=1920/OSL=129)
    - 10 diverse short/medium prompts across domains (10 x 176 = 1,760 tokens)
    - 2 long-context prompts > 4K: ISL=4600/OSL=272 (3 segs) and ISL=7200/OSL=272 (4 segs) (544 tokens)
    Total: 3,073 teacher-forced tokens; every prompt fits max_cache_len=8192 (max end pos 7472).
    """
    prompts = build_gate1_prompts(tokenizer, max_cache_len=2048)

    extra_specs = [
        (
            "algo_dp_off",
            "Implement a Python function `edit_distance_with_ops(a: str, b: str)` that returns both the "
            "Levenshtein distance and a minimal sequence of ('keep'|'replace'|'insert'|'delete', char) operations, "
            "using O(min(m, n)) space for the distance pass or full DP table for reconstruction. Explain complexity.",
            False,
            176,
        ),
        (
            "proof_number_theory_on",
            "Prove that there are infinitely many primes congruent to 3 modulo 4. Structure the proof clearly, "
            "handle the edge case of why N = 4p1...pk - 1 works while +1 does not, and verify on p1=3, p2=7.",
            True,
            176,
        ),
        (
            "sql_analytics_off",
            "Given tables `orders(order_id, customer_id, created_at, amount_cents, status)` and "
            "`customers(customer_id, region, signup_date)`, write a single PostgreSQL query using CTEs and "
            "window functions to compute each region's top 3 customers by 90-day rolling net revenue and their "
            "percentage share of regional revenue.",
            False,
            176,
        ),
        (
            "systems_debug_on",
            "A 4-node distributed inference worker shows a strict period-3 latency spike (every 3rd decode step "
            "is 4x slower) only when host token readback is synchronous, and disappears when pipelined on a "
            "separate D2H stream. Diagnose the likely PJRT/host queue mechanism and list 3 concrete checks.",
            True,
            176,
        ),
        (
            "physics_em_off",
            "Derive the skin depth delta for a good conductor from Maxwell's equations in sinusoidal steady state, "
            "state the approximation omega*epsilon << sigma, and compute delta numerically for copper "
            "(sigma = 5.8e7 S/m) at 60 Hz and 1 GHz.",
            False,
            176,
        ),
        (
            "chem_kinetics_on",
            "Compare SN1 and SN2 nucleophilic substitution mechanisms across substrate structure, stereochemistry, "
            "rate law, solvent effects (polar protic vs polar aprotic), and carbocation rearrangements, with one "
            "concrete example of each.",
            True,
            176,
        ),
        (
            "json_extraction_off",
            "Extract a strict JSON object with keys `incident_id`, `severity`, `affected_services`, "
            "`root_cause`, `mitigation_steps`, and `duration_minutes` from this report: "
            "On 2026-03-14 at 02:18 UTC, alert INC-4821 fired as SEV-2 after checkout-api and billing-worker "
            "experienced 14% 503 errors due to connection-pool exhaustion following a schema migration lock on "
            "payments_ledger. On-call rolled back migration 20260314_02 at 02:41 UTC and increased pool size "
            "from 32 to 96; full recovery was confirmed at 02:53 UTC.",
            False,
            176,
        ),
        (
            "literary_analysis_off",
            "Compare how unreliable narration functions in Kazuo Ishiguro's 'The Remains of the Day' versus "
            "Edgar Allan Poe's 'The Tell-Tale Heart', focusing on linguistic cues, pacing, and reader complicity.",
            False,
            176,
        ),
        (
            "multilingual_tech_off",
            "Write a concise technical explanation of why bfloat16 preserves float32's dynamic range at the cost "
            "of mantissa precision, first in Spanish (3 sentences), then in French (3 sentences), then in Japanese "
            "(3 sentences).",
            False,
            176,
        ),
        (
            "tool_planning_on",
            "You have read-only tools `search_logs(service, since)`, `query_metrics(promql)`, and "
            "`describe_deploy(sha)`. A user reports p99 latency doubled 10 minutes ago after a canary rollout. "
            "Draft a minimal 4-step diagnostic plan specifying exact tool calls, what hypothesis each step tests, "
            "and the rollback criterion.",
            True,
            176,
        ),
    ]

    for name, msg, thinking, osl in extra_specs:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        ids = tokenizer(rendered, return_tensors=None)["input_ids"]
        prompts.append(
            {
                "name": name,
                "thinking": thinking,
                "input_ids": ids,
                "isl": len(ids),
                "osl": osl,
            }
        )

    # 2 long-context prompts > 4K (ISL=4600/OSL=272 and ISL=7200/OSL=272)
    long_specs = [
        (
            "long_ctx_4600",
            4600,
            272,
            False,
            [
                "Module A (TPU Systolic Arrays): Matrix multiply units (MXUs) execute 128x128 or 256x256 "
                "outer-product tiles with BF16 inputs and FP32 accumulators, making arithmetic intensity and "
                "VMEM double-buffering the primary determinants of roofline utilization. ",
                "Module B (Hybrid SSM-Attention): Interleaving Mamba-2 state-space layers with sparse full "
                "attention layers reduces KV cache growth by 8x while preserving exact needle-in-a-haystack "
                "retrieval across multi-kilotoken contexts. ",
                "Module C (Mixture-of-Experts Sharding): Tensor parallelism inside routed experts eliminates "
                "cross-chip token-routing imbalance at small batch sizes by giving every rank an identical "
                "fraction of all K active experts per token. ",
                "Module D (Memory-Mapped Serving): Static cache allocation avoids dynamic recompilation and "
                "fragmentation on accelerators, enabling predictable tail latency under streaming workloads. ",
            ],
            "\n\nSummarize the four architectural modules above into 4 numbered engineering takeaways, "
            "highlighting one concrete quantitative tradeoff in each.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n",
        ),
        (
            "long_ctx_7200",
            7200,
            272,
            True,
            [
                "Chapter 1 (Numerical Stability in State-Space Models): Discretization step sizes dt govern "
                "exponential decay exp(A * dt); clamping dt above zero introduces spurious decay on padded "
                "or low-salience tokens and compounds across 23 recurrent layers. ",
                "Chapter 2 (Distributed All-Reduce Topology): On a 2x2 2D torus, small-payload collective "
                "latency is dominated by link startup and host-launch skew rather than bisection bandwidth, "
                "whereas multi-megabyte prefill reductions are bandwidth-bound. ",
                "Chapter 3 (Grouped Matrix Multiplication): Sorting routed token-expert assignments into "
                "contiguous expert buckets allows ragged grouped matmuls to skip inactive experts, cutting "
                "MoE prefill FLOPs by E/K while preserving exact per-token weighted sums. ",
                "Chapter 4 (Verification Methodology): Paired teacher-forced evaluations against an IEEE-754 "
                "FP32 oracle with margin histograms and McNemar tests distinguish genuine numerical regressions "
                "from 1-ULP tie flips on near-zero logit margins. ",
            ],
            "\n\nSynthesize how Chapters 1 through 4 connect into a single end-to-end verification and "
            "optimization checklist for hybrid SSM-MoE serving.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n",
        ),
    ]

    for name, target_isl, osl, thinking, blocks, suffix_txt in long_specs:
        doc = "".join(blocks * 20)
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": doc}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=thinking,
        )
        full_ids = tokenizer(rendered, return_tensors=None)["input_ids"]
        suffix_ids = tokenizer(suffix_txt, return_tensors=None, add_special_tokens=False)["input_ids"]
        while len(full_ids) < target_isl:
            full_ids = full_ids + full_ids
        keep_head = target_isl - len(suffix_ids)
        ids = full_ids[:keep_head] + suffix_ids
        assert len(ids) == target_isl, f"{name}: expected {target_isl}, got {len(ids)}"
        prompts.append(
            {
                "name": name,
                "thinking": thinking,
                "input_ids": ids,
                "isl": len(ids),
                "osl": osl,
            }
        )

    return prompts


def _distinct_6gram_ratio(tokens: list[int]) -> float:
    if len(tokens) < 6:
        return 1.0
    ngrams = [tuple(tokens[i : i + 6]) for i in range(len(tokens) - 5)]
    return round(len(set(ngrams)) / len(ngrams), 4)


def run_gate1_audit(
    model: torch.nn.Module,
    decoder: NemotronFastDecoder,
    tokenizer: Any,
    device: torch.device,
    rank: int,
    world_size: int,
    include_teacher_forced: bool = True,
) -> dict[str, Any]:
    """Run the 6-prompt Gate 1 parity + expert-coverage audit."""
    prompts = build_gate1_prompts(tokenizer, max_cache_len=decoder.max_cache_len)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    def _highest_ctx():
        return torch.tpu.precision(torch.tpu.Precision.HIGHEST)

    def _decoder_prefill_ctx():
        if os.environ.get("NEMOTRON_PREFILL_HIGHEST", "0") == "1":
            return _highest_ctx()
        return contextlib.nullcontext()

    moe_modules: list[FastShardedNemotronHExperts] = [
        m for m in model.modules() if isinstance(m, FastShardedNemotronHExperts)
    ]
    num_moe_layers = len(moe_modules)
    num_experts = moe_modules[0].num_experts if moe_modules else 128

    # Verify Rank-3 zero-padding & active unpadded weight energy in TP mode
    local_pad_max_abs = 0.0
    local_real_nonzero_experts = 0
    if moe_modules and moe_modules[0].moe_mode == "tp":
        for m in moe_modules:
            inter_full = 1856
            i_start = rank * m.tp_inter_unpadded
            real_w = max(0, min(m.tp_inter_unpadded, inter_full - i_start))
            if real_w > 0:
                norms = m.up_proj[:, :real_w, :].float().abs().amax(dim=(1, 2))
                local_real_nonzero_experts += int((norms > 0).sum().item())
            if real_w < m.tp_inter_padded:
                pad_slice_up = float(m.up_proj[:, real_w:, :].float().abs().max().item())
                pad_slice_down = float(m.down_proj[:, :, real_w:].float().abs().max().item())
                local_pad_max_abs = max(local_pad_max_abs, pad_slice_up, pad_slice_down)

    if world_size > 1 and dist.is_initialized():
        pad_vec = torch.zeros((world_size,), dtype=torch.float32, device=device)
        pad_vec[rank] = local_pad_max_abs
        dist.all_reduce(pad_vec, op=dist.ReduceOp.SUM)
        global_pad_max_abs = float(pad_vec.max().item())
        rank3_real = torch.tensor(
            [float(local_real_nonzero_experts) if rank == world_size - 1 else 0.0],
            dtype=torch.float32,
            device=device,
        )
        dist.all_reduce(rank3_real, op=dist.ReduceOp.SUM)
        rank3_nonzero_expert_slots = int(round(float(rank3_real.item())))
    else:
        global_pad_max_abs = local_pad_max_abs
        rank3_nonzero_expert_slots = local_real_nonzero_experts

    prefill_sets: list[set[int]] = [set() for _ in range(num_moe_layers)]
    decode_sets: list[set[int]] = [set() for _ in range(num_moe_layers)]
    decode_expert_hits = 0
    prefill_expert_hits = 0

    def _make_hook(layer_i: int):
        def _hook(_mod: Any, args: tuple[Any, ...], _out: Any) -> None:
            nonlocal decode_expert_hits, prefill_expert_hits
            x_in, topk_idx = args[0], args[1]
            flat_ids = topk_idx.detach().cpu().reshape(-1).tolist()
            if int(x_in.shape[0]) == 1:
                decode_sets[layer_i].update(flat_ids)
                decode_expert_hits += len(flat_ids)
            else:
                prefill_sets[layer_i].update(flat_ids)
                prefill_expert_hits += len(flat_ids)

        return _hook

    # Phase A: Eager reference generation + routing coverage hooks
    hooks = [m.register_forward_hook(_make_hook(i)) for i, m in enumerate(moe_modules)]
    ref_outputs: list[list[int]] = []
    t_eager0 = time.perf_counter()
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
                ref_toks = out[0, p["isl"] :].cpu().tolist()
                ref_outputs.append(ref_toks)
    finally:
        for h in hooks:
            h.remove()
        set_pallas_moe_decode_enabled(model, True)
    eager_elapsed_s = time.perf_counter() - t_eager0

    # Phase B: Fast compiled autoregressive generation
    fast_outputs: list[list[int]] = []
    t_fast0 = time.perf_counter()
    for p in prompts:
        inp = torch.tensor([p["input_ids"]], dtype=torch.long, device=device)
        gen = decoder.generate(
            inp, max_new_tokens=p["osl"], temperature=0.0, ignore_eos=True
        )
        torch.accelerator.synchronize()
        fast_outputs.append(gen)
    fast_elapsed_s = time.perf_counter() - t_fast0

    # Phase C: Teacher-forced single-step parity across all 769 decode tokens
    tf_PromptStats: list[dict[str, Any]] = []
    total_tf_steps = 0
    total_tf_top1_matches = 0
    max_logit_abs_diff_all = 0.0
    all_rms_diffs: list[float] = []

    if include_teacher_forced:
        with torch.inference_mode():
            for p, ref_toks in zip(prompts, ref_outputs):
                osl = p["osl"]
                isl = p["isl"]
                # Eager full-sequence teacher-forced logits on [prompt + ref_toks[:-1]]
                full_ids = p["input_ids"] + ref_toks[:-1]
                full_inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                set_pallas_moe_decode_enabled(model, False)
                with _highest_ctx():
                    eager_logits_seq = model(input_ids=full_inp, use_cache=False).logits[
                        0, isl - 1 :, :
                    ].float()  # [osl, V]
                    torch.accelerator.synchronize()
                set_pallas_moe_decode_enabled(model, True)

                # Fast decoder teacher-forced logits: prefill + (osl - 1) _step_logits calls
                inp = torch.tensor([p["input_ids"]], dtype=torch.long, device=device)
                with _decoder_prefill_ctx():
                    first_logits, seq_len = decoder.prefill(inp)
                fast_step_logits = [first_logits[0, -1, :].float()]
                cache_pos = torch.tensor([seq_len], dtype=torch.long, device=device)
                states = (
                    *decoder.k_caches,
                    *decoder.v_caches,
                    *decoder.conv_states,
                    *decoder.ssm_states,
                )
                decoder.k_caches, decoder.v_caches, decoder.conv_states, decoder.ssm_states = (
                    [],
                    [],
                    [],
                    [],
                )
                use_decode_highest = os.environ.get("NEMOTRON_DECODE_HIGHEST", "0") == "1"
                d_ctx = _highest_ctx() if use_decode_highest else contextlib.nullcontext()
                with d_ctx:
                    for step_i in range(osl - 1):
                        tok_t = torch.tensor([[ref_toks[step_i]]], dtype=torch.long, device=device)
                        step_out = decoder._step_logits(tok_t, cache_pos, *states)
                        lg, cache_pos, states = step_out[0], step_out[1], step_out[2:]
                        fast_step_logits.append(lg[0, -1, :].float())

                na = decoder.num_attn_layers
                nm = decoder.num_mamba_layers
                decoder.k_caches = list(states[0:na])
                decoder.v_caches = list(states[na : 2 * na])
                decoder.conv_states = list(states[2 * na : 2 * na + nm])
                decoder.ssm_states = list(states[2 * na + nm : 2 * na + 2 * nm])

                fast_logits_seq = torch.stack(fast_step_logits, dim=0)  # [osl, V]
                diff = (fast_logits_seq - eager_logits_seq).abs()
                p_max_abs = float(diff.max().item())
                p_rms = float(torch.sqrt((diff * diff).mean()).item())
                max_logit_abs_diff_all = max(max_logit_abs_diff_all, p_max_abs)
                all_rms_diffs.append(p_rms)

                eager_top2 = torch.topk(eager_logits_seq, k=2, dim=-1)
                eager_top1_ids = eager_top2.indices[:, 0]
                eager_margins = (eager_top2.values[:, 0] - eager_top2.values[:, 1]).cpu().tolist()
                fast_top1_ids = fast_logits_seq.argmax(dim=-1)
                matches = (eager_top1_ids == fast_top1_ids).cpu().tolist()
                n_match = sum(1 for m in matches if m)
                total_tf_steps += osl
                total_tf_top1_matches += n_match

                flips = []
                for idx_s, ok in enumerate(matches):
                    if not ok and len(flips) < 5:
                        flips.append(
                            {
                                "step": idx_s,
                                "eager_tok": int(eager_top1_ids[idx_s].item()),
                                "fast_tok": int(fast_top1_ids[idx_s].item()),
                                "eager_top1_minus_top2_margin": round(eager_margins[idx_s], 6),
                            }
                        )
                tf_PromptStats.append(
                    {
                        "tf_top1_matches": f"{n_match}/{osl}",
                        "tf_top1_agreement_pct": round(100.0 * n_match / osl, 2),
                        "logit_max_abs_diff": round(p_max_abs, 5),
                        "logit_rms_diff": round(p_rms, 5),
                        "flips": flips,
                    }
                )
                del eager_logits_seq, fast_logits_seq, diff
                gc.collect()

    prompt_reports = []
    total_ar_tokens = 0
    total_ar_exact = 0
    exact_full_prompts = 0

    for idx_p, (p, ref_toks, fast_toks) in enumerate(zip(prompts, ref_outputs, fast_outputs)):
        osl = p["osl"]
        exact_tok = sum(1 for a, b in zip(ref_toks, fast_toks) if a == b)
        prefix_len = 0
        for a, b in zip(ref_toks, fast_toks):
            if a == b:
                prefix_len += 1
            else:
                break
        if exact_tok == osl:
            exact_full_prompts += 1
        total_ar_tokens += osl
        total_ar_exact += exact_tok

        entry: dict[str, Any] = {
            "name": p["name"],
            "isl": p["isl"],
            "osl": osl,
            "max_cache_pos_written": p["isl"] + osl - 2,
            "autoregressive_exact_match": f"{exact_tok}/{osl}",
            "autoregressive_prefix_match": prefix_len,
            "distinct_6gram_ratio": _distinct_6gram_ratio(fast_toks),
            "sample_text_head": tokenizer.decode(fast_toks[:36], skip_special_tokens=False)[:180],
        }
        if exact_tok < osl:
            entry["first_divergence"] = {
                "step": prefix_len,
                "ref_tok": ref_toks[prefix_len],
                "fast_tok": fast_toks[prefix_len],
            }
        if include_teacher_forced:
            entry.update(tf_PromptStats[idx_p])
        prompt_reports.append(entry)

    total_slots = num_moe_layers * num_experts
    decode_unique = sum(len(s) for s in decode_sets)
    union_sets = [a | b for a, b in zip(prefill_sets, decode_sets)]
    total_unique = sum(len(s) for s in union_sets)
    per_layer_decode_counts = [len(s) for s in decode_sets]
    per_layer_union_counts = [len(s) for s in union_sets]

    tf_rate = (
        round(100.0 * total_tf_top1_matches / total_tf_steps, 3)
        if total_tf_steps > 0
        else None
    )
    ar_rate = round(100.0 * total_ar_exact / total_ar_tokens, 3)
    min_6gram = min(r["distinct_6gram_ratio"] for r in prompt_reports)

    mean_rms = round(statistics.mean(all_rms_diffs), 5) if all_rms_diffs else None

    # Gate 1 pass criteria (calibrated to Step 1 TP baseline: TF top-1 97.92%, mean RMS 0.2566):
    # - Zero non-zero padding leakage across all TP ranks (global_pad_max_abs == 0.0)
    # - Teacher-forced top-1 agreement >= 97.5% across all 769 positions & mean logit RMS <= 0.30
    # - Non-looping coherent outputs across all 6 prompts including cache_pos == 2047 boundary
    gate1_pass = (
        global_pad_max_abs == 0.0
        and (tf_rate is None or tf_rate >= 97.5)
        and (mean_rms is None or mean_rms <= 0.30)
        and min_6gram >= 0.90
    )

    return {
        "gate1_pass": gate1_pass,
        "num_prompts": len(prompts),
        "total_generated_tokens": total_ar_tokens,
        "autoregressive_exact_prompts": f"{exact_full_prompts}/{len(prompts)}",
        "autoregressive_token_match": f"{total_ar_exact}/{total_ar_tokens}",
        "autoregressive_token_match_pct": ar_rate,
        "teacher_forced_top1_match": (
            f"{total_tf_top1_matches}/{total_tf_steps}" if include_teacher_forced else None
        ),
        "teacher_forced_top1_pct": tf_rate,
        "teacher_forced_logit_max_abs_diff": (
            round(max_logit_abs_diff_all, 5) if include_teacher_forced else None
        ),
        "teacher_forced_logit_mean_rms_diff": (
            round(statistics.mean(all_rms_diffs), 5) if all_rms_diffs else None
        ),
        "min_distinct_6gram_ratio": min_6gram,
        "expert_coverage": {
            "num_moe_layers": num_moe_layers,
            "experts_per_layer": num_experts,
            "total_expert_slots": total_slots,
            "decode_expert_activations": decode_expert_hits,
            "prefill_expert_activations": prefill_expert_hits,
            "decode_unique_slots_hit": decode_unique,
            "decode_coverage_pct": round(100.0 * decode_unique / total_slots, 2),
            "prefill_plus_decode_unique_slots_hit": total_unique,
            "prefill_plus_decode_coverage_pct": round(100.0 * total_unique / total_slots, 2),
            "per_layer_decode_unique_min_med_max": [
                min(per_layer_decode_counts),
                float(statistics.median(per_layer_decode_counts)),
                max(per_layer_decode_counts),
            ],
            "per_layer_total_unique_min_med_max": [
                min(per_layer_union_counts),
                float(statistics.median(per_layer_union_counts)),
                max(per_layer_union_counts),
            ],
            "tp_zero_pad_max_abs": global_pad_max_abs,
            "rank3_tail_nonzero_expert_slots": rank3_nonzero_expert_slots,
        },
        "timing_s": {
            "eager_ref_s": round(eager_elapsed_s, 2),
            "fast_decode_s": round(fast_elapsed_s, 2),
        },
        "prompts": prompt_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--moe-mode",
        choices=["tp", "ep"],
        default=os.environ.get("NEMOTRON_MOE_MODE", "tp").lower().strip(),
    )
    parser.add_argument("--output-json", default="audit_parity_coverage_result.json")
    args = parser.parse_args()

    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("tpu")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    replaced = shard_nemotron_h_experts_fast(model, rank, world_size, moe_mode=args.moe_mode)
    model.to(device)
    decoder = NemotronFastDecoder(
        model, max_cache_len=8192, compile_decode=True, use_spmd_safe=True, fullgraph=True
    )
    if rank == 0:
        print(
            f"[rank 0] Loaded & sharded {replaced} MoE layers (moe_mode={args.moe_mode}) "
            f"in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    report = run_gate1_audit(
        model=model,
        decoder=decoder,
        tokenizer=tokenizer,
        device=device,
        rank=rank,
        world_size=world_size,
        include_teacher_forced=True,
    )
    report["moe_mode"] = args.moe_mode
    report["accelerator"] = "v6e-4"
    report["world_size"] = world_size

    if rank == 0:
        print("\n=== GATE1_AUDIT_JSON ===", flush=True)
        print(json.dumps(report, indent=2), flush=True)
        with open(args.output_json, "w") as f:
            json.dump(report, f, indent=2)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
