"""32K Long-Context Teacher-Forced Parity Evaluation (ISL ~30,000, OSL=256) vs Native HF.

Two-stage runner (clean HBM per process):
  1. --arm native_hf : 4-stage unmodified native HF pipeline (dt-limit fix=(0.0, inf), Precision.HIGHEST),
                       prefills ISL=30000 in 2048-tok causal chunks (use_cache=True) and generates 256
                       teacher-forcing reference tokens, saving ref_30k.json + /mnt/data/hf_cache/ref_30k_logits.pt.
  2. --arm fast      : NemotronFastDecoder(max_cache_len=32768) teacher-forced on those exact 256 positions;
                       reports TF top-1 match, flip margin distribution, and full-vocab logit RMS / max_abs.
"""

from __future__ import annotations

import argparse
import contextlib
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
from transformers import AutoModelForCausalLM, AutoTokenizer

import nemotron_fast_decode as nfd
from nemotron_fast_decode import (
    NemotronFastDecoder,
    pin_rank_to_numa_physical_cores,
    shard_nemotron_h_experts_fast,
)
from run_native_hf_ctrlb import NativeHFPipelineStage, _StageDynamicCache

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def _highest_ctx():
    if hasattr(torch, "tpu") and hasattr(torch.tpu, "precision"):
        return torch.tpu.precision(torch.tpu.Precision.HIGHEST)
    return contextlib.nullcontext()


def build_30k_prompt_ids(tokenizer: Any, target_isl: int = 30000) -> list[int]:
    """Build a deterministic ~30,000-token technical document + question prompt."""
    base_paras = [
        "Section {i}: In hybrid state-space and Mixture-of-Experts architectures such as Nemotron-H, "
        "Mamba-2 layers maintain fixed-size recurrent convolutional and SSM states while sparse MoE "
        "layers route each token to top-k experts out of 128 using FP32 sigmoid gating with bias correction. "
        "Full-attention layers interleaved across the 52-layer stack provide exact long-range retrieval "
        "over arbitrary context positions up to 32,768 tokens and beyond.\n",
        "Log {i}: TPU v6e-4 tensor-parallel execution shards Mamba-2 heads and groups, Attention Q/K/V/O "
        "projections, MoE expert intermediate dimensions (I=512 per chip), and the 131,072-entry vocabulary "
        "output projection evenly across 4 chips connected via 2D torus ICI links. Static KV caches and "
        "compiled static-shape segment graphs eliminate dynamic recompilation and host dispatch gaps.\n",
    ]
    needle = (
        "CRITICAL RECORD #4719: The calibration checksum for Sector 9B is 849203, "
        "verified by Lead Engineer Dr. Elena Vasquez on 2026-11-29 at 14:00 UTC.\n"
    )
    chunks = []
    for i in range(1, 700):
        chunks.append(base_paras[i % 2].format(i=i))
        if i == 340:
            chunks.append(needle)
    body = "".join(chunks)
    question = (
        "\n\nBased on the technical logs above, state the exact calibration checksum for Sector 9B, "
        "who verified it, and summarize how Mamba-2 and full-attention layers complement each other "
        "in a 32K-context TPU v6e-4 deployment."
    )
    # Trim body tokens so full chat prompt hits target_isl exactly
    q_ids = tokenizer(question, add_special_tokens=False)["input_ids"]
    body_ids = tokenizer(body, add_special_tokens=False)["input_ids"]
    # Reserve space for chat template wrapper + question
    probe_wrap = tokenizer.apply_chat_template(
        [{"role": "user", "content": "PLACEHOLDER"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    wrap_overhead = len(tokenizer(probe_wrap, return_tensors=None)["input_ids"]) - 1
    need_body = max(128, target_isl - len(q_ids) - wrap_overhead)
    # Repeat if needed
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


def run_native_hf(
    prompt_ids: list[int],
    osl: int,
    rank: int,
    world_size: int,
    device: torch.device,
    out_json: str,
    logits_pt: str,
    prefill_chunk: int = 2048,
) -> None:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    dt_info = nfd.apply_nemotron_h_dt_limit_fix(model)
    assert dt_info["confirmed_0_inf"], f"dt_limit_fix failed: {dt_info}"
    stage = NativeHFPipelineStage(model, rank=rank, world_size=world_size, device=device)
    del model
    gc.collect()
    dist.barrier()

    t0 = time.perf_counter()
    cache = _StageDynamicCache(stage.config)
    isl = len(prompt_ids)
    ref_tokens: list[int] = []
    ref_margins: list[float] = []
    ref_logits_list: list[torch.Tensor] = []

    with torch.inference_mode(), _highest_ctx():
        # Chunked causal prefill (use_cache=True) to stay within 32 GiB HBM on 1-chip attention stage
        pos = 0
        last_logits = None
        while pos < isl:
            end = min(isl, pos + prefill_chunk)
            chunk = torch.tensor([prompt_ids[pos:end]], dtype=torch.long, device=device)
            sl = (end - pos - 1) if end == isl else None
            logits = stage.forward_step(
                chunk, cache=cache, use_cache=True, past_seen_tokens=pos, logits_slice_start=sl
            )
            cache.advance(end - pos)
            if end == isl:
                last_logits = logits
            pos = end
            if rank == 0:
                print(f"[native_hf 30K] prefill {pos}/{isl} ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Decode 256 reference tokens step-by-step
        for step in range(osl):
            if rank == world_size - 1:
                lg = last_logits[0, -1, :].float()
                top2 = torch.topk(lg, k=2)
                tok_id = int(top2.indices[0].item())
                margin = float((top2.values[0] - top2.values[1]).item())
                ref_logits_list.append(lg.to(torch.bfloat16).cpu())
                ref_margins.append(round(margin, 4))
                tok_t = torch.tensor([tok_id], dtype=torch.int32, device=device)
            else:
                tok_t = torch.zeros((1,), dtype=torch.int32, device=device)
            dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
            tok_id = int(tok_t.item())
            ref_tokens.append(tok_id)

            if step < osl - 1:
                step_inp = torch.tensor([[tok_id]], dtype=torch.long, device=device)
                last_logits = stage.forward_step(
                    step_inp, cache=cache, use_cache=True, past_seen_tokens=isl + step, logits_slice_start=0
                )
                cache.advance(1)
            if rank == world_size - 1 and ((step + 1) % 64 == 0 or step == 0):
                print(f"[native_hf 30K] decode {step+1}/{osl} ({time.perf_counter()-t0:.1f}s)", flush=True)

    dist.barrier()
    elapsed = round(time.perf_counter() - t0, 2)
    if rank == world_size - 1:
        Path(logits_pt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(torch.stack(ref_logits_list, dim=0), logits_pt)
        out = {
            "model_id": MODEL_ID,
            "arm": "native_hf_highest_30k",
            "isl": isl,
            "osl": osl,
            "prefill_chunk": prefill_chunk,
            "elapsed_s": elapsed,
            "prompt_ids": prompt_ids,
            "ref_tokens": ref_tokens,
            "ref_margins": ref_margins,
            "logits_pt": logits_pt,
        }
        Path(out_json).write_text(json.dumps(out, indent=2) + "\n")
        print(f"[native_hf 30K] Saved {out_json} and {logits_pt} in {elapsed}s", flush=True)
    dist.barrier()


def run_fast(
    ref_json_path: str,
    max_cache_len: int,
    rank: int,
    world_size: int,
    device: torch.device,
    out_json: str,
) -> None:
    ref = json.loads(Path(ref_json_path).read_text())
    prompt_ids: list[int] = ref["prompt_ids"]
    ref_tokens: list[int] = ref["ref_tokens"]
    ref_margins: list[float] = ref["ref_margins"]
    isl = len(prompt_ids)
    osl = len(ref_tokens)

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
        compile_decode=True,
        use_spmd_safe=True,
        fullgraph=True,
    )

    t0 = time.perf_counter()
    fast_tokens: list[int] = []
    fast_logits_list: list[torch.Tensor] = []

    with torch.inference_mode():
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        logits, cur_len = decoder.prefill(inp)
        torch.accelerator.synchronize()
        states = (*decoder.k_caches, *decoder.v_caches, *decoder.conv_states, *decoder.ssm_states)
        cache_pos = torch.tensor([cur_len], dtype=torch.long, device=device)
        for step in range(osl):
            lg = logits[0, -1, :].float()
            tok_id = int(lg.argmax().item())
            fast_tokens.append(tok_id)
            if rank == 0:
                fast_logits_list.append(lg.to(torch.bfloat16).cpu())
            if step < osl - 1:
                tok_t = torch.tensor([[ref_tokens[step]]], dtype=torch.long, device=device)
                step_out = decoder._step_logits(tok_t, cache_pos, *states)
                logits, cache_pos, states = step_out[0], step_out[1], step_out[2:]
        torch.accelerator.synchronize()

    dist.barrier()
    elapsed = round(time.perf_counter() - t0, 2)
    if rank == 0:
        matches = sum(1 for a, b in zip(fast_tokens, ref_tokens) if a == b)
        flips = [
            {"step": i, "ref_tok": r, "fast_tok": f_, "margin": m}
            for i, (r, f_, m) in enumerate(zip(ref_tokens, fast_tokens, ref_margins))
            if r != f_
        ]
        flip_margins = sorted(x["margin"] for x in flips)
        rms_mean = max_abs = None
        logits_pt = ref.get("logits_pt")
        if logits_pt and Path(logits_pt).exists():
            ref_lg = torch.load(logits_pt, map_location="cpu").float()
            fast_lg = torch.stack(fast_logits_list, dim=0).float()
            diff = (fast_lg - ref_lg).abs()
            rms_mean = round(float(torch.sqrt((diff * diff).mean(dim=-1)).mean().item()), 5)
            max_abs = round(float(diff.max().item()), 5)

        out = {
            "model_id": MODEL_ID,
            "arm": "fast_path_32k_cache",
            "max_cache_len": max_cache_len,
            "isl": isl,
            "osl": osl,
            "tf_top1_matches": f"{matches}/{osl}",
            "tf_top1_pct": round(100.0 * matches / osl, 3),
            "num_flips": len(flips),
            "flip_margin_max": flip_margins[-1] if flip_margins else 0.0,
            "flip_margin_p99": flip_margins[int(0.99 * (len(flip_margins) - 1))] if flip_margins else 0.0,
            "flip_margins_all": flip_margins,
            "logit_mean_rms_diff": rms_mean,
            "logit_max_abs_diff": max_abs,
            "elapsed_s": elapsed,
            "flips": flips,
        }
        Path(out_json).write_text(json.dumps(out, indent=2) + "\n")
        print(
            f"\n=== 30K PARITY [fast vs native_hf] TF={out['tf_top1_matches']} ({out['tf_top1_pct']}%) "
            f"flips={out['num_flips']} max_margin={out['flip_margin_max']} rms={rms_mean} max_abs={max_abs} ===",
            flush=True,
        )
    dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["native_hf", "fast"], required=True)
    parser.add_argument("--target-isl", type=int, default=30000)
    parser.add_argument("--osl", type=int, default=256)
    parser.add_argument("--max-cache-len", type=int, default=32768)
    hf_home = os.environ.get("HF_HOME", "/mnt/data/hf_cache")
    parser.add_argument("--ref-json", default=os.path.join(hf_home, "ref_30k.json"))
    parser.add_argument("--logits-pt", default=os.path.join(hf_home, "ref_30k_logits.pt"))
    parser.add_argument("--output-json", default="parity_30k.json")
    args = parser.parse_args()

    dist.init_process_group(backend="tpu")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("tpu")
    pin_rank_to_numa_physical_cores(rank=rank, world_size=world_size, cores_per_rank=16, numa_node=0)

    if args.arm == "native_hf":
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
        prompt_ids = build_30k_prompt_ids(tokenizer, target_isl=args.target_isl)
        run_native_hf(prompt_ids, args.osl, rank, world_size, device, args.ref_json, args.logits_pt)
    else:
        run_fast(args.ref_json, args.max_cache_len, rank, world_size, device, args.output_json)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
