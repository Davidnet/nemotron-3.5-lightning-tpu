"""Paired GSM8K evaluation (100 fixed seeded test questions, thinking OFF, greedy, max 512 new tokens).

Supports:
  --arm fast       : NemotronFastDecoder (current defaults: TP=4, Pallas k02/iter5, BF16 prefill AR, dt-limit fix)
  --arm native_hf  : 100% unmodified native HF NemotronHForCausalLM 4-stage pipeline (Control B setup, dt-limit fix)
  --compare A B    : Offline paired comparison (accuracy, per-question agreement, exact two-sided McNemar)
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any

os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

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

PROMPT_PREFIX = (
    "Solve the following math problem step by step. "
    "Put your final numerical answer after '#### ' on the last line.\n\n"
)


def _normalize_number(s: str) -> str | None:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        d = Decimal(m.group(0)).normalize()
        # Normalize -0 to 0 and format cleanly
        if d == 0:
            return "0"
        return format(d, "f").rstrip("0").rstrip(".") if "." in format(d, "f") else format(d, "f")
    except InvalidOperation:
        return None


def extract_gold(answer_text: str) -> str | None:
    if "####" in answer_text:
        return _normalize_number(answer_text.split("####")[-1])
    return _normalize_number(answer_text)


def extract_pred(gen_text: str) -> tuple[str | None, str]:
    if "####" in gen_text:
        val = _normalize_number(gen_text.split("####")[-1])
        if val is not None:
            return val, "hash4"
    boxed = re.findall(r"\\boxed\{([^}]+)\}", gen_text)
    if boxed:
        val = _normalize_number(boxed[-1])
        if val is not None:
            return val, "boxed"
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", gen_text)
    if nums:
        val = _normalize_number(nums[-1])
        if val is not None:
            return val, "last_num"
    return None, "none"


def load_gsm8k_sample(n: int = 100, seed: int = 42, cache_path: str | None = None) -> list[dict[str, Any]]:
    if cache_path is None:
        cache_path = os.path.join(os.environ.get("HF_HOME", "/mnt/data/hf_cache"), "gsm8k_test.jsonl")
    p = Path(cache_path)
    if p.exists():
        rows = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    else:
        rows = None
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("openai/gsm8k", "main", split="test")
            rows = [{"question": r["question"], "answer": r["answer"]} for r in ds]
        except Exception:
            # Direct parquet download via huggingface_hub + duckdb (no pyarrow needed)
            import duckdb
            from huggingface_hub import hf_hub_download

            pq = hf_hub_download(
                repo_id="openai/gsm8k",
                filename="main/test-00000-of-00001.parquet",
                repo_type="dataset",
            )
            con = duckdb.connect(":memory:")
            rows = [
                {"question": str(q), "answer": str(a)}
                for q, a in con.execute(f"SELECT question, answer FROM read_parquet('{pq}')").fetchall()
            ]
            con.close()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(rows)), n))
    sample = []
    for idx in indices:
        r = rows[idx]
        sample.append(
            {
                "test_idx": idx,
                "question": r["question"],
                "gold_raw": r["answer"],
                "gold": extract_gold(r["answer"]),
            }
        )
    return sample


def format_prompt(tokenizer: Any, question: str) -> list[int]:
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT_PREFIX + question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer(chat, return_tensors=None)["input_ids"]


def read_model_card_gsm8k() -> dict[str, Any]:
    hf_home = Path(os.environ.get("HF_HOME", "/mnt/data/hf_cache"))
    snap_glob = list(
        (hf_home / "hub" / "models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16" / "snapshots").glob(
            "*/README.md"
        )
    )
    if not snap_glob:
        return {"found": False}
    txt = snap_glob[0].read_text(errors="ignore")
    hits = [ln.strip() for ln in txt.splitlines() if "gsm" in ln.lower() or "math" in ln.lower()]
    return {"found": True, "path": str(snap_glob[0]), "gsm_or_math_lines": hits[:30]}


def run_fast_arm(
    sample: list[dict[str, Any]], max_new_tokens: int, rank: int, world_size: int, device: torch.device
) -> tuple[list[dict[str, Any]], float]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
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
        max_cache_len=2048,
        compile_decode=True,
        use_spmd_safe=True,
        fullgraph=True,
        prefill_segment_size=2048,
        prefill_short_segment_size=256,
        prefill_long_segment_size=0,
    )

    # Warmup compile for bucket=256 and decode
    with torch.inference_mode():
        _ = decoder.generate(
            torch.ones((1, 16), dtype=torch.long, device=device),
            max_new_tokens=2,
            temperature=0.0,
            eos_token_id=tokenizer.eos_token_id,
            ignore_eos=False,
        )
        torch.accelerator.synchronize()
    dist.barrier()

    t0 = time.perf_counter()
    results = []
    eos_id = tokenizer.eos_token_id
    with torch.inference_mode():
        for i, item in enumerate(sample):
            ids = format_prompt(tokenizer, item["question"])
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            gen_ids = decoder.generate(
                inp,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                eos_token_id=eos_id,
                ignore_eos=False,
            )
            txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
            pred, method = extract_pred(txt)
            correct = (pred is not None) and (pred == item["gold"])
            results.append(
                {
                    "test_idx": item["test_idx"],
                    "gold": item["gold"],
                    "pred": pred,
                    "extract_method": method,
                    "correct": correct,
                    "prompt_len": len(ids),
                    "gen_len": len(gen_ids),
                    "gen_ids": gen_ids,
                    "response": txt,
                }
            )
            if rank == 0 and ((i + 1) % 20 == 0 or i == 0):
                acc = 100.0 * sum(r["correct"] for r in results) / len(results)
                print(
                    f"[fast] {i+1}/{len(sample)} acc={acc:.1f}% elapsed={time.perf_counter()-t0:.1f}s "
                    f"(last: gold={item['gold']} pred={pred} len={len(gen_ids)})",
                    flush=True,
                )
    dist.barrier()
    return results, round(time.perf_counter() - t0, 2)


def run_native_hf_arm(
    sample: list[dict[str, Any]],
    max_new_tokens: int,
    rank: int,
    world_size: int,
    device: torch.device,
    checkpoint_path: str | None = None,
) -> tuple[list[dict[str, Any]], float]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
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

    results: list[dict[str, Any]] = []
    start_idx = 0
    if checkpoint_path and Path(checkpoint_path).exists():
        ckpt = json.loads(Path(checkpoint_path).read_text())
        results = ckpt.get("results", [])
        start_idx = len(results)
        if rank == 0:
            print(f"[native_hf] Resuming from checkpoint {checkpoint_path} at {start_idx}/{len(sample)}", flush=True)
    dist.barrier()

    eos_id = int(tokenizer.eos_token_id)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(start_idx, len(sample)):
            item = sample[i]
            ids = format_prompt(tokenizer, item["question"])
            cache = _StageDynamicCache(stage.config)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            # Prefill prompt
            logits = stage.forward_step(
                inp, cache=cache, use_cache=True, past_seen_tokens=0, logits_slice_start=len(ids) - 1
            )
            cache.advance(len(ids))
            if rank == world_size - 1:
                next_tok_t = logits[:, -1, :].argmax(dim=-1).to(torch.int32)
            else:
                next_tok_t = torch.zeros((1,), dtype=torch.int32, device=device)
            dist.all_reduce(next_tok_t, op=dist.ReduceOp.SUM)
            next_tok = int(next_tok_t.item())

            gen_ids = [next_tok]
            cur_len = len(ids)
            while len(gen_ids) < max_new_tokens and next_tok != eos_id:
                step_inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                logits = stage.forward_step(
                    step_inp, cache=cache, use_cache=True, past_seen_tokens=cur_len, logits_slice_start=0
                )
                cache.advance(1)
                cur_len += 1
                if rank == world_size - 1:
                    next_tok_t = logits[:, -1, :].argmax(dim=-1).to(torch.int32)
                else:
                    next_tok_t = torch.zeros((1,), dtype=torch.int32, device=device)
                dist.all_reduce(next_tok_t, op=dist.ReduceOp.SUM)
                next_tok = int(next_tok_t.item())
                gen_ids.append(next_tok)

            txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
            pred, method = extract_pred(txt)
            correct = (pred is not None) and (pred == item["gold"])
            results.append(
                {
                    "test_idx": item["test_idx"],
                    "gold": item["gold"],
                    "pred": pred,
                    "extract_method": method,
                    "correct": correct,
                    "prompt_len": len(ids),
                    "gen_len": len(gen_ids),
                    "gen_ids": gen_ids,
                    "response": txt,
                }
            )
            if rank == 0 and ((i + 1) % 5 == 0 or i == start_idx):
                acc = 100.0 * sum(r["correct"] for r in results) / len(results)
                print(
                    f"[native_hf] {i+1}/{len(sample)} acc={acc:.1f}% elapsed={time.perf_counter()-t0:.1f}s "
                    f"(last: gold={item['gold']} pred={pred} len={len(gen_ids)})",
                    flush=True,
                )
                if checkpoint_path:
                    Path(checkpoint_path).write_text(json.dumps({"results": results}) + "\n")
    dist.barrier()
    return results, round(time.perf_counter() - t0, 2)


def compare_jsons(path_a: str, path_b: str) -> dict[str, Any]:
    da = json.loads(Path(path_a).read_text())
    db = json.loads(Path(path_b).read_text())
    ra, rb = da["results"], db["results"]
    assert len(ra) == len(rb)
    n = len(ra)
    n11 = n10 = n01 = n00 = pred_agree = exact_tok_agree = 0
    for a, b in zip(ra, rb):
        assert a["test_idx"] == b["test_idx"] and a["gold"] == b["gold"]
        if a["pred"] == b["pred"]:
            pred_agree += 1
        if a["gen_ids"] == b["gen_ids"]:
            exact_tok_agree += 1
        if a["correct"] and b["correct"]:
            n11 += 1
        elif a["correct"] and not b["correct"]:
            n10 += 1
        elif not a["correct"] and b["correct"]:
            n01 += 1
        else:
            n00 += 1
    nd = n10 + n01
    k = min(n10, n01)
    p_val = min(1.0, 2.0 * sum(math.comb(nd, i) for i in range(k + 1)) / (2**nd)) if nd else 1.0
    summary = {
        "n_questions": n,
        "arm_a": da["arm"],
        "arm_b": db["arm"],
        "acc_a_pct": round(100.0 * (n11 + n10) / n, 2),
        "acc_a_count": f"{n11+n10}/{n}",
        "acc_b_pct": round(100.0 * (n11 + n01) / n, 2),
        "acc_b_count": f"{n11+n01}/{n}",
        "delta_pp": round(100.0 * (n10 - n01) / n, 2),
        "n11_both_correct": n11,
        "n10_a_only_correct": n10,
        "n01_b_only_correct": n01,
        "n00_both_wrong": n00,
        "per_question_correctness_agree": f"{n11+n00}/{n} ({100.0*(n11+n00)/n:.1f}%)",
        "per_question_pred_agree": f"{pred_agree}/{n} ({100.0*pred_agree/n:.1f}%)",
        "exact_token_seq_agree": f"{exact_tok_agree}/{n} ({100.0*exact_tok_agree/n:.1f}%)",
        "mcnemar_exact_two_sided_p": round(p_val, 4),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["fast", "native_hf"])
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output-json", default="gsm8k_eval.json")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--compare", nargs=2, metavar=("FAST_JSON", "NATIVE_JSON"))
    args = parser.parse_args()

    if args.compare:
        compare_jsons(args.compare[0], args.compare[1])
        return

    dist.init_process_group(backend="tpu")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("tpu")
    pin_rank_to_numa_physical_cores(rank=rank, world_size=world_size, cores_per_rank=16, numa_node=0)

    if rank == 0:
        sample = load_gsm8k_sample(n=args.n, seed=args.seed)
    dist.barrier()
    if rank != 0:
        sample = load_gsm8k_sample(n=args.n, seed=args.seed)

    if args.arm == "fast":
        results, elapsed = run_fast_arm(sample, args.max_new_tokens, rank, world_size, device)
    else:
        results, elapsed = run_native_hf_arm(
            sample, args.max_new_tokens, rank, world_size, device, checkpoint_path=args.checkpoint
        )

    if rank == 0:
        n_corr = sum(r["correct"] for r in results)
        out = {
            "model_id": MODEL_ID,
            "arm": args.arm,
            "n_questions": len(results),
            "seed": args.seed,
            "enable_thinking": False,
            "greedy": True,
            "max_new_tokens": args.max_new_tokens,
            "prompt_prefix": PROMPT_PREFIX,
            "accuracy_count": f"{n_corr}/{len(results)}",
            "accuracy_pct": round(100.0 * n_corr / len(results), 2),
            "mean_gen_tokens": round(sum(r["gen_len"] for r in results) / len(results), 1),
            "elapsed_s": elapsed,
            "model_card_gsm8k_check": read_model_card_gsm8k(),
            "results": results,
        }
        Path(args.output_json).write_text(json.dumps(out, indent=2) + "\n")
        print(
            f"\n=== GSM8K [{args.arm}] {out['accuracy_count']} ({out['accuracy_pct']}%) "
            f"mean_tok={out['mean_gen_tokens']} elapsed={elapsed}s ===",
            flush=True,
        )
        print("model_card_gsm8k_check:", out["model_card_gsm8k_check"], flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
