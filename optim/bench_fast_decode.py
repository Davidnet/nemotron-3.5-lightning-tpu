"""Benchmark + Gate 1-2 parity/sanity verification for NemotronFastDecoder (TP-in-experts vs EP A/B)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time

os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401
from transformers import AutoModelForCausalLM, AutoTokenizer

from audit_parity_coverage import run_gate1_audit
from nemotron_fast_decode import (
    NemotronFastDecoder,
    pin_rank_to_numa_physical_cores,
    shard_nemotron_h_experts_fast,
)

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def _bench_shape(decoder, tokenizer, device, rank, isl: int, osl: int, n_runs: int = 5):
    long_prompt = "Explain how hybrid Mamba-2 and MoE architectures work on TPUs. " * 260
    ids = tokenizer(long_prompt, return_tensors=None)["input_ids"]
    while len(ids) < isl:
        ids = ids + ids
    ids = ids[:isl]
    assert len(ids) == isl, f"Expected {isl} prompt tokens, got {len(ids)}"
    inp = torch.tensor([ids], dtype=torch.long, device=device)

    # 1 warmup
    _ = decoder.generate(inp, max_new_tokens=16, temperature=0.0, ignore_eos=True)
    torch.accelerator.synchronize()
    dist.barrier()

    was_gc = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        ttfts, tpots, itls_all, e2els = [], [], [], []
        for run_idx in range(n_runs):
            dist.barrier()
            tok_times: list[float] = []
            t0 = time.perf_counter()

            def _on_tok(_tok: int) -> None:
                tok_times.append(time.perf_counter())

            _ = decoder.generate(
                inp,
                max_new_tokens=osl,
                temperature=0.0,
                ignore_eos=True,
                on_token_callback=_on_tok,
            )
            t_end = time.perf_counter()
            ttft = (tok_times[0] - t0) * 1000.0
            step_itls = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
            tpot = statistics.mean(step_itls)
            e2el = (t_end - t0) * 1000.0
            ttfts.append(ttft)
            tpots.append(tpot)
            itls_all.extend(step_itls)
            e2els.append(e2el)
            if rank == 0:
                print(
                    f"[rank 0] isl{isl}_osl{osl} streaming {run_idx+1}/{n_runs}: "
                    f"TTFT={ttft:.2f} ms, TPOT={tpot:.2f} ms ({1000.0/tpot:.2f} tok/s/user), E2EL={e2el:.2f} ms",
                    flush=True,
                )

        # Zero-sync non-streaming
        nosync_e2els = []
        for _ in range(3):
            dist.barrier()
            t0 = time.perf_counter()
            _ = decoder.generate(inp, max_new_tokens=osl, temperature=0.0, ignore_eos=True)
            torch.accelerator.synchronize()
            nosync_e2els.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if was_gc:
            gc.enable()

    itls_sorted = sorted(itls_all)
    p50_tpot = statistics.median(tpots)
    p50_ttft = statistics.median(ttfts)
    p50_itl = statistics.median(itls_sorted)
    p99_itl = itls_sorted[int(0.99 * (len(itls_sorted) - 1))]
    p50_e2el = statistics.median(e2els)
    p50_nosync = statistics.median(nosync_e2els)
    implied_tpot = (p50_nosync - p50_ttft) / (osl - 1)
    return {
        "isl": isl,
        "osl": osl,
        "completed": n_runs,
        "failed": 0,
        "ttft_p50_ms": round(p50_ttft, 2),
        "tpot_p50_ms": round(p50_tpot, 2),
        "itl_p50_ms": round(p50_itl, 2),
        "itl_p99_ms": round(p99_itl, 2),
        "e2el_p50_ms": round(p50_e2el, 2),
        "prefill_tok_s": round(isl / (p50_ttft / 1000.0), 2),
        "output_tok_s_per_user": round(1000.0 / p50_tpot, 2),
        "total_tokens_per_s": round((isl + osl) / (p50_e2el / 1000.0), 2),
        "nosync_e2el_p50_ms": round(p50_nosync, 2),
        "nosync_implied_tpot_ms": round(implied_tpot, 2),
        "nosync_tok_s_per_user": round(1000.0 / implied_tpot, 2),
    }


def _sample_tpu_hbm() -> dict | None:
    tpu_info_bin = os.path.join(os.path.dirname(sys.executable), "tpu-info")
    if not os.path.exists(tpu_info_bin):
        tpu_info_bin = "tpu-info"
    try:
        out = subprocess.check_output(
            [tpu_info_bin, "--metric", "hbm_usage"], text=True, stderr=subprocess.STDOUT, timeout=10
        )
    except Exception:
        return None
    chips = []
    for m in re.finditer(r"([0-9.]+)\s*GiB\s*/\s*([0-9.]+)\s*GiB", out):
        u, t = float(m.group(1)), float(m.group(2))
        chips.append({"chip": len(chips), "used_gib": round(u, 3), "total_gib": round(t, 3), "free_gib": round(t - u, 3)})
    if not chips:
        return None
    return {"max_used_gib": max(c["used_gib"] for c in chips), "min_free_gib": min(c["free_gib"] for c in chips), "total_gib": chips[0]["total_gib"], "chips": chips}


def _measure_prefill_peak_hbm_and_moe(decoder, tokenizer, device, rank, isl: int) -> dict:
    """Run 1 unperturbed prefill while rank 0 polls tpu-info for peak HBM, plus 1 synced MoE-timed prefill."""
    long_prompt = "Explain how hybrid Mamba-2 and MoE architectures work on TPUs. " * 260
    ids = tokenizer(long_prompt, return_tensors=None)["input_ids"]
    while len(ids) < isl:
        ids = ids + ids
    inp = torch.tensor([ids[:isl]], dtype=torch.long, device=device)

    stop_ev = threading.Event()
    peak_rec = {"max_used_gib": 0.0, "min_free_gib": 999.0, "total_gib": 31.24, "samples": 0}

    def _poller() -> None:
        while not stop_ev.is_set():
            s = _sample_tpu_hbm()
            if s is not None:
                peak_rec["samples"] += 1
                peak_rec["total_gib"] = s["total_gib"]
                if s["max_used_gib"] > peak_rec["max_used_gib"]:
                    peak_rec["max_used_gib"] = s["max_used_gib"]
                    peak_rec["min_free_gib"] = s["min_free_gib"]
            time.sleep(0.03)

    dist.barrier()
    th = threading.Thread(target=_poller, daemon=True) if rank == 0 else None
    if th is not None:
        th.start()
    with torch.inference_mode():
        for _ in range(3 if decoder.segmented_prefill else 1):
            _ = decoder.prefill(inp)
            torch.accelerator.synchronize()
    dist.barrier()
    if th is not None:
        stop_ev.set()
        th.join(timeout=5.0)

    if decoder.segmented_prefill:
        return {
            "isl": isl,
            "peak_hbm": peak_rec,
            "moe_prefill_ms_sum": None,
            "moe_layers_timed": 0,
        }

    # Also time MoE prefill share cleanly via hooks (1 pass, after timing & peak HBM)
    moe_times: list[float] = []
    t_holder = [0.0]
    hooks = []
    for blk in decoder.model.model.layers:
        mixer = getattr(blk, "mixer", None)
        if hasattr(mixer, "experts") and hasattr(mixer.experts, "prefill_chunk_size"):
            def _pre(_m, _inp):
                torch.accelerator.synchronize()
                t_holder[0] = time.perf_counter()
            def _post(_m, _inp, _out):
                torch.accelerator.synchronize()
                moe_times.append((time.perf_counter() - t_holder[0]) * 1000.0)
            hooks.append(mixer.register_forward_pre_hook(_pre))
            hooks.append(mixer.register_forward_hook(_post))
    dist.barrier()
    with torch.inference_mode():
        _ = decoder.prefill(inp)
        torch.accelerator.synchronize()
    for h in hooks:
        h.remove()
    dist.barrier()
    return {
        "isl": isl,
        "peak_hbm": peak_rec,
        "moe_prefill_ms_sum": round(sum(moe_times), 2),
        "moe_layers_timed": len(moe_times),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--moe-mode",
        choices=["tp", "ep"],
        default=os.environ.get("NEMOTRON_MOE_MODE", "tp").lower().strip(),
        help="MoE sharding mode: 'tp' (128 experts/rank, I=512) or 'ep' (32 experts/rank, I=1920).",
    )
    parser.add_argument(
        "--prefill-highest",
        choices=["0", "1"],
        default=os.environ.get("NEMOTRON_PREFILL_HIGHEST", "0").strip(),
        help="1 = full prefill under Precision.HIGHEST; 0 = scope Precision.HIGHEST to FP32 router only.",
    )
    parser.add_argument(
        "--skip-gate1",
        action="store_true",
        help="Skip Gate 1 audit when running latency-only re-measurement.",
    )
    parser.add_argument(
        "--max-cache-len",
        type=int,
        default=8192,
        help="Static KV cache length (auto-raised to >= max(isl+osl) rounded up to 128).",
    )
    parser.add_argument(
        "--shapes",
        default="1024:128,1920:128",
        help="Comma-separated ISL:OSL pairs to benchmark (default: 1024:128,1920:128).",
    )
    parser.add_argument(
        "--measure-peak-hbm",
        action="store_true",
        help="After timed runs, poll tpu-info during 1 prefill of the largest ISL and time 23 MoE layers.",
    )
    parser.add_argument(
        "--output-json",
        default="bench_fast_decode_result.json",
        help="Path to write summary JSON.",
    )
    args = parser.parse_args()
    shape_specs = [(int(a), int(b)) for a, b in (s.split(":") for s in args.shapes.split(",") if s.strip())]
    needed_cache = max(isl + osl for isl, osl in shape_specs)
    effective_max_cache_len = max(args.max_cache_len, ((needed_cache + 127) // 128) * 128)
    moe_mode = args.moe_mode
    os.environ["NEMOTRON_PREFILL_HIGHEST"] = args.prefill_highest

    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("tpu")
    pinned_cpus = pin_rank_to_numa_physical_cores(
        rank=rank, world_size=world_size, cores_per_rank=16, numa_node=0
    )
    tcmalloc_loaded = (
        any("tcmalloc" in ln for ln in open("/proc/self/maps"))
        if os.path.exists("/proc/self/maps")
        else False
    )
    if rank == 0:
        print(
            f"[rank 0] Host stack: tcmalloc={tcmalloc_loaded}, pinned_physical_cpus={pinned_cpus}",
            flush=True,
        )

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    replaced = shard_nemotron_h_experts_fast(model, rank, world_size, moe_mode=moe_mode)
    model.to(device)
    if rank == 0:
        first_moe = next(
            m for m in model.modules() if hasattr(m, "moe_mode") and hasattr(m, "up_proj")
        )
        print(
            f"[rank 0] Loaded & sharded {replaced} MoE layers (moe_mode={moe_mode}, "
            f"up_proj={tuple(first_moe.up_proj.shape)}, down_proj={tuple(first_moe.down_proj.shape)}) "
            f"in {time.perf_counter()-t_load0:.1f}s",
            flush=True,
        )

    # 1. New Gate 1: 6-prompt (769-token, incl. ISL=1920 + OSL=129 at cache_pos=2047)
    #    parity + expert-coverage audit against uncompiled PyTorch eager (Precision.HIGHEST)
    decoder = NemotronFastDecoder(
        model, max_cache_len=effective_max_cache_len, compile_decode=True, use_spmd_safe=True, fullgraph=True
    )
    prefill_router_mode = os.environ.get("NEMOTRON_PREFILL_ROUTER_MODE", "mxu").strip()
    moe_blks = [b for b in model.model.layers if hasattr(getattr(b, "mixer", None), "gate")]
    router_dtypes = {
        "prefill_router_mode": prefill_router_mode,
        "num_moe_layers": len(moe_blks),
        "norm_weight_dtypes": sorted({str(b.norm.weight.dtype) for b in moe_blks}),
        "gate_weight_dtypes": sorted({str(b.mixer.gate.weight.dtype) for b in moe_blks}),
        "gate_bias_dtypes": sorted({str(b.mixer.gate.e_score_correction_bias.dtype) for b in moe_blks}),
    }
    if rank == 0:
        print(f"[rank 0] Router config: {router_dtypes}", flush=True)
    # Time cold compiled prefill graph compilation for each active segment bucket
    prefill_compile_s_by_bucket: dict[str, float] = {}
    for seg_sz in (decoder.prefill_segment_buckets if decoder.segmented_prefill else [decoder.prefill_segment_size]):
        probe_len = min(seg_sz, max(8, seg_sz - 1))
        dist.barrier()
        t_pre_comp0 = time.perf_counter()
        with torch.inference_mode():
            _ = decoder.prefill(torch.ones((1, probe_len), dtype=torch.long, device=device))
            torch.accelerator.synchronize()
        dist.barrier()
        dt_s = round(time.perf_counter() - t_pre_comp0, 2)
        prefill_compile_s_by_bucket[str(seg_sz)] = dt_s
        if rank == 0:
            print(
                f"[rank 0] Cold prefill compile ({'segmented' if decoder.segmented_prefill else 'legacy'}, "
                f"bucket={seg_sz}, max_cache_len={effective_max_cache_len}): {dt_s:.2f}s",
                flush=True,
            )
    prefill_compile_s = round(sum(prefill_compile_s_by_bucket.values()), 2)
    # Time decode T=1 graph compilation separately (after prefill buckets are compiled)
    dist.barrier()
    t_dec_comp0 = time.perf_counter()
    with torch.inference_mode():
        _ = decoder.generate(
            torch.ones((1, 8), dtype=torch.long, device=device),
            max_new_tokens=2,
            temperature=0.0,
            ignore_eos=True,
        )
        torch.accelerator.synchronize()
    dist.barrier()
    decode_compile_s = round(time.perf_counter() - t_dec_comp0, 2)
    total_compile_s = round(prefill_compile_s + decode_compile_s, 2)
    if rank == 0:
        print(
            f"[rank 0] Decode compile (T=1, max_cache_len={effective_max_cache_len}): {decode_compile_s:.2f}s "
            f"| total_compile={total_compile_s:.2f}s",
            flush=True,
        )
    t_gate1_0 = time.perf_counter()
    if args.skip_gate1:
        gate1_audit = {
            "gate1_pass": None,
            "autoregressive_token_match": None,
            "autoregressive_exact_prompts": None,
            "teacher_forced_top1_match": None,
            "teacher_forced_top1_pct": None,
            "expert_coverage": None,
            "prompts": None,
        }
    else:
        gate1_audit = run_gate1_audit(
            model=model,
            decoder=decoder,
            tokenizer=tokenizer,
            device=device,
            rank=rank,
            world_size=world_size,
            include_teacher_forced=True,
        )
    t_compile = time.perf_counter() - t_gate1_0
    if rank == 0 and not args.skip_gate1:
        print(
            f"[rank 0] Gate 1 Multi-Prompt Audit (moe_mode={moe_mode}, {t_compile:.1f}s): "
            f"pass={gate1_audit['gate1_pass']}, "
            f"AR={gate1_audit['autoregressive_token_match']} ({gate1_audit['autoregressive_token_match_pct']}%), "
            f"TF_top1={gate1_audit['teacher_forced_top1_match']} ({gate1_audit['teacher_forced_top1_pct']}%), "
            f"decode_cov={gate1_audit['expert_coverage']['decode_coverage_pct']}%, "
            f"total_cov={gate1_audit['expert_coverage']['prefill_plus_decode_coverage_pct']}%",
            flush=True,
        )
    if not args.skip_gate1 and not gate1_audit["gate1_pass"]:
        raise RuntimeError(f"Gate 1 audit FAILED: {json.dumps(gate1_audit, indent=2)}")

    # 2. Gate 2 generation quality sanity (thinking OFF + thinking ON)
    gate2_results = {}
    for label, user_msg, thinking, max_tok in [
        ("known_answer", "What is the capital of France? Answer in one word.", False, 32),
        ("math_off", "A train travels 240 km in 3 hours. What is its average speed in km/h?", False, 64),
        ("logic_on", "Which is heavier: a kilogram of steel or a kilogram of feathers?", True, 128),
    ]:
        chat_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        c_ids = tokenizer(chat_str, return_tensors=None)["input_ids"]
        c_inp = torch.tensor([c_ids], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        gen_ids = decoder.generate(
            c_inp,
            max_new_tokens=max_tok,
            temperature=0.0,
            eos_token_id=tokenizer.eos_token_id,
            ignore_eos=False,
        )
        dt = time.perf_counter() - t0
        txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
        gate2_results[label] = {"tokens": len(gen_ids), "latency_s": round(dt, 2), "text": txt}
        if rank == 0:
            print(f"[rank 0] Gate 2 [{label}] ({len(gen_ids)} tok, {dt:.2f}s): {txt!r}", flush=True)

    # 3. Streaming latency benchmark
    shape_results = {}
    for isl, osl in shape_specs:
        shape_results[f"isl{isl}_osl{osl}_c1"] = _bench_shape(
            decoder, tokenizer, device, rank, isl=isl, osl=osl, n_runs=5
        )
    peak_hbm_info = (
        _measure_prefill_peak_hbm_and_moe(decoder, tokenizer, device, rank, isl=max(i for i, _ in shape_specs))
        if args.measure_peak_hbm
        else None
    )

    if rank == 0:
        pallas_tag = (
            "pallas_tp_sparse_moe_decode_k02_iter5"
            if moe_mode == "tp"
            else "pallas_ep_sparse_moe_decode_k01_iter3"
        )
        summary = {
            "model_id": MODEL_ID,
            "accelerator": "v6e-4",
            "world_size": world_size,
            "moe_mode": moe_mode,
            "max_cache_len": effective_max_cache_len,
            "tcmalloc_loaded": tcmalloc_loaded,
            "rank0_pinned_physical_cpus": pinned_cpus,
            "precision": "HIGHEST_FULL_PREFILL" if args.prefill_highest == "1" else "ROUTER_ONLY_HIGHEST",
            "prefill_highest": args.prefill_highest == "1",
            "prefill_router_mode": prefill_router_mode,
            "router_dtypes": router_dtypes,
            "conv_state_fp32": decoder.conv_state_fp32,
            "segmented_prefill": decoder.segmented_prefill,
            "prefill_segment_size": decoder.prefill_segment_size,
            "prefill_segment_buckets": decoder.prefill_segment_buckets,
            "prefill_compile_s": prefill_compile_s,
            "prefill_compile_s_by_bucket": prefill_compile_s_by_bucket,
            "decode_compile_s": decode_compile_s,
            "total_compile_s": total_compile_s,
            "torchinductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
            "tier3_cache_root": os.environ.get("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"),
            "jax_cache_dir": os.environ.get("JAX_COMPILATION_CACHE_DIR"),
            "optimizations": [
                "torch.compile(backend='tpu', dynamic=False, fullgraph=True)",
                "torch.tpu.distributed.spmd_safe",
                f"static_kv_and_mamba2_cache_{effective_max_cache_len}",
                pallas_tag,
                "4tap_conv1d_and_zero_dup_gqa_einsum",
            ],
            "gate1_pass": gate1_audit["gate1_pass"],
            "gate1_autoregressive_token_match": gate1_audit["autoregressive_token_match"],
            "gate1_autoregressive_exact_prompts": gate1_audit["autoregressive_exact_prompts"],
            "gate1_teacher_forced_top1_match": gate1_audit["teacher_forced_top1_match"],
            "gate1_teacher_forced_top1_pct": gate1_audit["teacher_forced_top1_pct"],
            "gate1_expert_coverage": gate1_audit["expert_coverage"],
            "gate1_prompts": gate1_audit["prompts"],
            "gate1_elapsed_s": round(t_compile, 2),
            "gate2_sanity": gate2_results,
            "peak_hbm_and_moe": peak_hbm_info,
            "shapes": shape_results,
        }
        print("\n=== SUMMARY_JSON ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        with open(args.output_json, "w") as f:
            json.dump(summary, f, indent=2)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
