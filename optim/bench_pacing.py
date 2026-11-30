"""Pacing test for the period-3 slow decode step (unprofiled, OSL=256, pinned host stack).

Conditions:
- pipelined: production generate() (1-step pipelined readback), no added idle. Reference.
- sync_gap_{0,0.5,1,2}ms: each decode step is launched, its token read back (device drained),
  then the host busy-waits the gap before launching the next step. The device is therefore idle
  for (gap + host launch/readback overhead) between steps; gap=0 is the synchronous control.

If the slow step is driven by sustained HBM read rate, added idle should make slow steps rarer
or stretch their wall-clock period. If they stay at every 3rd step regardless of idle, the cause
is per-step, not bandwidth over time.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time

os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401
from transformers import AutoModelForCausalLM, AutoTokenizer

from nemotron_fast_decode import (
    NemotronFastDecoder,
    pin_rank_to_numa_physical_cores,
    shard_nemotron_h_experts_fast,
)

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def _autocorr(xs: list[float], lag: int) -> float:
    n = len(xs)
    if n <= lag + 1:
        return 0.0
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs)
    if var <= 1e-12:
        return 0.0
    return sum((xs[i] - m) * (xs[i + lag] - m) for i in range(n - lag)) / var


def _summarize(per_run_step_ms: list[list[float]], per_run_t0_ms: list[list[float]], idle_ms: list[float]) -> dict:
    allv = sorted(v for r in per_run_step_ms for v in r)
    n = len(allv)
    pct = lambda p: round(allv[min(n - 1, int(round(p * (n - 1))))], 4)
    base = min(statistics.median(r) for r in per_run_step_ms)
    thr = base + 0.8
    slow_frac, step_gaps, time_gaps = [], [], []
    for steps, t0s in zip(per_run_step_ms, per_run_t0_ms):
        idx = [i for i, v in enumerate(steps) if v >= thr]
        slow_frac.append(len(idx) / max(1, len(steps)))
        step_gaps += [idx[j] - idx[j - 1] for j in range(1, len(idx))]
        time_gaps += [t0s[idx[j]] - t0s[idx[j - 1]] for j in range(1, len(idx))]
    hist: dict[int, int] = {}
    for g in step_gaps:
        hist[g] = hist.get(g, 0) + 1
    return {
        "steps": n,
        "step_ms_p10": pct(0.10), "step_ms_p50": pct(0.50), "step_ms_mean": round(statistics.mean(allv), 4),
        "step_ms_p90": pct(0.90), "step_ms_p99": pct(0.99), "step_ms_max": round(allv[-1], 4),
        "slow_threshold_ms": round(thr, 3),
        "slow_step_fraction": round(statistics.mean(slow_frac), 4),
        "slow_interval_steps_median": statistics.median(step_gaps) if step_gaps else None,
        "slow_interval_steps_hist": dict(sorted(hist.items())[:12]),
        "slow_interval_wallclock_ms_median": round(statistics.median(time_gaps), 3) if time_gaps else None,
        "mean_idle_between_steps_ms": round(statistics.mean(idle_ms), 4) if idle_ms else 0.0,
        "autocorr": {f"lag_{l}": round(statistics.mean(_autocorr(r, l) for r in per_run_step_ms), 4) for l in range(1, 9)},
        "run0_first_48_ms": [round(v, 3) for v in per_run_step_ms[0][:48]],
    }


def _run_sync(decoder: NemotronFastDecoder, inp: torch.Tensor, osl: int, gap_ms: float):
    step_ms, t0_ms, idle_ms = [], [], []
    with torch.inference_mode():
        with torch.tpu.precision(torch.tpu.Precision.HIGHEST):
            first_logits, seq_len = decoder.prefill(inp)
        tok = first_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cache_pos = torch.tensor([seq_len], dtype=torch.long, device=decoder.device)
        states = (*decoder.k_caches, *decoder.v_caches, *decoder.conv_states, *decoder.ssm_states)
        decoder.k_caches, decoder.v_caches, decoder.conv_states, decoder.ssm_states = [], [], [], []
        _ = int(tok.item())
        origin = time.perf_counter()
        t_prev_done = None
        for _step in range(1, osl):
            t0 = time.perf_counter()
            if t_prev_done is not None:
                idle_ms.append((t0 - t_prev_done) * 1e3)
            out = decoder._step_greedy(tok, cache_pos, *states)
            tok, rb, cache_pos, states = out[0], out[1], out[2], out[3:]
            _ = int(rb.item())
            t1 = time.perf_counter()
            step_ms.append((t1 - t0) * 1e3)
            t0_ms.append((t0 - origin) * 1e3)
            t_prev_done = t1
            if gap_ms > 0:
                t_end = t1 + gap_ms / 1e3
                while time.perf_counter() < t_end:
                    pass
        na, nm = decoder.num_attn_layers, decoder.num_mamba_layers
        decoder.k_caches = list(states[0:na])
        decoder.v_caches = list(states[na : 2 * na])
        decoder.conv_states = list(states[2 * na : 2 * na + nm])
        decoder.ssm_states = list(states[2 * na + nm : 2 * na + 2 * nm])
    return step_ms, t0_ms, idle_ms


def _run_pipelined(decoder: NemotronFastDecoder, inp: torch.Tensor, osl: int):
    tt: list[float] = []
    decoder.generate(inp, max_new_tokens=osl, temperature=0.0, ignore_eos=True,
                     on_token_callback=lambda _t: tt.append(time.perf_counter()))
    torch.accelerator.synchronize()
    step_ms = [(tt[i] - tt[i - 1]) * 1e3 for i in range(1, len(tt))]
    t0_ms = [(tt[i - 1] - tt[0]) * 1e3 for i in range(1, len(tt))]
    return step_ms, t0_ms, []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--isl", type=int, default=1024)
    parser.add_argument("--osl", type=int, default=256)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--gaps-ms", default="0,0.5,1,2")
    parser.add_argument("--output-json", default="pacing_result.json")
    args = parser.parse_args()

    dist.init_process_group(backend="tpu_dist")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = torch.device("tpu")
    pinned = pin_rank_to_numa_physical_cores(rank=rank, world_size=world_size, cores_per_rank=16, numa_node=0)
    tcmalloc = any("tcmalloc" in ln for ln in open("/proc/self/maps"))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True)
    model.eval()
    shard_nemotron_h_experts_fast(model, rank, world_size, moe_mode="tp")
    model.to(device)
    decoder = NemotronFastDecoder(model, max_cache_len=2048, compile_decode=True, use_spmd_safe=True, fullgraph=True)
    ids = tokenizer("Explain how hybrid Mamba-2 and MoE architectures work on TPUs. " * 200)["input_ids"][: args.isl]
    inp = torch.tensor([ids], dtype=torch.long, device=device)

    _run_pipelined(decoder, inp, 32)
    _run_sync(decoder, inp, 32, 0.0)
    dist.barrier()

    conditions = [("pipelined", None)] + [(f"sync_gap_{g}ms", float(g)) for g in args.gaps_ms.split(",")]
    results = {}
    gc.collect()
    gc.disable()
    try:
        for name, gap in conditions:
            runs_s, runs_t, idles = [], [], []
            for _ in range(args.runs):
                dist.barrier()
                s, t, i = _run_pipelined(decoder, inp, args.osl) if gap is None else _run_sync(decoder, inp, args.osl, gap)
                runs_s.append(s)
                runs_t.append(t)
                idles += i
            results[name] = _summarize(runs_s, runs_t, idles)
            if rank == 0:
                r = results[name]
                print(f"[rank 0] {name}: p50={r['step_ms_p50']} mean={r['step_ms_mean']} slow_frac={r['slow_step_fraction']} "
                      f"interval_steps={r['slow_interval_steps_median']} interval_ms={r['slow_interval_wallclock_ms_median']} "
                      f"idle={r['mean_idle_between_steps_ms']} lag3={r['autocorr']['lag_3']}", flush=True)
    finally:
        gc.enable()

    if rank == 0:
        out = {"isl": args.isl, "osl": args.osl, "runs": args.runs, "profiler_active": False,
               "tcmalloc_loaded": tcmalloc, "rank0_pinned_cpus": pinned,
               "torchinductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR"), "conditions": results}
        with open(args.output_json, "w") as f:
            json.dump(out, f, indent=2)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
