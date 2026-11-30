"""Step 4: Unprofiled OSL=256 per-step decode latency histogram with tcmalloc + NUMA physical-core pinning.

Checks:
1. Kernel timer config (`CONFIG_HZ`, `CONFIG_NO_HZ*`, `CONFIG_PREEMPT*`) and `libtcmalloc` load status in `/proc/self/maps`.
2. Single-NUMA-node (`node 0`) disjoint physical-core pinning (`os.sched_setaffinity`, SMT siblings excluded).
3. Unprofiled (`device_tracer_level=0`, no XProf) `ISL=1024, OSL=256` (`255` compiled decode steps x `5` runs = `1,275` steps)
   comparing:
   - unpinned (all 180 logical CPUs shared) vs
   - pinned (`16` disjoint physical cores per rank on NUMA node 0 + `gc.disable()`)
   Reporting full latency histogram buckets, percentiles, outlier step indices (`>= 4.5 ms`),
   inter-outlier step intervals, and lag-1..8 autocorrelation.
"""

from __future__ import annotations

import argparse
import gc
import glob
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
    NemotronFastDecoder,
    pin_rank_to_numa_physical_cores,
    shard_nemotron_h_experts_fast,
)

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def _inspect_host_env() -> dict[str, Any]:
    uname_r = os.uname().release
    cfg_path = f"/boot/config-{uname_r}"
    kernel_flags: dict[str, str] = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            for line in f:
                line = line.strip()
                for prefix in ("CONFIG_HZ=", "CONFIG_HZ_", "CONFIG_NO_HZ", "CONFIG_PREEMPT"):
                    if line.startswith(prefix):
                        k, _, v = line.partition("=")
                        kernel_flags[k] = v

    tcmalloc_mapped = False
    tcmalloc_path = None
    if os.path.exists("/proc/self/maps"):
        with open("/proc/self/maps") as f:
            for line in f:
                if "tcmalloc" in line:
                    tcmalloc_mapped = True
                    parts = line.strip().split()
                    tcmalloc_path = parts[-1] if parts else "tcmalloc"
                    break

    numa_nodes = {}
    for p in sorted(glob.glob("/sys/devices/system/node/node*/cpulist")):
        node_name = os.path.basename(os.path.dirname(p))
        numa_nodes[node_name] = open(p).read().strip()

    tpu_pci_numa = {}
    for p in sorted(glob.glob("/sys/bus/pci/devices/*/numa_node")):
        d = os.path.dirname(p)
        vend = open(os.path.join(d, "vendor")).read().strip()
        if vend == "0x1ae0":
            tpu_pci_numa[os.path.basename(d)] = int(open(p).read().strip())

    return {
        "kernel_release": uname_r,
        "kernel_timer_preempt_config": kernel_flags,
        "sc_clk_tck": int(os.sysconf("SC_CLK_TCK")),
        "ld_preload": os.environ.get("LD_PRELOAD", ""),
        "tcmalloc_mapped_in_proc_maps": tcmalloc_mapped,
        "tcmalloc_library": tcmalloc_path,
        "numa_nodes": numa_nodes,
        "tpu_pci_numa_node": tpu_pci_numa,
    }


def _autocorr(xs: list[float], lag: int) -> float:
    n = len(xs)
    if n <= lag + 1:
        return 0.0
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs)
    if var <= 1e-12:
        return 0.0
    cov = sum((xs[i] - mean) * (xs[i + lag] - mean) for i in range(n - lag))
    return round(cov / var, 4)


def _summarize_runs(per_run_itls: list[list[float]], ttfts: list[float]) -> dict[str, Any]:
    all_itls = [x for r in per_run_itls for x in r]
    s = sorted(all_itls)
    n = len(s)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return round(s[idx], 4)

    buckets = [
        ("<3.1ms", 0.0, 3.1),
        ("3.1-3.3ms", 3.1, 3.3),
        ("3.3-3.5ms", 3.3, 3.5),
        ("3.5-3.7ms", 3.5, 3.7),
        ("3.7-4.0ms", 3.7, 4.0),
        ("4.0-4.5ms", 4.0, 4.5),
        ("4.5-5.0ms", 4.5, 5.0),
        ("5.0-5.5ms", 5.0, 5.5),
        (">=5.5ms", 5.5, 1e9),
    ]
    hist = {}
    for label, lo, hi in buckets:
        cnt = sum(1 for x in all_itls if lo <= x < hi)
        hist[label] = {"count": cnt, "pct": round(100.0 * cnt / n, 2)}

    # Analyze outlier steps (>= 4.2 ms) and inter-outlier spacing (in steps & cumulative ms)
    per_run_outliers = []
    all_step_gaps = []
    all_time_gaps_ms = []
    for run_i, itls in enumerate(per_run_itls):
        out_steps = [i for i, v in enumerate(itls) if v >= 4.2]
        step_gaps = [out_steps[j] - out_steps[j - 1] for j in range(1, len(out_steps))]
        cum_t = []
        acc = 0.0
        for v in itls:
            acc += v
            cum_t.append(acc)
        time_gaps = [
            round(cum_t[out_steps[j]] - cum_t[out_steps[j - 1]], 2)
            for j in range(1, len(out_steps))
        ]
        all_step_gaps.extend(step_gaps)
        all_time_gaps_ms.extend(time_gaps)
        per_run_outliers.append(
            {
                "run": run_i,
                "outlier_count_ge_4p2ms": len(out_steps),
                "outlier_steps_head": out_steps[:25],
                "outlier_values_ms_head": [round(itls[k], 3) for k in out_steps[:25]],
                "step_intervals_head": step_gaps[:20],
                "time_intervals_ms_head": time_gaps[:20],
            }
        )

    lag_ac = {
        f"lag_{lag}": round(
            statistics.mean(_autocorr(r, lag) for r in per_run_itls), 4
        )
        for lag in range(1, 9)
    }

    return {
        "total_steps": n,
        "ttft_p50_ms": round(statistics.median(ttfts), 2),
        "itl_min_ms": round(s[0], 4),
        "itl_p10_ms": _pct(0.10),
        "itl_p25_ms": _pct(0.25),
        "itl_p50_ms": _pct(0.50),
        "itl_mean_ms": round(statistics.mean(all_itls), 4),
        "itl_p75_ms": _pct(0.75),
        "itl_p90_ms": _pct(0.90),
        "itl_p95_ms": _pct(0.95),
        "itl_p99_ms": _pct(0.99),
        "itl_max_ms": round(s[-1], 4),
        "itl_stdev_ms": round(statistics.pstdev(all_itls), 4),
        "histogram": hist,
        "outlier_interval_summary": {
            "total_outliers_ge_4p2ms": sum(len(x["outlier_steps_head"]) if x["outlier_count_ge_4p2ms"] <= 25 else x["outlier_count_ge_4p2ms"] for x in per_run_outliers),
            "median_step_interval": (
                float(statistics.median(all_step_gaps)) if all_step_gaps else None
            ),
            "median_time_interval_ms": (
                round(float(statistics.median(all_time_gaps_ms)), 2)
                if all_time_gaps_ms
                else None
            ),
        },
        "mean_autocorrelation": lag_ac,
        "per_run_outliers": per_run_outliers,
        "run0_first_64_steps_ms": [round(x, 3) for x in per_run_itls[0][:64]],
    }


def _measure_condition(
    decoder: NemotronFastDecoder,
    inp: torch.Tensor,
    osl: int,
    n_runs: int,
    disable_gc: bool,
) -> tuple[list[list[float]], list[float]]:
    # Warmup
    _ = decoder.generate(inp, max_new_tokens=32, temperature=0.0, ignore_eos=True)
    torch.accelerator.synchronize()
    dist.barrier()

    was_gc = gc.isenabled()
    if disable_gc:
        gc.collect()
        gc.disable()
    try:
        per_run_itls: list[list[float]] = []
        ttfts: list[float] = []
        for _ in range(n_runs):
            dist.barrier()
            tok_times: list[float] = []
            t0 = time.perf_counter()

            def _cb(_tok: int) -> None:
                tok_times.append(time.perf_counter())

            _ = decoder.generate(
                inp,
                max_new_tokens=osl,
                temperature=0.0,
                ignore_eos=True,
                on_token_callback=_cb,
            )
            torch.accelerator.synchronize()
            ttfts.append((tok_times[0] - t0) * 1000.0)
            itls = [
                (tok_times[i] - tok_times[i - 1]) * 1000.0
                for i in range(1, len(tok_times))
            ]
            per_run_itls.append(itls)
        return per_run_itls, ttfts
    finally:
        if disable_gc and was_gc:
            gc.enable()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--isl", type=int, default=1024)
    parser.add_argument("--osl", type=int, default=256)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--cores-per-rank", type=int, default=16)
    parser.add_argument("--output-json", default="step4_histogram_result.json")
    args = parser.parse_args()

    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("tpu")

    initial_affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    host_env = _inspect_host_env()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    shard_nemotron_h_experts_fast(model, rank, world_size, moe_mode="tp")
    model.to(device)
    decoder = NemotronFastDecoder(
        model, max_cache_len=2048, compile_decode=True, use_spmd_safe=True, fullgraph=True
    )

    prompt_text = "Explain how hybrid Mamba-2 and MoE architectures work on TPUs. " * 200
    ids = tokenizer(prompt_text, return_tensors=None)["input_ids"][: args.isl]
    inp = torch.tensor([ids], dtype=torch.long, device=device)

    # 1. Unprofiled OSL=256 BEFORE core pinning (tcmalloc active, default OS affinity 0..179)
    unpinned_itls, unpinned_ttfts = _measure_condition(
        decoder, inp, osl=args.osl, n_runs=args.runs, disable_gc=False
    )

    # 2. Pin each rank to 16 disjoint physical cores on NUMA node 0 (SMT siblings excluded) + gc.disable()
    pinned_affinity = pin_rank_to_numa_physical_cores(
        rank=rank, world_size=world_size, cores_per_rank=args.cores_per_rank, numa_node=0
    )
    print(
        f"[rank {rank}] initial_cpus={len(initial_affinity)} -> pinned_physical_cpus={pinned_affinity}",
        flush=True,
    )
    dist.barrier()

    pinned_itls, pinned_ttfts = _measure_condition(
        decoder, inp, osl=args.osl, n_runs=args.runs, disable_gc=True
    )

    # Gather per-rank median/p99/outlier counts across all 4 ranks (pinned)
    pinned_summary_local = _summarize_runs(pinned_itls, pinned_ttfts)
    rank_stats_tensor = torch.tensor(
        [
            [
                pinned_summary_local["itl_p50_ms"],
                pinned_summary_local["itl_mean_ms"],
                pinned_summary_local["itl_p99_ms"],
                float(
                    pinned_summary_local["outlier_interval_summary"][
                        "total_outliers_ge_4p2ms"
                    ]
                ),
            ]
            if r == rank
            else [0.0, 0.0, 0.0, 0.0]
            for r in range(world_size)
        ],
        dtype=torch.float32,
        device=device,
    )
    dist.all_reduce(rank_stats_tensor, op=dist.ReduceOp.SUM)
    per_rank_pinned = {
        f"rank_{r}": {
            "itl_p50_ms": round(float(rank_stats_tensor[r, 0].item()), 4),
            "itl_mean_ms": round(float(rank_stats_tensor[r, 1].item()), 4),
            "itl_p99_ms": round(float(rank_stats_tensor[r, 2].item()), 4),
            "outliers_ge_4p2ms": int(round(float(rank_stats_tensor[r, 3].item()))),
        }
        for r in range(world_size)
    }

    if rank == 0:
        report = {
            "isl": args.isl,
            "osl": args.osl,
            "decode_steps_per_run": args.osl - 1,
            "runs": args.runs,
            "profiler_active": False,
            "host_environment": host_env,
            "rank0_initial_cpu_count": len(initial_affinity),
            "rank0_pinned_physical_cpus": pinned_affinity,
            "unpinned_tcmalloc": _summarize_runs(unpinned_itls, unpinned_ttfts),
            "pinned_numa0_physical_tcmalloc_nogc": pinned_summary_local,
            "per_rank_pinned_summary": per_rank_pinned,
        }
        print("\n=== STEP4_HISTOGRAM_JSON ===", flush=True)
        print(json.dumps(report, indent=2), flush=True)
        with open(args.output_json, "w") as f:
            json.dump(report, f, indent=2)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
