"""Minimal 4-chip workload for XProf profiling of ONE 8K prefill (ISL=8192).

Runs 1 warmup 8K prefill (to compile MoE prefill chunks and warm PJRT), then
1 clean timed 8K prefill under the production defaults:
  - dt-limit fix ON ((0.0, inf) on all 23 Mamba-2 layers)
  - NEMOTRON_PREFILL_HIGHEST=0 (router-only exact FP32, default BF16 MXU elsewhere)
  - NEMOTRON_CONV_STATE_FP32=1
  - max_cache_len=8192, TP-in-experts, tcmalloc + NUMA0 core pinning.
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("NEMOTRON_PREFILL_HIGHEST", "0")
os.environ.setdefault("NEMOTRON_CONV_STATE_FP32", "1")
os.environ.setdefault("LIBTPU_INIT_ARGS", "--xla_xprof_register_llo_debug_info=true")


def _maybe_reexec_torchrun() -> None:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return
    py = sys.executable
    out = subprocess.check_output([py, "-m", "torch.tpu.distributed"], text=True)
    env = os.environ.copy()
    for line in out.splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    tcm = "/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"
    if os.path.exists(tcm):
        env["LD_PRELOAD"] = tcm
    inductor_root = env.get("INDUCTOR_CACHE_ROOT", "/mnt/data/inductor_cache")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(inductor_root, f"prefill8k_xprof_{int(time.time())}"))
    os.makedirs(env["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)
    env.setdefault("LIBTPU_INIT_ARGS", "--xla_xprof_register_llo_debug_info=true")
    world_size = env.get("WORLD_SIZE", "4")
    torchrun = str(Path(py).parent / "torchrun")
    cmd = [torchrun, f"--nproc_per_node={world_size}", __file__, *sys.argv[1:]]
    os.execvpe(torchrun, cmd, env)


_maybe_reexec_torchrun()

sys.path.insert(0, str(Path(__file__).resolve().parent))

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--isl", type=int, default=8192, help="Prompt length to profile (e.g. 128 or 8192).")
    parser.add_argument("--trace-dir", type=str, default="", help="XProf output directory (overrides XPROF_TRACE_DIR).")
    args = parser.parse_args()
    isl = int(args.isl)

    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("tpu")
    pinned = pin_rank_to_numa_physical_cores(rank=rank, world_size=world_size, cores_per_rank=16, numa_node=0)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    shard_nemotron_h_experts_fast(model, rank, world_size, moe_mode="tp", fix_dt_limit=True)
    model.to(device)
    max_cache_len = 8192 if isl < 8192 else isl + 1024
    decoder = NemotronFastDecoder(
        model, max_cache_len=max_cache_len, compile_decode=False, use_spmd_safe=True, fullgraph=True
    )

    prompt_text = "Explain how hybrid Mamba-2 and MoE architectures work on TPUs. " * 260
    ids = tokenizer(prompt_text, return_tensors=None)["input_ids"]
    while len(ids) < isl:
        ids = ids + ids
    ids = ids[:isl]
    inp = torch.tensor([ids], dtype=torch.long, device=device)

    trace_dir = (args.trace_dir or os.environ.get("XPROF_TRACE_DIR", "")).strip()

    with torch.inference_mode():
        # Warmup prefill (compiles MoE prefill chunks & warms PJRT)
        _ = decoder.prefill(inp)
        torch.accelerator.synchronize()
        dist.barrier()

        was_gc = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            if trace_dir and rank == 0:
                os.makedirs(trace_dir, exist_ok=True)
            dist.barrier()
            if trace_dir:
                torch.tpu.profiler.start_trace(trace_dir)
            t0 = time.perf_counter()
            with torch.autograd.profiler.record_function(f"PREFILL_{isl}"):
                _logits, seq_len = decoder.prefill(inp)
                torch.accelerator.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if trace_dir:
                torch.tpu.profiler.stop_trace()
            dist.barrier()
        finally:
            if was_gc:
                gc.enable()

    if rank == 0:
        print(
            f"[rank 0] prefill complete: isl={seq_len}, elapsed_ms={elapsed_ms:.2f}, "
            f"prefill_tok_s={seq_len / (elapsed_ms / 1000.0):.2f}, pinned={pinned}, "
            f"trace_dir={trace_dir or 'none'}",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
