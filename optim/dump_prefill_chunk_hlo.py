"""Step 2: Dump XLA HLO (before & after optimizations) for _MOE_PREFILL_CHUNK_COMPILED
under --prefill-highest 1 (Precision.HIGHEST) vs --prefill-highest 0 (default precision),
and extract precision_config / dot algorithm on both einsums (especially f32 cei,ehi->ch).
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import re
import time

import torch
import torch._dynamo
import torch.nn.functional as F
import torch_tpu  # noqa: F401


def _moe_prefill_chunk_raw(
    x_pad: torch.Tensor,
    rw_pad: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
) -> torch.Tensor:
    """Exact copy of nemotron_fast_decode._moe_prefill_chunk_raw."""
    h = F.relu(torch.einsum("ch,eih->cei", x_pad, up_w))
    h = h * h
    hw_f32 = h.to(torch.float32) * rw_pad.unsqueeze(-1)
    return torch.einsum("cei,ehi->ch", hw_f32, down_w.to(torch.float32))


def run_worker(prefill_highest: bool, dump_dir: str) -> None:
    os.makedirs(dump_dir, exist_ok=True)
    device = torch.device("tpu:0")
    fn = _moe_prefill_chunk_raw
    if hasattr(torch, "tpu") and hasattr(torch.tpu, "distributed"):
        spmd_dec = getattr(torch.tpu.distributed, "spmd_safe", None)
        if spmd_dec is not None:
            fn = spmd_dec(fn)
    compiled_fn = torch.compile(fn, backend="tpu", dynamic=False, fullgraph=True)

    # Exact TP-in-experts static-256 prefill chunk shapes:
    # C=256, H=2688, E=128, I=512
    torch.manual_seed(0)
    x_pad = torch.randn((256, 2688), dtype=torch.bfloat16, device=device)
    rw_pad = torch.rand((256, 128), dtype=torch.float32, device=device) * 0.05
    up_w = torch.randn((128, 512, 2688), dtype=torch.bfloat16, device=device) * 0.02
    down_w = torch.randn((128, 2688, 512), dtype=torch.bfloat16, device=device) * 0.02
    torch.accelerator.synchronize()

    ctx = (
        torch.tpu.precision(torch.tpu.Precision.HIGHEST)
        if prefill_highest
        else contextlib.nullcontext()
    )
    with torch.inference_mode(), ctx:
        out = compiled_fn(x_pad, rw_pad, up_w, down_w)
        torch.accelerator.synchronize()
        # Timed steady-state microbenchmark (10 calls) to measure exact isolated chunk cost!
        for _ in range(3):
            _ = compiled_fn(x_pad, rw_pad, up_w, down_w)
        torch.accelerator.synchronize()
        t0 = time.perf_counter()
        n_iters = 20
        for _ in range(n_iters):
            _ = compiled_fn(x_pad, rw_pad, up_w, down_w)
        torch.accelerator.synchronize()
        per_chunk_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    meta = {
        "prefill_highest": prefill_highest,
        "output_shape": list(out.shape),
        "output_dtype": str(out.dtype),
        "isolated_chunk_ms": round(per_chunk_ms, 4),
        "x23_layers_1chunk_ms": round(per_chunk_ms * 23, 2),
        "x23_layers_4chunks_isl1024_ms": round(per_chunk_ms * 23 * 4, 2),
        "x23_layers_8chunks_isl1920_ms": round(per_chunk_ms * 23 * 8, 2),
    }
    with open(os.path.join(dump_dir, "worker_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[worker ph={int(prefill_highest)}] meta={meta}", flush=True)


def summarize_dumps(ph1_dir: str, ph0_dir: str, out_json: str) -> None:
    report: dict[str, object] = {}
    for label, ddir in [("prefill_highest_1", ph1_dir), ("prefill_highest_0", ph0_dir)]:
        all_files = sorted(glob.glob(os.path.join(ddir, "**", "*"), recursive=True))
        all_files = [p for p in all_files if os.path.isfile(p) and not p.endswith("worker_meta.json")]
        txt_files = [
            p for p in all_files if p.endswith((".txt", ".hlo", ".mlir"))
        ] or all_files
        meta_path = os.path.join(ddir, "worker_meta.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        print(f"[{label}] Found {len(all_files)} dumped files: {[os.path.basename(x) for x in all_files[:20]]}", flush=True)

        # Select the largest module (the compiled prefill chunk graph, which has 128x512x2688 tensors)
        matching_before = []
        matching_after = []
        any_matching = []
        all_dot_lines: dict[str, list[str]] = {}
        for tf in txt_files:
            base = os.path.basename(tf)
            content = open(tf, errors="replace").read()
            if "2688" not in content or "512" not in content:
                continue
            any_matching.append((len(content), tf, content))
            dots = [
                ln.strip()
                for ln in content.splitlines()
                if ("dot(" in ln or "convolution(" in ln or "dot_general" in ln)
                and not ln.strip().startswith("//")
            ]
            if dots:
                all_dot_lines[base] = dots
            if ("before" in base or "pre" in base or "unopt" in base) and "buffer" not in base:
                matching_before.append((len(content), tf, content))
            elif ("after" in base or "opt" in base or "post" in base) and "buffer" not in base:
                matching_after.append((len(content), tf, content))

        if not matching_before and any_matching:
            matching_before = [sorted(any_matching)[0]]
        if not matching_after and any_matching:
            matching_after = [sorted(any_matching)[-1]]

        tlp_hlo_files = [
            tf for _, tf, _ in any_matching if tf.endswith("TLP-hlo.txt")
        ]
        fusion1_llo_files = [
            tf for _, tf, _ in any_matching if "fusion.1-15-post-MXU-assigner.txt" in tf
        ]
        tlp_txt = open(tlp_hlo_files[-1], errors="replace").read() if tlp_hlo_files else ""
        llo_txt = open(fusion1_llo_files[-1], errors="replace").read() if fusion1_llo_files else ""
        before_txt = tlp_txt
        after_txt = llo_txt
        before_file = os.path.basename(tlp_hlo_files[-1]) if tlp_hlo_files else None
        after_file = os.path.basename(fusion1_llo_files[-1]) if fusion1_llo_files else None

        # Copy canonical TLP HLO and post-MXU-assigner LLO to top-level predictable filenames
        with open(f"{label}_before_optimizations.hlo.txt", "w") as fb:
            fb.write(before_txt)
        with open(f"{label}_after_optimizations.hlo.txt", "w") as fa:
            fa.write(after_txt)

        from collections import Counter
        llo_mxu_counts = dict(
            Counter(
                ln.strip().split()[2]
                for ln in llo_txt.splitlines()
                if "vmat" in ln and len(ln.strip().split()) > 2
            )
        )

        # Extract ENTRY and dot/convolution lines
        before_dots = [
            ln.strip()
            for ln in before_txt.splitlines()
            if ("dot(" in ln or "convolution(" in ln) and not ln.strip().startswith("//")
        ]
        after_dots = [f"{k}: {v}" for k, v in sorted(llo_mxu_counts.items())]
        fusion_dot_blocks: list[str] = []

        report[label] = {
            "meta": meta,
            "num_dumped_txt_files": len(txt_files),
            "before_file": before_file,
            "after_file": after_file,
            "before_optimizations_dots": before_dots,
            "after_optimizations_dots": after_dots,
            "llo_fusion1_mxu_counts": llo_mxu_counts,
            "all_matching_module_dots": all_dot_lines,
            "tlp_hlo_full": tlp_txt,
        }

    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print("\n=== PREFILL_CHUNK_HLO_SUMMARY ===")
    for k in ("prefill_highest_1", "prefill_highest_0"):
        r = report[k]
        print(f"\n--- {k} (meta={r['meta']}) ---")
        print("  [before_optimizations dots]:")
        for d in r["before_optimizations_dots"]:
            print("   ", d)
        print("  [after_optimizations dots]:")
        for d in r["after_optimizations_dots"]:
            print("   ", d)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["worker", "summarize"], required=True)
    parser.add_argument("--prefill-highest", choices=["0", "1"], default="1")
    parser.add_argument("--dump-dir", default="/tmp/hlo_dump")
    parser.add_argument("--ph1-dir", default="/tmp/hlo_prefill_ph1")
    parser.add_argument("--ph0-dir", default="/tmp/hlo_prefill_ph0")
    parser.add_argument("--output-json", default="prefill_chunk_hlo_report.json")
    args = parser.parse_args()

    if args.mode == "worker":
        run_worker(prefill_highest=(args.prefill_highest == "1"), dump_dir=args.dump_dir)
    else:
        summarize_dumps(args.ph1_dir, args.ph0_dir, args.output_json)


if __name__ == "__main__":
    main()
