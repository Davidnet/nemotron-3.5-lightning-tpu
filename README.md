# Nemotron-3.5-Lightning on Cloud TPU v6e

Custom 4-chip PyTorch/TPU (`torch_tpu`) inference engine, sparse Pallas MoE decode kernels, numerical parity investigations, benchmarks, and technical write-up for running [`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) on a 4-chip Google Cloud TPU v6e (`ct6e-standard-4t`, 4 × 32 GB HBM).

> **Read the full write-up:** [davidcardozo.com/nemotron-on-tpu](https://www.davidcardozo.com/nemotron-on-tpu/) (Markdown source in [`blog/nemotron-on-tpu.md`](blog/nemotron-on-tpu.md))
>
> **Companion vLLM work:** Multi-request serving patches for `vllm-torchtpu` (non-gated squared-ReLU MoE support and batched Mamba-2 state copies) live separately in [`Davidnet/vllm-torchtpu`](https://github.com/Davidnet/vllm-torchtpu/tree/feat/mamba-state-vectorized) and upstream PRs [#3909](https://github.com/vllm-project/vllm-torchtpu/pull/3909), [#3910](https://github.com/vllm-project/vllm-torchtpu/pull/3910), and [#3911](https://github.com/vllm-project/vllm-torchtpu/pull/3911).

---

## Headline Results (4× TPU v6e, BF16 weights)

All numbers below are warm single-request medians (5 requests, compilation excluded) on a 4-chip TPU v6e (`ct6e-standard-4t`) with BF16 weights (~65.8 GB across 14 shards). See [`results/README.md`](results/README.md) for the backing JSON summaries.

| Workload (Prompt → Output) | Time to First Token (p50) | Time per Output Token (p50) | Decode Speed | End-to-End (p50) |
|---|---:|---:|---:|---:|
| **1,024 → 128** | 52.42 ms | **1.92 ms** | ~522 tok/s | 296.23 ms |
| **8,192 → 1,024** | **163.83 ms** | **1.91 ms** | ~524 tok/s | 2.12 s |
| **30,000 → 128** (32K cache build) | 700.38 ms | **2.09 ms** | ~479 tok/s | 965.53 ms |

### Optimization Progression

- **Decode TPOT (1,024 → 128):** **143.00 ms** (eager 4-chip EP) → **65.86 ms** (first compiled static-cache step) → **18.61 ms** (dense 32 local experts, no gather) → **6.22 ms** (sparse Pallas MoE kernel, EP) → **3.76 ms** (TP-sharded experts + pinned host + pipelined readback) → **1.92 ms** (fully sharded TP=4 decoder; **74× faster** than eager).
- **Prefill TTFT (8,192 prompt):** **1,463.62 ms** (initial 8K build) → **1,441.56 ms** (last-token logits) → **1,001.13 ms** (hoist MoE down-projection transpose out of chunk loop) → **700.13 ms** (2,048-token chunks) → **420.55 ms** (sharded dense layers & LM head) → **253.50 ms** (compiled segments + sparse grouped-MM prefill) → **163.83 ms** (8,192 bucket + BF16 AR; **~9× faster**).

![Decode latency by build](blog/media/decode-latency-by-build.png)

![Prefill TTFT by build](blog/media/prefill-ttft-by-build.png)

---

## Numerical Parity & Verification Highlights

- **Hugging Face `transformers==5.24.1` Mamba-2 `time_step_limit` bug ([`offline/l0_test/`](offline/l0_test/)):**
  Isolated on CPU in FP64/FP32/BF16 why chunked prefill (`mamba2_chunk_scan`) and cached decode (`mamba2_selective_state_update`) diverged by up to `2.8e-1` relative error and agreed on only **55.8%** of layer-1 top-6 MoE experts. The chunked path clamped `dt >= 0.001` while the recurrent path did not (the checkpoint specifies `(0.0, inf)`). Restoring `blk.mixer.time_step_limit = tuple(model.config.time_step_limit)` restored **100%** FP64 CPU agreement (`~5e-15` max rel diff) and raised TPU layer-1 top-6 router agreement from **411/769 (53.4%)** to **748/769 (97.27%)** (81.35% mean across all 23 MoE layers). Fixed upstream in [huggingface/transformers#48989](https://github.com/huggingface/transformers/pull/48989).
- **Paired GSM8K (100 questions, greedy, thinking OFF):** Both the optimized TP=4 decoder and native Hugging Face scored **93/100**, agreeing on the exact final numeric answer on **97/100** questions (44/100 identical full token sequences).
- **30K Long-Context Parity (3 × 256 = 768 teacher-forced positions):** After fixing an attention-mask bug in the 4-chip Hugging Face pipeline reference harness (verified by comparing chunk sizes 2,048 vs 4,096), the custom decoder matched **747/768** next tokens against native HF `HIGHEST`, matching native HF BF16 (**746/768**).
- **Determinism & Unit Tests:** Confirmed bit-identical outputs across back-to-back runs, plus standalone CPU/TPU unit tests for dense TP=4 sharding, segmented prefill, and sparse grouped-MM MoE prefill.

---

## Repository Layout

```text
.
├── blog/
│   ├── nemotron-on-tpu.md          # Full engineering write-up
│   └── media/                      # Charts, XProf screenshots, and animations (PNG/MP4)
├── optim/
│   ├── nemotron_fast_decode.py     # TP=4 compiled static-cache decoder (Mamba-2 + MoE + GQA)
│   ├── pallas_moe_decode.py        # Custom Pallas TPU kernels for sparse top-6 MoE decode (TP & EP)
│   ├── fastapi_server_fast.py      # 4-chip SPMD FastAPI server (/health, /generate)
│   ├── bench_fast_decode.py        # Streaming TTFT/TPOT/E2E benchmark + Gate 1/2 sanity checks
│   ├── audit_parity_coverage.py    # Multi-prompt teacher-forced parity + MoE routing audit
│   ├── audit_parity_noisefloor.py  # Noise-floor & Control B parity comparisons
│   ├── eval_gsm8k_paired.py        # Paired 100-question GSM8K evaluator
│   ├── eval_longctx_30k_check.py   # 30K long-context teacher-forced parity check
│   ├── eval_longctx_32k.py         # 32K long-context benchmark & parity script
│   ├── test_dense_tp_sharding.py   # FP32 CPU unit test for TP=4 Mamba-2 & Attention sharding
│   ├── test_segmented_prefill.py   # FP32 CPU unit test for 2,048-token segmented prefill
│   ├── test_sparse_moe_prefill.py  # Unit test for sparse grouped-MM MoE prefill & Pallas decode
│   ├── profile_*.py / bench_*.py   # XProf workload drivers, microbenchmarks, HLO & period-3 diagnostics
│   └── run_*.sh / launch_*.sh      # 4-rank torchrun launcher scripts
├── offline/
│   └── l0_test/
│       ├── REPORT.md               # Full CPU FP64/FP32/BF16 root-cause report on Mamba-2 dt clamp
│       ├── ISSUE.md                # Upstream issue triage & reproducible summary
│       ├── repro_minimal.py        # Standalone CPU repro (random weights, no download needed)
│       ├── l0_test.py              # Layer-0 + Layer-1 router parity suite on real shard-1 weights
│       ├── results.json            # Full numerical output table
│       └── run_output.txt          # Captured reference run log
├── results/
│   ├── README.md                   # Index mapping every JSON file to blog tables & charts
│   ├── decode_progression/         # 7 milestone streaming decode JSONs (143 ms → 1.92 ms)
│   ├── prefill_progression/        # 6 milestone 8K prefill JSONs (1,464 ms → 164 ms)
│   ├── parity_and_eval/            # Gate 1, GSM8K, 30K parity, and determinism JSONs
│   └── diagnostics_and_unit_tests/ # Period-3 profiling, step histogram, and unit test JSONs
└── scripts/
    ├── 00_setup_gcloud.sh          # One-time GCP auth & API enablement
    ├── 01_create_vm.sh             # Single-zone ct6e-standard-4t FLEX_START VM creation
    └── 01_flex_allocate_loop.sh    # Single-flight multi-zone FLEX_START allocator (supports DRY_RUN=1)
```

---

## Quick Start

### 1. Run local CPU parity & unit tests (no TPU or model download)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch transformers==5.24.1

# Reproduce the Mamba-2 time_step_limit mismatch on random weights:
python3 offline/l0_test/repro_minimal.py

# Run FP32 CPU unit tests for TP=4 sharding and segmented prefill:
python3 optim/test_dense_tp_sharding.py
python3 optim/test_segmented_prefill.py
```

See [`offline/l0_test/REPORT.md`](offline/l0_test/REPORT.md) for the full real-weight layer-0 experiment (`l0_test.py`).

### 2. Provision a 4-chip TPU v6e VM (billable)

> **Warning:** Cloud TPU VMs are billable, and `FLEX_START` VMs cannot be stopped — only deleted. Always delete VMs when idle.

```bash
export PROJECT_ID="your-gcp-project-id"
./scripts/00_setup_gcloud.sh

# Preview multi-zone FLEX_START allocation commands without creating resources:
PROJECT_ID="$PROJECT_ID" DRY_RUN=1 ./scripts/01_flex_allocate_loop.sh
```

### 3. Run the custom TP=4 decoder & benchmarks on TPU v6e

On the TPU VM (Python 3.12; install `torch_tpu` **before** `torch`, plus `jax[tpu]` for the Pallas MoE kernel and `transformers` / `fastapi` / `uvicorn`):

```bash
# Download checkpoint once into /mnt/data/hf_cache (or set HF_HOME)
export HF_HOME=/mnt/data/hf_cache
huggingface-cli download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16

# Run streaming latency benchmark (4 ranks, TP=4, Pallas sparse MoE decode):
./optim/run_bench_fast_decode.sh

# Or launch the FastAPI server (/health, /generate):
./optim/launch_fastapi_fast.sh
```

Override `HF_HOME` if your checkpoint is stored outside `/mnt/data/hf_cache`, and override `TPU_AGENT_SUITE_PYTHON=/path/to/your/venv/bin/python3` if your virtualenv is not at `/mnt/data/venvs/tpu_venv/bin/python3`.

---

## Model & Attribution

- **Model weights:** [`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) (not included in this repository; licensed by NVIDIA under OpenMDW-1.1).
- **Workflow tooling:** Initial onboarding and profiling workflows were run with [`google-pytorch/tpu-agent-suite`](https://github.com/google-pytorch/tpu-agent-suite) and [XProf](https://github.com/openxla/xprof).
