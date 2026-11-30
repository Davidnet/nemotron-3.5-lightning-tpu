# Curated Benchmark, Parity, and Diagnostic Results

This directory holds the small JSON summaries backing the tables and charts in
[the write-up](https://www.davidcardozo.com/nemotron-on-tpu/) ([`blog/nemotron-on-tpu.md`](../blog/nemotron-on-tpu.md)). Raw XProf traces, HLO
dumps, and full per-token response logs are intentionally excluded.

## `decode_progression/`

Streaming latency benchmarks on 4× TPU v6e (`ct6e-standard-4t`, BF16 weights, single-request streaming):

| File | Build | 1,024 → 128 TPOT (p50) | Notes |
|---|---|---:|---|
| `01_eager_baseline.json` | Eager PyTorch (4-chip EP) | 143.00 ms | 218.22 ms TTFT |
| `02_first_compiled.json` | First compiled static-cache step | 65.86 ms | `torch.compile(backend="tpu", dynamic=False, fullgraph=True)` |
| `03_dense_local_experts.json` | Dense 32 local experts, no gather | 18.61 ms | Eliminates gather/transpose of local experts |
| `04_sparse_pallas_ep.json` | Sparse Pallas MoE kernel (EP) | 6.22 ms | Reads only top-6 selected experts |
| `05_sharded_experts_tp_pinned.json` | TP-sharded experts + pinned host + pipelined readback | 3.76 ms | All 4 chips collaborate on each selected expert |
| `06_final_fully_sharded.json` | Final fully sharded TP=4 decoder | **1.92 ms** | 1,024 → 128: 52.42 ms TTFT, 296.23 ms E2E; 8,192 → 1,024: **163.83 ms TTFT**, **1.91 ms TPOT**, 2.12 s E2E |
| `07_longctx_32k.json` | Long-context 32K cache build | 2.07 ms | 30,000 → 128: 700.38 ms TTFT, 2.09 ms TPOT |

## `prefill_progression/`

Median time to first token (TTFT, 5 warm requests) on 8,192-token prompts:

| File | Build | 8,192 TTFT (p50) | Output length |
|---|---|---:|---:|
| `01_initial_8k.json` | Initial 8K build | 1,463.62 ms | 1,024 |
| `02_last_token_logits.json` | Compute logits on last token only | 1,441.56 ms | 16 |
| `03_hoist_down_transpose.json` | Hoist MoE down-projection transpose out of chunk loop | 1,001.13 ms | 16 |
| `04_chunk_2048.json` | 2,048-token prefill chunks | 700.13 ms | 16 |
| `05_sharded_dense_layers.json` | Sharded dense layers + LM head | 420.55 ms | 1,024 |
| `06_compiled_segments_sparse_moe.json` | Compiled 2,048-token segments + sparse grouped-MM prefill | 253.50 ms | 1,024 |
| `../decode_progression/06_final_fully_sharded.json` | Final build (8,192 bucket + BF16 AR) | **163.83 ms** | 1,024 |

## `parity_and_eval/`

- `parity_noisefloor_before_timestep_fix.json` — Gate 1 noise-floor audit before restoring `time_step_limit = (0.0, inf)` (754/769 teacher-forced next-token match; 411/769 layer-1 top-6 expert agreement).
- `parity_gate1_after_timestep_fix.json` — Gate 1 audit after restoring `time_step_limit = (0.0, inf)` (748/769 = 97.27% layer-1 top-6 expert agreement; 81.35% mean across all 23 MoE layers).
- `parity_v3_paired_comparison.json` — Paired 3,073-token teacher-forced comparison against unmodified native Hugging Face.
- `gsm8k_paired_summary.json` — Paired 100-question GSM8K greedy evaluation (thinking OFF): 93/100 each, 97/100 final-answer agreement, 44/100 exact token-sequence match.
- `determinism_summary.json` — Repeatability check confirming bit-identical outputs across back-to-back runs.
- `longctx_30k_before_ref_fix.json` / `longctx_30k_after_ref_fix.json` — 30K-token long-context parity (3 prompts × 256 tokens = 768 positions) before (732/768 vs 748/768) and after (747/768 vs 746/768) fixing the 4-chip HF pipeline reference attention mask bug.

## `diagnostics_and_unit_tests/`

- `period3_tp_profiling.json` — Multi-chip XProf analysis of the intermediate-build period-3 slow decode step (local paths sanitized).
- `newvm_osl256_step_histogram.json` — Per-step decode latency histogram on a fresh v6e-4 VM after sharding dense layers (0 slow steps across 1,270 steady-state steps).
- `test_dense_tp_sharding.json`, `test_segmented_prefill.json`, `test_sparse_moe_prefill.json`, `moe_combine_microbench.json` — Unit test and microbenchmark verification outputs.
