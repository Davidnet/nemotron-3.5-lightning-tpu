# L0 Mamba-2 path parity: NemotronH, HF transformers 5.24.1, CPU

**Verdict: algorithmic mismatch, not precision noise.** In `transformers==5.24.1`, the chunked path
(`use_cache=False` / prefill, `mamba2_chunk_scan`) clamps `dt = softplus(dt + dt_bias)` to
`>= time_step_min = 0.001`. The recurrent decode path (`mamba2_selective_state_update`) never clamps.
On Lightning's layer 0, 12.7% of (token, head) dt values fall below 0.001, so the two paths compute
different functions. That alone accounts for the TPU L1 router gap: on CPU, decode vs chunked
L1 exact top-6 agreement is **55.8%** in fp64, fp32 and bf16 alike (TPU: ~53–54%). With a consistent dt
limit, fp64 paths agree to 6e-15 and L1 agreement is 100%. Full BF16 on top of that costs only ~2%
(97.7%).

Which side is "right": NVIDIA's reference code (`modeling_nemotron_h.py` in the model repos) uses
`self.time_step_limit = config.time_step_limit` = `(0.0, inf)` in **both** paths. `time_step_min` is
only the dt_bias **init** range. So the **recurrent** HF path matches the reference model, and the HF
**chunked** path (and therefore the TPU's eager HIGHEST chunked oracle) is the off-spec one.
Upstream fixed this in [#48989](https://github.com/huggingface/transformers/pull/48989) (merged
2026-11-23, not in any release yet; see `ISSUE.md`). Re-running this test against that commit gives **PASS**.

Reproduce: `cd offline/l0_test && .venv/bin/python -I l0_test.py` (≈9 min, single-threaded CPU;
output in `run_output.txt`, numbers in `results.json`; exit code 1 = MISMATCH).
Standalone: `.venv/bin/python -I repro_minimal.py` (random weights, tiny dims, no download).

## Setup

- `transformers==5.24.1`, `torch==2.15.0` CPU, Python 3.12, fresh venv (`.venv/`). No `trust_remote_code`.
- Downloaded config, tokenizer, the index and **one** shard (`model-00001-of-00014`), the only one
  holding `backbone.embeddings`, `layers.0.{norm,mixer.*}` and `layers.1.{norm,mixer.gate.*}`.
  13 tensors were read via `safe_open`. Only the 625 needed embedding rows were sliced.
- Prompt: a multi-paragraph technical user message through the chat template, 625 tokens.
  Pipeline: embed, L0 `NemotronHRMSNorm`, HF `NemotronHMamba2Mixer(config, layer_idx=0)` with the real weights.
- fp64: the stock HF file hard-codes fp32 upcasts (`.float()` ×9, `torch.float32` ×10, e.g. the whole
  `mamba2_chunk_scan`, gated norm and router), so "fp64" with stock code is really fp32 inside the scan.
  `l0_test.py` loads a copy of the HF modeling file with those upcasts rewritten to fp64 (same
  algorithm) for the honest fp64 rows. The `fp64_stockHF` rows are the unmodified file.

### Config facts (from `config.json`)

| item | value |
|---|---|
| layer pattern (M=Mamba, E=MoE, \*=attn) | `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` (52) |
| L0 / L1 | `mamba` (linear_attention) / `moe` ✔ |
| chunk_size, n_groups, conv_kernel | 128, 8, 4 |
| heads × head_dim, state | 64 × 64, 128 (intermediate 4096, conv_dim 6144) |
| `config.time_step_limit` | `(0.0, inf)` (class default; not in config.json) |
| `time_step_min / max / floor` | 0.001 / 0.1 / 1e-4 (dt_bias init range) |
| **HF mixer effective `time_step_limit`** | **`(0.001, inf)`**, hard-coded `(config.time_step_min, inf)` |
| gated norm | `NemotronHRMSNormGated`, group_size 512 (=4096/8), eps 1e-5, `y·silu(z)` **then** group-RMSNorm (norm_before_gate=False) |
| act / conv bias / proj bias | silu / True / False |
| `mamba_ssm_cache_dtype` | float32 |
| router | sigmoid, top-6 of 128, n_group=1, topk_group=1, norm_topk_prob, scale 2.5, fp32 `e_score_correction_bias` |

All L0/L1 weights are BF16 in the checkpoint (only `e_score_correction_bias` is F32).
`dt_bias` ranges over [-9.69, 21.25], so `softplus(dt_bias)` goes as low as 6e-5.

### Code paths that executed (traced by wrapping the module-level entry points)

`mamba_ssm`, `causal_conv1d` and `kernels` are not installed, so all calls are the pure-torch fallbacks in
`transformers/models/nemotron_h/modeling_nemotron_h.py`. The fused training path never ran (eval mode).

| path | `causal_conv1d_fn` | `causal_conv1d_update` | `mamba2_chunk_scan` | `mamba2_selective_state_update` |
|---|---|---|---|---|
| A chunked, no cache | 1 | 0 | 1 | 0 |
| B prefill 64 + decode | 1 | 561 | 1 | 561 |
| C recurrent from token 0 | 0 | 625 | 0 | 625 |

Path C pre-initializes the cache with zero conv/SSM state. Through the public API, token 0 would take
the length-1 *chunked* branch, since a fresh cache reports no previous state.

## Step 3: mixer output, per position

rel = ‖y − y_A‖₂ / ‖y_A‖₂ per position. Each column is the max over that position bucket. B is
compared on decode positions (≥ 64); its prefill positions 0–63 match A to ≤ 6e-16.

| run | path | max abs | 0–63 | 64–127 | 128–255 | 256–511 | 512–624 |
|---|---|---|---|---|---|---|---|
| fp64 | B vs A | 9.2e-2 | – | 2.2e-1 | 2.8e-1 | 2.2e-1 | 1.6e-1 |
| fp64 | C vs A | 2.4e-1 | 5.0e-1 | 4.7e-1 | 4.6e-1 | 4.0e-1 | 3.2e-1 |
| fp64 stock HF | B / C vs A | identical to fp64 rows |  |  |  |  |  |
| fp32 | B / C vs A | identical to fp64 rows |  |  |  |  |  |
| **fp64, limit=(0,inf)** | B vs A | 4.3e-15 | – | 4.0e-15 | 4.2e-15 | 5.7e-15 | 4.9e-15 |
| **fp64, limit=(0,inf)** | C vs A | 5.0e-15 | 5.3e-15 | 4.1e-15 | 4.2e-15 | 5.7e-15 | 4.7e-15 |
| fp64, decode also clamps 0.001 | B / C vs A | ≤ 5.4e-15 |  |  |  |  |  |
| fp32, limit=(0,inf) | B vs A | 2.5e-6 | – | 2.3e-6 | 2.6e-6 | 2.5e-6 | 3.1e-6 |
| fp32, limit=(0,inf) | C vs A | 2.5e-6 | 2.4e-6 | 2.3e-6 | 2.6e-6 | 2.5e-6 | 3.1e-6 |

- Stock: a 20–50% relative error that is **the same to all printed digits in fp64 and fp32**. That is
  the signature of a different function, not of rounding.
- Consistent limit: fp64 ~5e-15 (better than the 1e-12 target) and fp32 ~3e-6 (better than 1e-5).
  Error does not grow meaningfully with position (A < 0, so the state forgets). fp32 drifts from 2.3e-6
  to 3.1e-6 over 560 steps.
- Stock error *shrinks* slowly with position: the clamp's extra input injection matters most while the
  slow-decay heads' state is still small.

**Independent referee** (naive sequential fp64 Mamba-2 written from the math in `l0_test.py`):

| comparison | max rel |
|---|---|
| HF chunked A vs naive **with** clamp 0.001 | 1.6e-15 |
| HF chunked A vs naive **without** clamp | 7.3e-1 |
| HF recurrent C vs naive **without** clamp | 5.9e-15 |
| HF recurrent C vs naive **with** clamp | 5.0e-1 |
| HF chunked A, limit (0,inf), vs naive without clamp | 9.4e-16 |

Both HF kernels are individually correct implementations of SSD. They are fed different dt.

## Step 4: L1 router top-6 agreement vs path A of the same run

| run | B/A exact 6/6 (all) | B/A exact (decode ≥64) | B/A slot overlap | C/A exact | C/A overlap |
|---|---|---|---|---|---|
| fp64 | 0.603 | **0.558** | 0.9205 | 0.430 | 0.8824 |
| fp64 stock HF | 0.603 | 0.558 | 0.9205 | 0.430 | 0.8824 |
| fp32 | 0.603 | **0.558** | 0.9205 | 0.430 | 0.8824 |
| fp64, limit (0,inf) | 1.000 | 1.000 | 1.0000 | 1.000 | 1.0000 |
| fp64, decode also clamps | 1.000 | 1.000 | 1.0000 | 1.000 | 1.0000 |
| fp32, limit (0,inf) | 1.000 | 1.000 | 1.0000 | 1.000 | 1.0000 |

Noise floor: fp32 A vs fp64 A has exact agreement 1.000.
Against the NVIDIA-semantics naive referee, stock HF chunked A agrees on only 43.0% of tokens and stock HF B on 57.6%.

## Step 6: bisection (fp64, A vs B, decode positions)

| intermediate (in mixer order) | max abs diff | rel to max abs |
|---|---|---|
| in_proj output (z, xBC, dt) | 1.5e-13 | 2.2e-15 |
| conv1d + SiLU (incl. conv_state handling and padding) | 5.0e-14 | 1.4e-15 |
| x / B / C after split; B, C group repeat inside kernels | ≤ 3.5e-14 | ≤ 4.4e-15 |
| dt raw (pre-softplus) | 5.5e-14 | 2.0e-15 |
| **dt effective (softplus + dt_bias + limit)** | **9.95e-4** | **2.7e-5 ← FIRST DIVERGENCE** |
| SSM scan output y (incl. D skip) | 7.3e-1 | 6.0e-5 |
| gated RMSNorm | 1.3e-1 | 2.8e-1 |
| out_proj | 9.2e-2 | 7.2e-2 |

12.70% of decode (token, head) dt values differ. In **every** differing element, chunked dt = 0.001 exactly and
recurrent dt < 0.001 (as low as 4.8e-6). `A = -exp(A_log)`, the D skip, the norm/gate order and the group size are
shared code and agree. The mismatch shows up before the norm, and the norm only magnifies its relative size.

Responsible lines (`transformers/models/nemotron_h/modeling_nemotron_h.py`, 5.24.1):

```python
# NemotronHMamba2Mixer.__init__, L415
self.time_step_limit = (config.time_step_min, float("inf"))     # (0.001, inf); config.time_step_limit is (0.0, inf)

# forward(), chunk branch, L597 -> mamba2_chunk_scan, L295-296
dt_limit=self.time_step_limit,
    dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1])

# forward(), recurrent branch, L566 -> mamba2_selective_state_update, L232: no dt_limit is passed or applied
scan_output = mamba2_selective_state_update(recurrent_state, hidden_states, dt, A, B, C, D, z=None,
                                            dt_bias=dt_bias, dt_softplus=True, **kwargs)
    dt = F.softplus(dt)         # no clamp
```

## Step 5: BF16 precision attribution

This step only makes sense with step 3 passing, so it was run on the clamp-consistent mixer
(`time_step_limit = (0, inf)`, NVIDIA semantics), where fp64 B equals A. Metric: L1 exact top-6
agreement of path B (fp32 unless noted) vs the fp64 chunked A on decode positions; one factor added at a time.

| factor (alone, on fp32 baseline) | exact 6/6 | slot overlap |
|---|---|---|
| fp32 baseline | 1.000 | 1.0000 |
| weights in BF16 | 1.000 | 1.0000 (no-op: the checkpoint is already BF16) |
| mixer input x in BF16 | 0.995 | 0.9991 |
| in_proj output in BF16 | 0.996 | 0.9994 |
| conv1d+SiLU output in BF16 | 0.995 | 0.9991 |
| dBx increment in BF16 | 0.995 | 0.9991 |
| **conv state stored in BF16** | **0.989** | 0.9982 |
| scan output y (readout) in BF16 | 0.993 | 0.9988 |
| all of the above | 0.984 | 0.9973 |
| full BF16 module, B (stock HF dtype handling) | 0.977 | 0.9961 |
| full BF16 module, chunked A | 0.984 | 0.9973 |

TPU analogs with the **stock** mixer:

| | exact 6/6 | overlap |
|---|---|---|
| stock fp32, B vs fp64 A | 0.558 | 0.9115 |
| stock full BF16, B vs fp64 A (TPU decode vs HIGHEST chunked) | **0.554** | 0.9118 |
| stock full BF16, chunked A vs fp64 A (TPU chunked BF16 vs HIGHEST) | **0.988** | 0.9979 |

These reproduce the TPU pattern (L1 ~53–54% recurrent, ~98% chunked BF16 vs HIGHEST). No single BF16
factor gets anywhere near 53%: the largest one, the BF16 conv state, costs 1.1 points. All BF16 effects
together cost ~2 points. The gap toward ~53% comes entirely from the dt-limit mismatch.

## Implications for the TPU project

1. The ~46% L1 routing change is a real semantic difference between the two HF paths, not noise. The
   TPU recurrent decode follows NVIDIA's reference semantics. The eager HIGHEST **chunked** oracle and the
   prefill use the 0.001 floor that the reference model never applies. Prefill and decode on TPU
   currently run different math for the same weights.
2. Fix: set `mixer.time_step_limit = tuple(config.time_step_limit)` (= `(0.0, inf)`) on every Mamba
   layer, for both the oracle and the served model, or move to a transformers release that contains
   #48989. Then re-run the Gate 1 / Control B parity audit. Expect L1 ≈ 97–98% for BF16 decode vs the
   HIGHEST oracle. The "recurrent cannot match chunked" open question in PLAN.md §3 should then close.
3. Final top-1 was 98% despite the L1 gap because the effect is small at ~1k tokens. Upstream reports
   show it grows with context (#50187: +25% answer loss at 18k; #48989: +0.106 nats at 8k on Lightning, and
   needle-recall loss on Nano-4B). Long-context quality evals are invalid until the limit is fixed.

## Minimal standalone repro (`repro_minimal.py`)

Random weights, hidden 64, 8 heads × 16, 2 groups, state 16, chunk 16, fp64. `dt_bias` is spread over [-10, 2]
so that some heads fall below 0.001 (with the default init `dt_bias = 1` the bug is invisible):

| transformers | decode vs chunked, max rel |
|---|---|
| 5.24.1 stock | 9.1e-3 |
| 5.24.1 with `time_step_limit=(0,inf)` | 7.4e-7 (residual = hard-coded fp32 inside `mamba2_chunk_scan`) |
| main @ `2f6f691` (#48989) stock | 7.4e-7 |

Upstream status and a draft comment are in `ISSUE.md`. No new issue was filed (it would be a duplicate
of #50187 / #49465, and the fix is merged).
