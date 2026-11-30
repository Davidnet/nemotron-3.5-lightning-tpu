# Draft: huggingface/transformers issue (NOT filed)

## Search result: this is a known bug, fixed on `main`, not yet in a release

Searched 2026-11-27 (`gh search issues/prs --repo huggingface/transformers`, terms: nemotron,
NemotronH, time_step_limit, dt_limit, selective_state_update):

| Item | State | What it is |
|---|---|---|
| [#50187](https://github.com/huggingface/transformers/issues/50187) | closed 2026-11-02 | Exactly this root cause: NemotronH mixer clamps `dt >= time_step_min`, ignoring `config.time_step_limit`. Closed by a maintainer after the companion PR was closed. |
| [#50188](https://github.com/huggingface/transformers/pull/50188) | closed, unmerged | One-line fix `self.time_step_limit = config.time_step_limit`. Closed: "checkpoints use `time_step_min`". |
| [#48989](https://github.com/huggingface/transformers/pull/48989) | **merged 2026-11-23** (`2f6f691`) | "fix(nemotron_h): honor configured Mamba time-step limits": same fix plus tests. Comments report Lightning-30B loss +0.106 nats at 8k and lost needle recall on Nano-4B. |
| [#49465](https://github.com/huggingface/transformers/issues/49465) | open | General Mamba2/Zamba2/…: the cached single-token path never applies `time_step_limit` (introduced by refactor #47452). |
| [#50939](https://github.com/huggingface/transformers/pull/50939) | open | Applies the mixer's limits in cached decoding (Mamba2, Bamba, GraniteMoeHybrid, NemotronH, Zamba2). |

`transformers==5.24.1` (latest on PyPI, 2026-11-24) does **not** contain #48989: its
`NemotronHMamba2Mixer.__init__` still sets `self.time_step_limit = (config.time_step_min, float("inf"))`.
Running `l0_test.py` against `2f6f691` gives **PASS** (B vs A and C vs A ≤ 5.3e-15 in fp64, 100% L1
router agreement).

**Recommendation: do not open a new issue.** If anything, post the comment below on #48989 or #49465
as extra evidence that the inconsistency also breaks prefill/decode *self*-consistency, not just
parity with NVIDIA's code. Release-timing is the only open question for users on 5.24.x.

---

## Optional comment (for #49465 / #48989)

> **NemotronH on `transformers==5.24.1`: chunked prefill and cached decode compute different functions
> (layer-0 evidence on Nemotron-3.5-Lightning-30B-A3B)**
>
> In 5.24.1 the NemotronH mixer's chunked path (`mamba2_chunk_scan`, `use_cache=False` / prefill)
> clamps `dt = softplus(dt + dt_bias)` to `>= time_step_min = 0.001`
> (`modeling_nemotron_h.py`: `self.time_step_limit = (config.time_step_min, float("inf"))` in
> `NemotronHMamba2Mixer.__init__`; applied by `dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1])`
> in `mamba2_chunk_scan`). The cached decode path (`mamba2_selective_state_update`) receives no
> `dt_limit` and never clamps. NVIDIA's reference code uses `config.time_step_limit = (0.0, inf)` in
> both paths.
>
> On the real layer-0 weights of `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, a 625-token chat
> prompt, CPU, pure-torch fallbacks, float64 (fp32 upcasts rewritten to fp64):
>
> * 12.6% of (token, head) pairs have `softplus(dt + dt_bias) < 0.001` (minimum 3.8e-6; 3 of 64 heads always).
> * Mixer output, prefill-64 + token-by-token decode vs a single chunked forward: max relative
>   error **2.8e-1** (expected ~1e-15). It is the same in fp32 and bf16, so this is algorithmic, not precision.
> * The first diverging intermediate is the effective `dt`. Everything upstream (in_proj, conv1d + conv state,
>   SiLU, x/B/C, raw dt) agrees to ~1e-14. Every differing element has chunked = 0.001 and decode < 0.001.
> * Downstream, the layer-1 MoE router's exact top-6 agreement between decode and chunked is 55.8% (decode positions).
>   With `mixer.time_step_limit = config.time_step_limit` it is 100% (fp64 and fp32), and all paths agree to 5e-15.
> * An independent naive sequential fp64 scan matches the chunked path only with the 0.001 clamp,
>   and matches the decode path only without it.
>
> Standalone repro (random weights, tiny dims, no download), attached as `repro_minimal.py`:
> stock 5.24.1 gives a decode-vs-chunked relative diff of 9.1e-3. With `time_step_limit = (0.0, inf)` it is 7.4e-7
> (the residual is the hard-coded fp32 upcast inside `mamba2_chunk_scan`).
> With #48989 (`2f6f691`) the stock line is also 7.4e-7.
>
> Practical impact: anyone comparing cached generation against a `use_cache=False` reference on 5.24.x
> sees a large and misleading "numerical" gap. #48989 fixes NemotronH because its limit becomes
> `(0.0, inf)` and both paths stop clamping. Models whose effective limit keeps a non-trivial bound
> (Zamba2's `(time_step_min, inf)`, configured `time_step_limit`s) still need #50939.

Environment: transformers 5.24.1, torch 2.15.0 (CPU), macOS arm64, Python 3.12; mamba_ssm,
causal_conv1d and kernels not installed (torch fallbacks verified by call tracing).
