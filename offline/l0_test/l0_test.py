#!/usr/bin/env python3
"""L0 Mamba-2 path-parity test for NemotronH (HF transformers native implementation), CPU only.

Question: does the recurrent (decode / selective_state_update) path of
`NemotronHMamba2Mixer` compute the same function as the chunked (prefill / use_cache=False)
path, independent of precision?

Usage (from this directory):
    .venv/bin/python -I l0_test.py            # downloads only what it needs, runs everything
    .venv/bin/python -I l0_test.py --quick    # shorter prompt for a smoke test

Only config/tokenizer/index and the single shard that holds the embeddings, layer 0 and the
layer-1 router are downloaded; only those tensors are read (safetensors.safe_open).
Writes results.json next to this file and prints a PASS / MISMATCH summary.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import inspect
import json
import math
import os
import sys
import time
import types

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
import torch.nn.functional as F

import transformers
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.nemotron_h import modeling_nemotron_h as STOCK
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = os.path.join(HERE, "hf_files")
REPO = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
PREFILL = 64
TOPK = 6

# Single-threaded: the per-token decode ops are tiny and OpenMP contention makes them ~10x slower.
torch.set_num_threads(1)


# ----------------------------------------------------------------------------------------------
# 0. Files
# ----------------------------------------------------------------------------------------------
NEEDED_PREFIXES = (
    "backbone.embeddings.",
    "backbone.layers.0.mixer.",
    "backbone.layers.0.norm.",
    "backbone.layers.1.mixer.gate.",
    "backbone.layers.1.norm.",
)


def fetch_files():
    from huggingface_hub import hf_hub_download

    meta = ["config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "chat_template.jinja", "generation_config.json"]
    for f in meta:
        if not os.path.exists(os.path.join(FILES, f)):
            hf_hub_download(REPO, f, local_dir=FILES, token=False)
    wmap = json.load(open(os.path.join(FILES, "model.safetensors.index.json")))["weight_map"]
    keys = sorted(k for k in wmap if k.startswith(NEEDED_PREFIXES))
    shards = sorted({wmap[k] for k in keys})
    for s in shards:
        if not os.path.exists(os.path.join(FILES, s)):
            print(f"[fetch] downloading {s} (only shard needed)")
            hf_hub_download(REPO, s, local_dir=FILES, token=False)
    return keys, {k: wmap[k] for k in keys}, shards


def load_tensors(keys, kmap, token_ids):
    from safetensors import safe_open

    out = {}
    by_shard = {}
    for k in keys:
        by_shard.setdefault(kmap[k], []).append(k)
    for shard, ks in by_shard.items():
        with safe_open(os.path.join(FILES, shard), framework="pt") as f:
            for k in ks:
                if k == "backbone.embeddings.weight":
                    sl = f.get_slice(k)
                    # only the rows we need (avoid materialising the 700 MB table)
                    out["emb_rows"] = torch.stack([sl[i : i + 1][0] for i in token_ids.tolist()])
                    out["emb_dtype"] = sl.get_dtype()
                else:
                    out[k] = f.get_tensor(k)
    return out


# ----------------------------------------------------------------------------------------------
# 1. Module variants of the HF NemotronH modeling file
# ----------------------------------------------------------------------------------------------
def make_hp_module():
    """The stock HF modeling file with every hard-coded fp32 upcast (`.float()`, `torch.float32`)
    replaced by fp64. Identical algorithm; lets us run the HF code honestly in float64."""
    src = open(STOCK.__file__).read()
    n1, n2 = src.count(".float()"), src.count("torch.float32")
    src = src.replace(".float()", ".to(_HP)").replace("torch.float32", "_HP")
    name = "transformers.models.nemotron_h._modeling_nemotron_h_fp64"
    mod = types.ModuleType(name)
    mod.__file__ = STOCK.__file__
    mod.__package__ = "transformers.models.nemotron_h"
    mod.__dict__["_HP"] = torch.float64
    sys.modules[name] = mod
    exec(compile(src, STOCK.__file__ + "<fp64>", "exec"), mod.__dict__)
    mod._rewrites = (n1, n2)
    return mod


TRACED = ("causal_conv1d_fn", "causal_conv1d_update", "mamba2_chunk_scan",
          "mamba2_selective_state_update", "mamba2_split_conv1d_scan_combined")


class Tracer:
    """Wraps the module-level kernel entry points the mixer calls, to (a) prove which
    implementation ran and (b) capture intermediates for the bisection."""

    def __init__(self, mod):
        self.mod = mod
        self.calls = {n: 0 for n in TRACED}
        self.impl = {n: f"{getattr(mod, n).__module__}.{getattr(mod, n).__qualname__}" for n in TRACED}
        self.capture = None  # list of dicts when capturing
        self.orig = {n: getattr(mod, n) for n in TRACED}
        self.transform = {}  # name -> callable(output, args, kwargs) -> output (precision experiments)

    @contextlib.contextmanager
    def active(self):
        def wrap(name, fn):
            def w(*a, **kw):
                self.calls[name] += 1
                out = fn(*a, **kw)
                if name in self.transform:
                    out = self.transform[name](out, a, kw)
                if self.capture is not None:
                    self.capture.append((name, a, kw, out))
                return out
            return w

        # snapshot at entry so that functions swapped in by an enclosing context are the ones traced
        self.orig = {n: getattr(self.mod, n) for n in TRACED}
        for n in TRACED:
            setattr(self.mod, n, wrap(n, self.orig[n]))
        try:
            yield self
        finally:
            for n in TRACED:
                setattr(self.mod, n, self.orig[n])


def build(mod, cfg, W, dtype):
    mixer = mod.NemotronHMamba2Mixer(cfg, layer_idx=0)
    sd = {k[len("backbone.layers.0.mixer."):]: v for k, v in W.items() if k.startswith("backbone.layers.0.mixer.")}
    mixer.load_state_dict(sd, strict=True)
    mixer = mixer.to(dtype).eval()
    norm0 = mod.NemotronHRMSNorm(cfg.hidden_size, eps=cfg.layer_norm_epsilon)
    norm0.weight.data.copy_(W["backbone.layers.0.norm.weight"].to(torch.float32))
    norm1 = mod.NemotronHRMSNorm(cfg.hidden_size, eps=cfg.layer_norm_epsilon)
    norm1.weight.data.copy_(W["backbone.layers.1.norm.weight"].to(torch.float32))
    router = mod.NemotronHTopkRouter(cfg)
    router.weight.data.copy_(W["backbone.layers.1.mixer.gate.weight"].to(router.weight.dtype))
    router.e_score_correction_bias.data.copy_(W["backbone.layers.1.mixer.gate.e_score_correction_bias"])
    return mixer, norm0.to(dtype), norm1.to(dtype), router


# ----------------------------------------------------------------------------------------------
# 2. The three paths (driving the HF mixer exactly as NemotronHModel/generate would)
# ----------------------------------------------------------------------------------------------
def path_A(mixer, x):
    """chunked, full sequence, no cache (use_cache=False path)"""
    return mixer(x)


def path_B(mixer, cfg, x, n_prefill=PREFILL, post_step=None):
    """chunked prefill of the first n tokens with a cache, then one token at a time"""
    cache = DynamicCache(config=cfg)
    outs = [mixer(x[:, :n_prefill], cache=cache)]
    if post_step:
        post_step(cache)
    for t in range(n_prefill, x.shape[1]):
        outs.append(mixer(x[:, t : t + 1], cache=cache))
        if post_step:
            post_step(cache)
    return torch.cat(outs, 1)


def path_C(mixer, cfg, x, state_dtype, post_step=None):
    """fully recurrent from token 0: zero conv + SSM state, every token through
    causal_conv1d_update + selective_state_update. (Through the public API the first token
    would take the length-1 *chunked* branch because the cache has no previous state, so we
    initialise the cache with zero states explicitly; state dtype = what prefill would store.)"""
    cache = DynamicCache(config=cfg)
    layer = cache.layers[0]
    conv0 = torch.zeros(1, mixer.conv_dim, mixer.conv_kernel_size, dtype=x.dtype)
    ssm0 = torch.zeros(1, mixer.num_heads, mixer.head_dim, mixer.ssm_state_size, dtype=state_dtype)
    layer.lazy_initialization(conv_states=conv0, recurrent_states=ssm0, conv_kernel_size=mixer.conv_kernel_size)
    layer.has_previous_state[0] = True
    outs = []
    for t in range(x.shape[1]):
        outs.append(mixer(x[:, t : t + 1], cache=cache))
        if post_step:
            post_step(cache)
    return torch.cat(outs, 1)


# ----------------------------------------------------------------------------------------------
# 3. Independent referee: naive sequential Mamba-2 in float64, written from the math
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def naive_mamba2(W, cfg, x, dt_min_clamp):
    p = {k[len("backbone.layers.0.mixer."):]: v.double() for k, v in W.items() if k.startswith("backbone.layers.0.mixer.")}
    H, P, N, G, K = cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups, cfg.conv_kernel
    I = H * P
    x = x[0].double()
    T = x.shape[0]
    zxbcdt = x @ p["in_proj.weight"].T
    z, xBC, dt = zxbcdt.split([I, I + 2 * G * N, H], -1)
    w = p["conv1d.weight"][:, 0, :]  # (C, K)
    xpad = F.pad(xBC.T, (K - 1, 0))  # (C, T+K-1)
    conv = torch.stack([(xpad[:, t : t + K] * w).sum(-1) for t in range(T)], 0) + p["conv1d.bias"]
    conv = F.silu(conv)
    xs, B, C = conv.split([I, G * N, G * N], -1)
    xs = xs.view(T, H, P)
    B = B.view(T, G, N).repeat_interleave(H // G, 1)
    C = C.view(T, G, N).repeat_interleave(H // G, 1)
    dt = F.softplus(dt + p["dt_bias"])
    if dt_min_clamp is not None:
        dt = dt.clamp(min=dt_min_clamp)
    A = -torch.exp(p["A_log"])
    h = torch.zeros(H, P, N, dtype=torch.float64)
    ys = []
    for t in range(T):
        h = h * torch.exp(dt[t] * A)[:, None, None] + (dt[t][:, None, None] * xs[t][:, :, None]) * B[t][:, None, :]
        ys.append(torch.einsum("hpn,hn->hp", h, C[t]) + p["D"][:, None] * xs[t])
    y = torch.stack(ys).reshape(T, I)
    g = y * F.silu(z)
    g = g.view(T, G, I // G)
    g = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + cfg.layer_norm_epsilon)
    g = g.reshape(T, I) * p["norm.weight"]
    return (g @ p["out_proj.weight"].T)[None]


# ----------------------------------------------------------------------------------------------
# 4. Metrics
# ----------------------------------------------------------------------------------------------
BUCKETS = [(0, 64), (64, 128), (128, 256), (256, 512), (512, 10**9)]


def per_pos(y, ref):
    d = (y.double() - ref.double())[0]
    r = ref.double()[0]
    absmax = d.abs().amax(-1)
    rel = d.norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-300)
    return absmax, rel


def summarize_diff(y, ref, start=0):
    absmax, rel = per_pos(y, ref)
    T = absmax.shape[0]
    out = {"max_abs": float(absmax[start:].max()), "max_rel": float(rel[start:].max()),
           "median_rel": float(rel[start:].median()), "buckets": {}}
    for lo, hi in BUCKETS:
        lo2, hi2 = max(lo, start), min(hi, T)
        if lo2 < hi2:
            out["buckets"][f"{lo}-{min(hi, T) - 1}"] = {"max_abs": float(absmax[lo2:hi2].max()),
                                                       "max_rel": float(rel[lo2:hi2].max())}
    return out


def first_last_bucket_ratio(s):
    b = list(s["buckets"].values())
    return b[-1]["max_rel"] / max(b[0]["max_rel"], 1e-300)


@torch.no_grad()
def route(norm1, router, emb, mixer_out):
    h1 = emb + mixer_out.to(emb.dtype)           # residual (NemotronHBlock: residual + mixer(norm(x)))
    hn = norm1(h1.to(norm1.weight.dtype))
    _, _, idx = router(hn)
    return idx


def agree(idx, ref, start=0):
    a, b = idx[start:], ref[start:]
    A = torch.zeros(a.shape[0], 128, dtype=torch.bool).scatter_(1, a, True)
    Bm = torch.zeros(b.shape[0], 128, dtype=torch.bool).scatter_(1, b, True)
    ov = (A & Bm).sum(-1).double()
    return {"exact_6of6": float((ov == TOPK).double().mean()), "mean_overlap": float((ov / TOPK).mean())}


# ----------------------------------------------------------------------------------------------
# 5. Precision helpers
# ----------------------------------------------------------------------------------------------
def bf16_round(t):
    return t.to(torch.bfloat16).to(t.dtype)


def patched_selective_state_update(mod, round_dbx=False, clamp_min=None):
    """Source-level copy of HF's mamba2_selective_state_update with optional edits."""
    src = inspect.getsource(inspect.unwrap(STOCK.mamba2_selective_state_update))
    src = src[src.index("def "):]
    if "_HP" in mod.__dict__:  # same rewrite as make_hp_module
        src = src.replace(".float()", ".to(_HP)").replace("torch.float32", "_HP")
    if round_dbx:
        old = "dBx = (dB * hidden_states[..., None]).to(device=state.device)"
        assert old in src
        src = src.replace(old, old + "\n    dBx = dBx.to(torch.bfloat16).to(dBx.dtype)")
    if clamp_min is not None:
        old = "    dt = dt[..., None]\n"
        assert old in src
        src = src.replace(old, f"    dt = torch.clamp(dt, min={clamp_min!r})\n" + old)
    ns = dict(mod.__dict__)
    exec(src, ns)
    return ns["mamba2_selective_state_update"]


@contextlib.contextmanager
def swap(mod, name, fn):
    old = getattr(mod, name)
    setattr(mod, name, fn)
    try:
        yield
    finally:
        setattr(mod, name, old)


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------
PROMPT = """I'm designing the inference stack for a hybrid language model that interleaves Mamba-2 state-space layers, mixture-of-experts feed-forward layers and a few grouped-query attention layers, and I need a careful technical review before we commit to the design.

Context. The model has 52 layers. Mamba-2 layers use 64 heads of dimension 64, an SSM state size of 128, 8 B/C groups, a depthwise causal convolution with kernel size 4 and a gated RMSNorm before the output projection. Prefill uses the chunked SSD algorithm with a chunk size of 128, while decoding uses the single-step recurrence: the state is decayed by exp(dt * A), the input is injected as dt * B * x, and the output is read out with C plus a D skip connection. MoE layers use 128 routed experts with sigmoid scoring, a per-expert score-correction bias, top-6 selection, normalised top-k weights and a routed scaling factor of 2.5, plus one shared expert.

Questions.
1. Numerics: we keep the SSM state in float32 but run the projections in bfloat16 on TPU. Which parts of the recurrence are most sensitive to bfloat16 rounding: the state decay, the dt * B * x increment, the C readout, or the convolution state? Please reason about error accumulation over a few thousand decode steps, and explain whether errors in the state should grow, saturate or decay given that A is negative.
2. Equivalence: the chunked and the recurrent forms are supposed to compute exactly the same function. List every place where an implementation could accidentally make them differ, for example softplus and the dt bias, clamping of dt to a minimum or maximum, the order of gating and normalisation, the group size used by the gated norm, the repeat of B and C across heads, the padding of the last chunk, and how the convolution state is initialised from the prompt.
3. Routing stability: after a single Mamba layer, how much would you expect top-6 expert selections to change if the hidden states move by one part in a thousand? How should we distinguish genuine numerical noise from a real bug when comparing two implementations?
4. Testing: propose a test plan that runs on a laptop CPU in float64 and float32, compares the paths position by position, and attributes any remaining gap to individual precision choices.

Please be concrete, give formulas where they help, and point out anything in this design that looks risky for long-context serving at 32k to 256k tokens. Finally, suggest the metrics and thresholds we should track in continuous integration so that a regression in either path is caught before it reaches production, and explain how those thresholds should scale with sequence length and with the number of layers between the Mamba layer and the first router."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="truncate prompt to 200 tokens")
    ap.add_argument("--no-attrib", action="store_true", help="skip precision attribution")
    args = ap.parse_args()
    t0 = time.time()
    R = {"transformers": transformers.__version__, "torch": torch.__version__}
    print(f"transformers {transformers.__version__}  torch {torch.__version__}  device=cpu")

    keys, kmap, shards = fetch_files()
    cfg = NemotronHConfig.from_pretrained(FILES)
    tok = AutoTokenizer.from_pretrained(FILES)

    # ---------------- config report
    lt = cfg.layer_types
    pattern = "".join({"linear_attention": "M", "moe": "E", "full_attention": "*", "mlp": "-"}.get(t, "?") for t in lt)
    assert lt[0] == "linear_attention", lt[0]
    assert lt[1] == "moe", lt[1]
    cfg_rep = {
        "layer_pattern (M=mamba,E=moe,*=attn)": pattern,
        "L0": lt[0], "L1": lt[1],
        "chunk_size": cfg.chunk_size, "n_groups": cfg.n_groups, "conv_kernel": cfg.conv_kernel,
        "mamba_num_heads": cfg.mamba_num_heads, "mamba_head_dim": cfg.mamba_head_dim,
        "ssm_state_size": cfg.ssm_state_size, "hidden_size": cfg.hidden_size,
        "config.time_step_limit": list(cfg.time_step_limit), "config.time_step_min": cfg.time_step_min,
        "config.time_step_max": cfg.time_step_max, "config.time_step_floor": cfg.time_step_floor,
        "mixer.time_step_limit (HF native, effective)": None,
        "gated_norm": f"NemotronHRMSNormGated(group_size={cfg.mamba_num_heads * cfg.mamba_head_dim // cfg.n_groups}, "
                      f"eps={cfg.layer_norm_epsilon}); y*silu(z) then group-RMSNorm (norm_before_gate=False)",
        "mamba_hidden_act": cfg.mamba_hidden_act, "use_conv_bias": cfg.use_conv_bias, "use_bias": cfg.use_bias,
        "mamba_ssm_cache_dtype": cfg.mamba_ssm_cache_dtype,
        "router": f"sigmoid, top{cfg.num_experts_per_tok} of {cfg.n_routed_experts}, n_group={cfg.n_group}, "
                  f"topk_group={cfg.topk_group}, norm_topk_prob={cfg.norm_topk_prob}, "
                  f"routed_scaling_factor={cfg.routed_scaling_factor}",
        "shards_downloaded": shards, "tensors_loaded": len(keys),
    }

    # ---------------- prompt
    ids = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True,
                                  tokenize=True, return_tensors="pt", return_dict=True)["input_ids"][0]
    if args.quick:
        ids = ids[:200]
    T = ids.shape[0]
    print(f"prompt tokens: {T}")
    R["prompt_tokens"] = T

    W = load_tensors(keys, kmap, ids)
    W = {k: v for k, v in W.items()}
    emb_rows = W.pop("emb_rows")
    W.pop("emb_dtype")

    HP = make_hp_module()
    tmp_mixer = STOCK.NemotronHMamba2Mixer(cfg, layer_idx=0)
    cfg_rep["mixer.time_step_limit (HF native, effective)"] = list(tmp_mixer.time_step_limit)
    del tmp_mixer
    R["config"] = cfg_rep
    print("\n== config")
    for k, v in cfg_rep.items():
        print(f"  {k}: {v}")
    print(f"  fp64 variant: rewrote {HP._rewrites[0]} '.float()' and {HP._rewrites[1]} 'torch.float32' in the HF file")

    # dt statistics (where does the HF chunked clamp bite?)
    with torch.no_grad():
        m, n0, _, _ = build(HP, cfg, W, torch.float64)
        x64 = n0(emb_rows.double()[None])
        zx = m.in_proj(x64)
        dt_raw = zx[..., -cfg.mamba_num_heads:]
        dt_sp = F.softplus(dt_raw + m.dt_bias)
        below = dt_sp < cfg.time_step_min
        R["dt_stats"] = {
            "frac_(token,head)_softplus_dt_below_time_step_min": float(below.double().mean()),
            "frac_tokens_with_any_head_below": float(below.any(-1).double().mean()),
            "heads_ever_below": int(below.any(1).sum()),
            "heads_always_below": int(below.all(1).sum()),
            "min_softplus_dt": float(dt_sp.min()),
        }
        print("\n== dt after softplus (L0, real prompt)")
        for k, v in R["dt_stats"].items():
            print(f"  {k}: {v}")
        del m, zx

    results = {}
    traces = {}

    def run_all(label, mod, dtype, state_dtype, fix=None, extra_paths=True):
        """fix: None | 'limit0' (mixer uses config.time_step_limit=(0,inf), like NVIDIA's reference code)
        | 'clamp_rec' (recurrent path also clamps at time_step_min)"""
        tr = Tracer(mod)
        mixer, norm0, norm1, router = build(mod, cfg, W, dtype)
        if fix == "limit0":
            mixer.time_step_limit = tuple(cfg.time_step_limit)
        emb = emb_rows.to(dtype)[None]
        x = norm0(emb)
        ctx = swap(mod, "mamba2_selective_state_update",
                   patched_selective_state_update(mod, clamp_min=cfg.time_step_min)) if fix == "clamp_rec" \
            else contextlib.nullcontext()
        with torch.no_grad(), ctx, tr.active():
            c0 = dict(tr.calls)
            yA = path_A(mixer, x)
            cA = {k: tr.calls[k] - c0[k] for k in TRACED}
            c0 = dict(tr.calls)
            yB = path_B(mixer, cfg, x)
            cB = {k: tr.calls[k] - c0[k] for k in TRACED}
            yC = cC = None
            if extra_paths:
                c0 = dict(tr.calls)
                yC = path_C(mixer, cfg, x, state_dtype)
                cC = {k: tr.calls[k] - c0[k] for k in TRACED}
        rA, rB = route(norm1, router, emb, yA), route(norm1, router, emb, yB)
        out = {"y": {"A": yA, "B": yB, "C": yC}, "idx": {"A": rA[:, :], "B": rB}, "emb": emb,
               "calls": {"A": cA, "B": cB, "C": cC}, "impl": tr.impl}
        if yC is not None:
            out["idx"]["C"] = route(norm1, router, emb, yC)
        results[label] = out
        return out

    # ---------------- step 2/3: three paths, fp64 (honest), fp64 (stock HF), fp32 (stock HF)
    print("\n== running paths ...")
    run_all("fp64", HP, torch.float64, torch.float64)
    run_all("fp64_stockHF", STOCK, torch.float64, torch.float32)
    run_all("fp32", STOCK, torch.float32, torch.float32)
    # fixed variants
    run_all("fp64_fix_limit0", HP, torch.float64, torch.float64, fix="limit0")
    run_all("fp64_fix_clamp_rec", HP, torch.float64, torch.float64, fix="clamp_rec")
    run_all("fp32_fix_limit0", STOCK, torch.float32, torch.float32, fix="limit0")
    print(f"   done ({time.time() - t0:.0f}s)")

    # code-path report
    R["code_paths"] = {"implementations": results["fp64"]["impl"],
                       "calls_per_path(fp32 stock)": results["fp32"]["calls"],
                       "mamba_ssm_installed": importlib.util.find_spec("mamba_ssm") is not None,
                       "causal_conv1d_installed": importlib.util.find_spec("causal_conv1d") is not None,
                       "kernels_installed": importlib.util.find_spec("kernels") is not None}
    print("\n== code paths executed")
    for k, v in R["code_paths"].items():
        print(f"  {k}: {v}")

    # naive referees (float64, from the math)
    x64 = results["fp64"]["emb"]
    with torch.no_grad():
        n0 = build(HP, cfg, W, torch.float64)[1]
        xn = n0(x64)
    naive0 = naive_mamba2(W, cfg, xn, None)
    naive_clamp = naive_mamba2(W, cfg, xn, cfg.time_step_min)

    # ---------------- step 3 table
    print("\n== step 3: per-position mixer-output diffs (rel = ||d||/||ref|| per position; B compared on decode positions >= 64)")
    S3 = {}

    def add(name, y, ref, start=0):
        s = summarize_diff(y, ref, start)
        S3[name] = s
        b = " ".join(f"[{k}] {v['max_rel']:.1e}" for k, v in s["buckets"].items())
        print(f"  {name:44s} max_abs {s['max_abs']:.2e}  max_rel {s['max_rel']:.2e}  med_rel {s['median_rel']:.1e} | {b}")

    for lab in ["fp64", "fp64_stockHF", "fp32", "fp64_fix_limit0", "fp64_fix_clamp_rec", "fp32_fix_limit0"]:
        y = results[lab]["y"]
        ref = y["A"]
        add(f"{lab}: B vs A", y["B"], ref, PREFILL)
        add(f"{lab}: B vs A (prefill 0-63)", y["B"][:, :PREFILL], ref[:, :PREFILL])
        add(f"{lab}: C vs A", y["C"], ref)
    print("  -- referee: naive sequential fp64 scan, from the math")
    y = results["fp64"]["y"]
    add("HF A (chunked) vs naive[dt clamp min=0.001]", y["A"], naive_clamp)
    add("HF A (chunked) vs naive[no clamp]", y["A"], naive0)
    add("HF B (recurrent) vs naive[no clamp]", y["B"], naive0)
    add("HF C (recurrent) vs naive[no clamp]", y["C"], naive0)
    add("HF C (recurrent) vs naive[dt clamp min=0.001]", y["C"], naive_clamp)
    add("fix limit0: HF A vs naive[no clamp]", results["fp64_fix_limit0"]["y"]["A"], naive0)
    R["step3"] = S3

    # ---------------- step 4: router agreement
    print("\n== step 4: L1 router top-6 agreement vs path A of the same run (all positions; B also decode-only)")
    S4 = {}
    for lab in ["fp64", "fp64_stockHF", "fp32", "fp64_fix_limit0", "fp64_fix_clamp_rec", "fp32_fix_limit0"]:
        I = results[lab]["idx"]
        S4[lab] = {"B_vs_A": agree(I["B"], I["A"]), "B_vs_A_decode_only": agree(I["B"], I["A"], PREFILL),
                   "C_vs_A": agree(I["C"], I["A"])}
        print(f"  {lab:22s} B/A exact {S4[lab]['B_vs_A']['exact_6of6']:.3f} overlap {S4[lab]['B_vs_A']['mean_overlap']:.4f} | "
              f"B/A decode exact {S4[lab]['B_vs_A_decode_only']['exact_6of6']:.3f} | "
              f"C/A exact {S4[lab]['C_vs_A']['exact_6of6']:.3f} overlap {S4[lab]['C_vs_A']['mean_overlap']:.4f}")
    I64 = results["fp64"]["idx"]
    I32 = results["fp32"]["idx"]
    S4["noise_floor: fp32 A vs fp64 A"] = agree(I32["A"], I64["A"])
    print(f"  noise floor fp32-A vs fp64-A: exact {S4['noise_floor: fp32 A vs fp64 A']['exact_6of6']:.3f}")
    with torch.no_grad():
        mixer_, _, norm1, router = build(HP, cfg, W, torch.float64)
        idx_naive0 = route(norm1, router, x64, naive0)
        idx_naivec = route(norm1, router, x64, naive_clamp)
    S4["fp64 A vs naive[no clamp]"] = agree(I64["A"], idx_naive0)
    S4["fp64 B vs naive[no clamp]"] = agree(I64["B"], idx_naive0)
    S4["fp64 A vs naive[clamp]"] = agree(I64["A"], idx_naivec)
    for k in ["fp64 A vs naive[no clamp]", "fp64 B vs naive[no clamp]", "fp64 A vs naive[clamp]"]:
        print(f"  {k:30s} exact {S4[k]['exact_6of6']:.3f} overlap {S4[k]['mean_overlap']:.4f}")
    R["step4"] = S4

    pass_fp64 = S3["fp64: B vs A"]["max_rel"] < 1e-9 and S3["fp64: C vs A"]["max_rel"] < 1e-9
    R["fp64_paths_agree"] = pass_fp64

    # ---------------- step 6: bisection (fp64 honest, stock limits)
    print("\n== step 6: bisection inside the mixer (fp64, A vs B on decode positions)")
    S6 = bisect(HP, cfg, W, emb_rows)
    R["step6"] = S6

    # ---------------- step 5: precision attribution
    # Run on the clamp-consistent mixer (time_step_limit=(0,inf), NVIDIA reference semantics), where
    # fp64 B == A, so any remaining gap is precision. Also the TPU-analog with stock HF.
    if not args.no_attrib:
        print("\n== step 5: BF16 precision attribution (router agreement of recurrent path B vs fp64 chunked A)")
        R["step5"] = attribution(cfg, W, emb_rows, HP)

    # ---------------- verdict
    algo = (not pass_fp64) and S3["fp64_fix_limit0: B vs A"]["max_rel"] < 1e-9 \
        and S3["fp64_fix_limit0: C vs A"]["max_rel"] < 1e-9
    R["verdict"] = ("MISMATCH (algorithmic): chunked path clamps dt >= time_step_min, recurrent path does not"
                    if algo else ("PASS" if pass_fp64 else "MISMATCH (unexplained)"))
    print("\n" + "=" * 100)
    print(f"fp64 B vs A max_rel {S3['fp64: B vs A']['max_rel']:.2e}   C vs A {S3['fp64: C vs A']['max_rel']:.2e}   "
          f"(expected ~1e-12 if equivalent)")
    print(f"with mixer.time_step_limit=config.time_step_limit: B vs A {S3['fp64_fix_limit0: B vs A']['max_rel']:.2e}  "
          f"C vs A {S3['fp64_fix_limit0: C vs A']['max_rel']:.2e}")
    print(f"L1 router exact 6/6 B vs A: stock fp32 {S4['fp32']['B_vs_A_decode_only']['exact_6of6']:.3f}  "
          f"fixed fp32 {S4['fp32_fix_limit0']['B_vs_A_decode_only']['exact_6of6']:.3f}")
    print(f"VERDICT: {R['verdict']}")
    print("=" * 100)
    R["runtime_s"] = time.time() - t0
    json.dump(R, open(os.path.join(HERE, "results.json"), "w"), indent=1, default=str)
    return 0 if pass_fp64 else 1


# ----------------------------------------------------------------------------------------------
# step 6
# ----------------------------------------------------------------------------------------------
def bisect(mod, cfg, W, emb_rows):
    mixer, norm0, _, _ = build(mod, cfg, W, torch.float64)
    with torch.no_grad():
        x = norm0(emb_rows.double()[None])
    H, P = mixer.num_heads, mixer.head_dim
    hooks_out = {}

    def hook(name):
        def h(m, a, o):
            hooks_out.setdefault(name, []).append(o.detach().clone())
        return h

    hs = [mixer.in_proj.register_forward_hook(hook("in_proj (zxBCdt)")),
          mixer.norm.register_forward_hook(hook("gated RMSNorm out")),
          mixer.out_proj.register_forward_hook(hook("out_proj out"))]
    tr = Tracer(mod)

    def collect(fn):
        hooks_out.clear()
        tr.capture = []
        with torch.no_grad(), tr.active():
            fn()
        cap = tr.capture
        tr.capture = None
        st = {k: torch.cat(v, 1) for k, v in hooks_out.items()}
        conv, xs, dts_raw, dts_eff, Bs, Cs, ys = [], [], [], [], [], [], []
        for name, a, kw, out in cap:
            if name in ("causal_conv1d_fn", "causal_conv1d_update"):
                conv.append(out.transpose(1, 2)[:, -a[0].shape[-1]:] if name == "causal_conv1d_update" else out.transpose(1, 2))
            elif name == "mamba2_chunk_scan":
                hs_, dt, A, B, C = a[0], a[1], a[2], a[3], a[4]
                # modeling_nemotron_h.py mamba2_chunk_scan: dt + dt_bias; softplus; clamp(dt_limit)
                lim = kw["dt_limit"]
                dte = torch.clamp(F.softplus(dt + kw["dt_bias"]), min=lim[0], max=lim[1])
                xs.append(hs_.reshape(1, -1, H * P)); dts_raw.append(dt); dts_eff.append(dte)
                Bs.append(B.reshape(1, B.shape[1], -1)); Cs.append(C.reshape(1, C.shape[1], -1))
                ys.append((out[0] if isinstance(out, tuple) else out).reshape(1, -1, H * P))
            elif name == "mamba2_selective_state_update":
                hs_, dt, A, B, C = a[1], a[2], a[3], a[4], a[5]
                # modeling_nemotron_h.py mamba2_selective_state_update: dt + dt_bias; softplus; (no clamp)
                dte = F.softplus(dt + kw["dt_bias"])[:, :, 0][:, None]
                xs.append(hs_.reshape(1, 1, -1)); dts_raw.append(dt[:, :, 0][:, None]); dts_eff.append(dte)
                Bs.append(B.reshape(1, 1, -1)); Cs.append(C.reshape(1, 1, -1)); ys.append(out.reshape(1, 1, -1))
        st["conv1d+silu out"] = torch.cat(conv, 1)
        st["x (SSM input)"] = torch.cat(xs, 1)
        st["B"] = torch.cat(Bs, 1)
        st["C"] = torch.cat(Cs, 1)
        st["dt raw (pre-softplus)"] = torch.cat(dts_raw, 1)
        st["dt effective (softplus+bias+limit)"] = torch.cat(dts_eff, 1)
        st["SSM scan out y (incl. D skip)"] = torch.cat(ys, 1)
        return st

    a = collect(lambda: path_A(mixer, x))
    b = collect(lambda: path_B(mixer, cfg, x))
    for h in hs:
        h.remove()
    order = ["in_proj (zxBCdt)", "conv1d+silu out", "x (SSM input)", "B", "C", "dt raw (pre-softplus)",
             "dt effective (softplus+bias+limit)", "SSM scan out y (incl. D skip)", "gated RMSNorm out", "out_proj out"]
    rows = {}
    first = None
    for k in order:
        da, db = a[k][:, PREFILL:], b[k][:, PREFILL:]
        d = (da - db).abs()
        rel = float(d.max() / da.abs().max().clamp_min(1e-300))
        rows[k] = {"max_abs": float(d.max()), "max_rel_to_absmax": rel}
        if first is None and rel > 1e-9:
            first = k
        print(f"  {k:40s} max_abs {float(d.max()):.3e}   rel {rel:.2e}{'   <-- FIRST DIVERGENCE' if first == k else ''}")
    dte_a, dte_b = a["dt effective (softplus+bias+limit)"][:, PREFILL:], b["dt effective (softplus+bias+limit)"][:, PREFILL:]
    mism = (dte_a - dte_b).abs() > 1e-12
    rows["_dt_mismatch_detail"] = {
        "frac_(token,head)_dt_differs": float(mism.double().mean()),
        "A_dt_where_differs_unique": sorted({round(float(v), 6) for v in dte_a[mism].unique()[:5]}),
        "B_dt_where_differs_min": float(dte_b[mism].min()) if mism.any() else None,
        "all_differences_are_A=time_step_min_and_B<time_step_min": bool(
            mism.any() and torch.all(dte_a[mism] == cfg.time_step_min) and torch.all(dte_b[mism] < cfg.time_step_min)),
    }
    print(f"  dt detail: {rows['_dt_mismatch_detail']}")
    rows["_first_divergence"] = first
    return rows


# ----------------------------------------------------------------------------------------------
# step 5
# ----------------------------------------------------------------------------------------------
def attribution(cfg, W, emb_rows, HP):
    out = {}
    # fp64 references (chunked A)
    with torch.no_grad():
        refs = {}
        for fix in (None, "limit0"):
            m, n0, n1, r = build(HP, cfg, W, torch.float64)
            if fix:
                m.time_step_limit = tuple(cfg.time_step_limit)
            e = emb_rows.double()[None]
            refs[fix] = route(n1, r, e, m(n0(e)))

    def one(label, fix, *, dtype=torch.float32, round_x=False, round_inproj=False, round_conv=False,
            round_dbx=False, bf16_conv_state=False, round_y=False, path="B"):
        mod = STOCK
        mixer, n0, n1, router = build(mod, cfg, W, dtype)
        if fix:
            mixer.time_step_limit = tuple(cfg.time_step_limit)
        emb = emb_rows.to(dtype)[None]
        x = n0(emb)
        if round_x:
            x = bf16_round(x)
        hooks = []
        if round_inproj:
            hooks.append(mixer.in_proj.register_forward_hook(lambda m, a, o: bf16_round(o)))
        tr = Tracer(mod)
        if round_conv:
            tr.transform["causal_conv1d_fn"] = lambda o, a, k: bf16_round(o)
            tr.transform["causal_conv1d_update"] = lambda o, a, k: bf16_round(o)
        if round_y:
            tr.transform["mamba2_selective_state_update"] = lambda o, a, k: bf16_round(o)
            tr.transform["mamba2_chunk_scan"] = lambda o, a, k: (bf16_round(o[0]), o[1]) if isinstance(o, tuple) else bf16_round(o)

        def post(cache):
            if bf16_conv_state:
                cs = cache.layers[0].conv_states[0]
                cs.copy_(bf16_round(cs))

        ctx = swap(mod, "mamba2_selective_state_update", patched_selective_state_update(mod, round_dbx=True)) \
            if round_dbx else contextlib.nullcontext()
        with torch.no_grad(), ctx, tr.active():
            y = path_B(mixer, cfg, x, post_step=post) if path == "B" else path_A(mixer, x)
        for h in hooks:
            h.remove()
        idx = route(n1, router, emb, y)
        res = {"vs_fp64_A": agree(idx, refs[fix], PREFILL)}
        out[label] = res
        print(f"  {label:58s} exact {res['vs_fp64_A']['exact_6of6']:.3f}  overlap {res['vs_fp64_A']['mean_overlap']:.4f}")
        return res

    print("  -- clamp-consistent mixer (time_step_limit=(0,inf)), positions >= 64; reference = fp64 chunked")
    one("fixed | fp32 baseline (weights are bf16 in checkpoint)", "limit0")
    one("fixed | + weights in BF16  (no-op: checkpoint already bf16)", "limit0")
    one("fixed | + activations: mixer input x in BF16", "limit0", round_x=True)
    one("fixed | + activations: in_proj output in BF16", "limit0", round_inproj=True)
    one("fixed | + activations: conv1d+silu output in BF16", "limit0", round_conv=True)
    one("fixed | + dBx increment in BF16", "limit0", round_dbx=True)
    one("fixed | + conv state stored in BF16", "limit0", bf16_conv_state=True)
    one("fixed | + scan output y in BF16 (readout)", "limit0", round_y=True)
    one("fixed | all of the above", "limit0", round_x=True, round_inproj=True, round_conv=True, round_dbx=True,
        bf16_conv_state=True, round_y=True)
    one("fixed | full BF16 module (stock HF dtype handling), B", "limit0", dtype=torch.bfloat16)
    one("fixed | full BF16 module, chunked A", "limit0", dtype=torch.bfloat16, path="A")
    print("  -- stock HF mixer (chunked clamps dt>=0.001, recurrent does not) = TPU analog")
    one("stock | fp32, B", None)
    one("stock | full BF16 module, B (TPU decode analog)", None, dtype=torch.bfloat16)
    one("stock | full BF16 module, chunked A (TPU chunked-BF16 analog)", None, dtype=torch.bfloat16, path="A")
    return out


if __name__ == "__main__":
    sys.exit(main())
