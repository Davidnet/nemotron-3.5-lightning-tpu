#!/usr/bin/env python3
"""Minimal standalone repro: NemotronH Mamba-2 mixer, chunked vs recurrent paths disagree (HF transformers).

Random weights, tiny dims, float64, CPU, no downloads. The only non-default choice is a dt_bias
that makes softplus(dt + dt_bias) fall below config.time_step_min (0.001) for some heads, which is
the case in released checkpoints (e.g. NVIDIA-Nemotron-3.5-Lightning-30B-A3B layer 0 has
dt_bias down to -9.7, softplus = 6e-5). With the default init (dt_bias = 1) the bug is invisible.

    python repro_minimal.py
"""

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer

torch.manual_seed(0)
torch.set_num_threads(1)
cfg = NemotronHConfig(
    hidden_size=64, mamba_num_heads=8, mamba_head_dim=16, n_groups=2, ssm_state_size=16, conv_kernel=4,
    chunk_size=16, layers_block_type=["mamba"], num_hidden_layers=1, vocab_size=32,
)
mixer = NemotronHMamba2Mixer(cfg, layer_idx=0).double().eval()
with torch.no_grad():
    for p in (mixer.in_proj.weight, mixer.out_proj.weight, mixer.conv1d.weight):
        p.normal_(0, 0.2)
    mixer.dt_bias.copy_(torch.linspace(-10.0, 2.0, cfg.mamba_num_heads, dtype=torch.float64))  # some heads < 0.001
print("config.time_step_limit =", cfg.time_step_limit, "| mixer.time_step_limit =", mixer.time_step_limit)

T, P = 48, 8
x = torch.randn(1, T, cfg.hidden_size, dtype=torch.float64)


def run(m):
    with torch.no_grad():
        y_chunked = m(x)  # use_cache=False path: mamba2_chunk_scan
        cache = DynamicCache(config=cfg)
        y_rec = [m(x[:, :P], cache=cache)]  # prefill (chunked) ...
        for t in range(P, T):  # ... then decode: mamba2_selective_state_update
            y_rec.append(m(x[:, t : t + 1], cache=cache))
        y_rec = torch.cat(y_rec, 1)
    d = (y_rec - y_chunked)[0, P:]
    return float(d.norm(dim=-1).max() / y_chunked[0, P:].norm(dim=-1).min())


print(f"stock:                       max rel diff decode vs chunked = {run(mixer):.3e}")
mixer.time_step_limit = tuple(cfg.time_step_limit)  # (0.0, inf), as in NVIDIA's reference implementation
print(f"time_step_limit=(0.0, inf):  max rel diff decode vs chunked = {run(mixer):.3e}")
