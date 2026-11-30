"""FP32 CPU unit test: verify TP=4 sharded Mamba-2 and Attention mixers match unsharded HF mixers."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoConfig
import transformers.models.nemotron_h.modeling_nemotron_h as nh

from nemotron_fast_decode import shard_attention_tp, shard_mamba2_mixer_tp


def _load_nemotron_config() -> nh.NemotronHConfig:
    try:
        return AutoConfig.from_pretrained(
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", local_files_only=True
        )
    except Exception:
        # Offline fallback with exact Nemotron-3.5-Lightning-30B-A3B architecture dimensions
        return nh.NemotronHConfig(
            vocab_size=131072,
            hidden_size=2688,
            intermediate_size=1856,
            moe_intermediate_size=1856,
            moe_shared_expert_intermediate_size=3712,
            n_routed_experts=128,
            num_experts_per_tok=6,
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
            mamba_num_heads=64,
            mamba_head_dim=64,
            ssm_state_size=128,
            n_groups=8,
            conv_kernel=4,
            chunk_size=128,
            time_step_limit=(0.0, float("inf")),
            layers_block_type=["mamba", "attention"],
            num_hidden_layers=2,
        )


def test_mamba2_tp4_fp32() -> None:
    torch.manual_seed(42)
    cfg = _load_nemotron_config()
    mixer_ref = nh.NemotronHMamba2Mixer(cfg, layer_idx=0).float().eval()
    mixer_ref.time_step_limit = tuple(float(v) for v in cfg.time_step_limit)
    # Randomize non-trivial parameters (init leaves norm.weight=1, D=1, etc.)
    with torch.no_grad():
        for p in mixer_ref.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
        mixer_ref.A_log.copy_(torch.randn_like(mixer_ref.A_log) * 0.5)

    shards = []
    for r in range(4):
        m = copy.deepcopy(mixer_ref)
        shard_mamba2_mixer_tp(m, rank=r, world_size=4)
        shards.append(m)

    x_prefill = torch.randn(1, 17, cfg.hidden_size, dtype=torch.float32)
    x_decode = torch.randn(1, 1, cfg.hidden_size, dtype=torch.float32)
    with torch.inference_mode():
        # 1. Chunked prefill (use_cache=False)
        y_ref = mixer_ref(x_prefill)
        y_tp = sum(m(x_prefill) for m in shards)
        diff_prefill = float((y_ref - y_tp).abs().max().item())

        # 2. Prefill + 1 decode step with cache
        cache_ref = nh.DynamicCache(config=cfg)
        y_ref_p = mixer_ref(x_prefill, cache_params=cache_ref, cache_position=torch.arange(17))
        y_ref_d = mixer_ref(x_decode, cache_params=cache_ref, cache_position=torch.tensor([17]))

        y_tp_p_list, y_tp_d_list = [], []
        for m in shards:
            c = nh.DynamicCache(config=cfg)
            y_tp_p_list.append(m(x_prefill, cache_params=c, cache_position=torch.arange(17)))
            y_tp_d_list.append(m(x_decode, cache_params=c, cache_position=torch.tensor([17])))
        diff_cached_p = float((y_ref_p - sum(y_tp_p_list)).abs().max().item())
        diff_cached_d = float((y_ref_d - sum(y_tp_d_list)).abs().max().item())

    print(
        f"[PASS?] Mamba-2 TP=4 FP32 max_abs_diff: chunked={diff_prefill:.3e}, "
        f"cached_prefill={diff_cached_p:.3e}, cached_decode={diff_cached_d:.3e}",
        flush=True,
    )
    assert diff_prefill < 1e-5, f"Mamba chunked diff too high: {diff_prefill}"
    assert diff_cached_p < 1e-5, f"Mamba cached prefill diff too high: {diff_cached_p}"
    assert diff_cached_d < 1e-5, f"Mamba cached decode diff too high: {diff_cached_d}"


def test_attention_tp4_fp32() -> None:
    torch.manual_seed(123)
    cfg = _load_nemotron_config()
    attn_idx = next(i for i, t in enumerate(cfg.layer_types) if t == "full_attention")
    attn_ref = nh.NemotronHAttention(cfg, layer_idx=attn_idx).float().eval()
    with torch.no_grad():
        for p in attn_ref.parameters():
            p.copy_(torch.randn_like(p) * 0.05)

    shards = []
    for r in range(4):
        m = copy.deepcopy(attn_ref)
        shard_attention_tp(m, rank=r, world_size=4)
        assert m.q_proj.out_features == 8 * cfg.head_dim
        assert m.k_proj.out_features == 1 * cfg.head_dim
        assert m.v_proj.out_features == 1 * cfg.head_dim
        assert m.o_proj.in_features == 8 * cfg.head_dim
        shards.append(m)

    x_prefill = torch.randn(1, 17, cfg.hidden_size, dtype=torch.float32)
    x_decode = torch.randn(1, 1, cfg.hidden_size, dtype=torch.float32)
    with torch.inference_mode():
        y_ref, _ = attn_ref(x_prefill)
        y_tp = sum(m(x_prefill)[0] for m in shards)
        diff_prefill = float((y_ref - y_tp).abs().max().item())

        cache_ref = nh.DynamicCache(config=cfg)
        y_ref_p, _ = attn_ref(x_prefill, cache=cache_ref)
        y_ref_d, _ = attn_ref(x_decode, cache=cache_ref)

        y_tp_p_list, y_tp_d_list = [], []
        for m in shards:
            c = nh.DynamicCache(config=cfg)
            y_tp_p_list.append(m(x_prefill, cache=c)[0])
            y_tp_d_list.append(m(x_decode, cache=c)[0])
        diff_cached_p = float((y_ref_p - sum(y_tp_p_list)).abs().max().item())
        diff_cached_d = float((y_ref_d - sum(y_tp_d_list)).abs().max().item())

    scale = float(y_ref.abs().max().item())
    print(
        f"[PASS] Attention TP=4 FP32 max_abs_diff: prefill={diff_prefill:.3e} (rel={diff_prefill/scale:.2e}), "
        f"cached_prefill={diff_cached_p:.3e}, cached_decode={diff_cached_d:.3e}",
        flush=True,
    )
    assert diff_prefill / scale < 1e-5, f"Attn prefill rel diff too high: {diff_prefill/scale}"
    assert diff_cached_p / scale < 1e-5, f"Attn cached prefill rel diff too high: {diff_cached_p/scale}"
    assert diff_cached_d / scale < 1e-5, f"Attn cached decode rel diff too high: {diff_cached_d/scale}"


if __name__ == "__main__":
    test_mamba2_tp4_fp32()
    test_attention_tp4_fp32()
    print("ALL_DENSE_TP4_UNIT_TESTS_PASSED", flush=True)
