"""FP32 CPU unit test: verify segmented prefill (2048-token segments) matches legacy HF prefill
on final conv_state, ssm_state, KV cache, and last-token logits for ISL = 128, 2048, 2049, 5000.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoConfig
import transformers.models.nemotron_h.modeling_nemotron_h as nh

from nemotron_fast_decode import (
    NemotronFastDecoder,
    apply_nemotron_h_dt_limit_fix,
)


def _build_small_hybrid_model() -> nh.NemotronHForCausalLM:
    try:
        base_cfg = AutoConfig.from_pretrained(
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", local_files_only=True
        )
        time_step_limit = list(base_cfg.time_step_limit)
    except Exception:
        time_step_limit = [0.0, float("inf")]
    # Keep real Nemotron-3.5-Lightning chunk_size=128, conv_kernel=4, time_step_limit=(0.0, inf),
    # and hybrid Mamba + Attention + MoE stack, with compact widths for fast FP32 CPU testing up to ISL=5000.
    cfg = nh.NemotronHConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=32,
        moe_latent_size=None,
        n_routed_experts=8,
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=4,
        mamba_head_dim=16,
        ssm_state_size=16,
        n_groups=2,
        conv_kernel=4,
        chunk_size=128,
        time_step_limit=time_step_limit,
        layer_types=["mamba", "attention", "moe", "mamba", "attention", "moe"],
        num_hidden_layers=6,
    )

    torch.manual_seed(7)
    model = nh.NemotronHForCausalLM(cfg).float().eval()
    apply_nemotron_h_dt_limit_fix(model)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "A_log" in name:
                p.copy_(torch.randn_like(p) * 0.5)
            elif "dt_bias" in name:
                p.copy_(torch.randn_like(p) * 0.2)
            elif "norm" in name:
                p.copy_(1.0 + torch.randn_like(p) * 0.1)
            else:
                p.copy_(torch.randn_like(p) * 0.05)
    return model


def test_segmented_prefill_fp32() -> None:
    model = _build_small_hybrid_model()
    decoder = NemotronFastDecoder(
        model,
        max_cache_len=6144,
        compile_decode=False,
        compile_prefill=False,
        prefill_segment_size=2048,
        segmented_prefill=True,
    )

    test_isls = [128, 2048, 2049, 5000]
    with torch.inference_mode():
        for isl in test_isls:
            torch.manual_seed(1000 + isl)
            input_ids = torch.randint(1, model.config.vocab_size, (1, isl), dtype=torch.long)

            logits_leg, seq_leg = decoder.prefill_legacy(input_ids)
            assert seq_leg == isl
            k_leg = [k[:, :, :isl, :].clone() for k in decoder.k_caches]
            v_leg = [v[:, :, :isl, :].clone() for v in decoder.v_caches]
            conv_leg = [c.clone() for c in decoder.conv_states]
            ssm_leg = [s.clone() for s in decoder.ssm_states]

            logits_seg, seq_seg = decoder.prefill_segmented(input_ids)
            assert seq_seg == isl
            k_seg = [k[:, :, :isl, :].clone() for k in decoder.k_caches]
            v_seg = [v[:, :, :isl, :].clone() for v in decoder.v_caches]
            conv_seg = [c.clone() for c in decoder.conv_states]
            ssm_seg = [s.clone() for s in decoder.ssm_states]

            logits_diff = float((logits_leg - logits_seg).abs().max().item())
            logits_scale = max(1.0, float(logits_leg.abs().max().item()))
            k_diff = max(float((a - b).abs().max().item()) for a, b in zip(k_leg, k_seg))
            v_diff = max(float((a - b).abs().max().item()) for a, b in zip(v_leg, v_seg))
            conv_diff = max(float((a - b).abs().max().item()) for a, b in zip(conv_leg, conv_seg))
            ssm_diff = max(float((a - b).abs().max().item()) for a, b in zip(ssm_leg, ssm_seg))

            print(
                f"[ISL={isl:4d}] max_abs_diff: logits={logits_diff:.3e} (rel={logits_diff/logits_scale:.2e}), "
                f"K={k_diff:.3e}, V={v_diff:.3e}, conv={conv_diff:.3e}, ssm={ssm_diff:.3e}",
                flush=True,
            )
            assert logits_diff < 1e-4, f"ISL={isl} logits diff too high: {logits_diff}"
            assert k_diff < 1e-4, f"ISL={isl} K cache diff too high: {k_diff}"
            assert v_diff < 1e-4, f"ISL={isl} V cache diff too high: {v_diff}"
            assert conv_diff < 1e-4, f"ISL={isl} conv_state diff too high: {conv_diff}"
            assert ssm_diff < 1e-4, f"ISL={isl} ssm_state diff too high: {ssm_diff}"

    print("ALL_SEGMENTED_PREFILL_FP32_TESTS_PASSED", flush=True)


if __name__ == "__main__":
    test_segmented_prefill_fp32()
