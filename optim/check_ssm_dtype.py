"""Runtime check of Mamba-2 SSM state dtypes in the fast path and in HF eager (Control B).

Reports: dtype of the state stored after prefill and after one recurrent decode step for both paths,
plus, for HF, the dtypes seen inside mamba2_selective_state_update / mamba2_chunk_scan at runtime
(state in/out, hidden_states, C, D, readout output) and which implementation was called.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os

os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401
import transformers
import transformers.models.nemotron_h.modeling_nemotron_h as nh
from transformers import AutoModelForCausalLM, AutoTokenizer

from nemotron_fast_decode import (
    NemotronFastDecoder,
    set_pallas_moe_decode_enabled,
    shard_nemotron_h_experts_fast,
)

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", default="ssm_dtype_check.json")
    args = parser.parse_args()

    dist.init_process_group(backend="tpu_dist")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = torch.device("tpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    shard_nemotron_h_experts_fast(model, rank, world_size, moe_mode="tp")
    model.to(device)
    decoder = NemotronFastDecoder(model, max_cache_len=2048, compile_decode=True, use_spmd_safe=True, fullgraph=True)

    mamba_layers = [i for i, b in enumerate(model.model.layers) if b.block_type == "linear_attention"]
    l0 = mamba_layers[0]
    ids = tokenizer("Explain how hybrid Mamba-2 and MoE architectures work on TPUs. " * 8)["input_ids"][:96]
    inp = torch.tensor([ids], dtype=torch.long, device=device)

    seen: dict[str, object] = {}
    orig_ssu = nh.mamba2_selective_state_update
    orig_scan = nh.mamba2_chunk_scan

    def spy_ssu(state, hidden_states, dt, A, B, C, D=None, *a, **k):
        rec = seen.setdefault("hf_selective_state_update", {})
        if not rec:
            rec.update(state_in=str(state.dtype), hidden_states=str(hidden_states.dtype), dt=str(dt.dtype),
                       A=str(A.dtype), B=str(B.dtype), C=str(C.dtype), D=str(D.dtype) if D is not None else None)
        out = orig_ssu(state, hidden_states, dt, A, B, C, D, *a, **k)
        if "state_after" not in rec:
            rec.update(state_after=str(state.dtype), readout_out=str(out.dtype))
        return out

    def spy_scan(*a, **k):
        res = orig_scan(*a, **k)
        if "hf_chunk_scan" not in seen and isinstance(res, tuple):
            seen["hf_chunk_scan"] = {"scan_output": str(res[0].dtype), "final_state": str(res[1].dtype)}
        return res

    nh.mamba2_selective_state_update = spy_ssu
    nh.mamba2_chunk_scan = spy_scan
    accepts_cache_pos = "cache_position" in inspect.signature(model.forward).parameters

    result: dict[str, object] = {
        "transformers_version": transformers.__version__,
        "hf_selective_state_update_impl": f"{getattr(orig_ssu, '__module__', '?')}.{getattr(orig_ssu, '__qualname__', repr(orig_ssu))}",
        "hf_chunk_scan_impl": f"{getattr(orig_scan, '__module__', '?')}.{getattr(orig_scan, '__qualname__', repr(orig_scan))}",
        "mamba_layer_checked": l0,
        "fast_ssm_readout_fp32_flag": decoder.ssm_readout_fp32,
    }

    # Control B: HF eager, use_cache=True
    set_pallas_moe_decode_enabled(model, False)
    try:
        with torch.inference_mode():
            out = model(input_ids=inp, use_cache=True)
            cache = out.past_key_values if hasattr(out, "past_key_values") else out.cache
            rs = cache.get_recurrent_state(l0, state_idx=0)
            cs = cache.get_conv_state(l0, state_idx=0)
            result["control_b_after_prefill"] = {"ssm_state": str(rs.dtype), "ssm_shape": list(rs.shape), "conv_state": str(cs.dtype)}
            nxt = out.logits[:, -1:, :].argmax(-1)
            kw = {"input_ids": nxt, "past_key_values": cache, "use_cache": True}
            if accepts_cache_pos:
                kw["cache_position"] = torch.tensor([inp.shape[1]], dtype=torch.long, device=device)
            out2 = model(**kw)
            cache2 = out2.past_key_values if hasattr(out2, "past_key_values") else out2.cache
            result["control_b_after_1_decode_step"] = {"ssm_state": str(cache2.get_recurrent_state(l0, state_idx=0).dtype)}
            torch.accelerator.synchronize()
    finally:
        set_pallas_moe_decode_enabled(model, True)
        nh.mamba2_selective_state_update = orig_ssu
        nh.mamba2_chunk_scan = orig_scan
    result["hf_runtime_dtypes"] = seen

    # Fast path
    with torch.inference_mode():
        with torch.tpu.precision(torch.tpu.Precision.HIGHEST):
            first_logits, seq_len = decoder.prefill(inp)
        result["fast_after_prefill"] = {
            "ssm_state": str(decoder.ssm_states[0].dtype),
            "ssm_shape": list(decoder.ssm_states[0].shape),
            "conv_state": str(decoder.conv_states[0].dtype),
        }
        states = (*decoder.k_caches, *decoder.v_caches, *decoder.conv_states, *decoder.ssm_states)
        cache_pos = torch.tensor([seq_len], dtype=torch.long, device=device)
        tok = first_logits[:, -1, :].argmax(-1, keepdim=True)
        step = decoder._step_logits(tok, cache_pos, *states)
        na, nm = decoder.num_attn_layers, decoder.num_mamba_layers
        new_states = step[2:]
        result["fast_after_1_decode_step"] = {
            "ssm_state": str(new_states[2 * na + nm].dtype),
            "conv_state": str(new_states[2 * na].dtype),
        }
        torch.accelerator.synchronize()

    if rank == 0:
        print("=== SSM_DTYPE_JSON ===\n" + json.dumps(result, indent=2), flush=True)
        with open(args.output_json, "w") as f:
            json.dump(result, f, indent=2)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
