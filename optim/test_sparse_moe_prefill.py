"""Unit test: verify sparse MoE prefill (torch._grouped_mm) and updated Pallas decode (kernel_tp)
with unified [E, H, I] / [E, I, H] weight layout match dense/eager references in FP32 and BF16 on TPU.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_test_sparse_gmm_{int(time.time())}"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
import torch_tpu  # noqa: F401

from pallas_moe_decode import get_pallas_moe_tp_decode_op


def dense_reference(
    x: torch.Tensor,
    up_w: torch.Tensor,   # [E, H, I]
    down_w: torch.Tensor, # [E, I, H]
    top_k_idx: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    T = x.shape[0]
    E = up_w.shape[0]
    router_w = torch.zeros((T, E), dtype=torch.float32, device=x.device).scatter_add(
        1, top_k_idx.to(torch.long), top_k_weights.to(torch.float32)
    )
    h = F.relu(torch.einsum("ch,ehi->cei", x, up_w))
    h = h * h
    hw_f32 = h.to(torch.float32) * router_w.unsqueeze(-1)
    return torch.einsum("cei,eih->ch", hw_f32, down_w.to(torch.float32))


def sparse_grouped_mm(
    x: torch.Tensor,
    up_w: torch.Tensor,   # [E, H, I]
    down_w: torch.Tensor, # [E, I, H]
    top_k_idx: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    n, h_dim = x.shape
    e = up_w.shape[0]
    k = top_k_idx.shape[1]
    m = n * k
    flat_experts = top_k_idx.reshape(m).to(torch.int32)
    sort_order = torch.argsort(flat_experts)
    sorted_experts = flat_experts.index_select(0, sort_order)
    counts = torch.zeros(e, dtype=torch.int32, device=x.device).scatter_add(
        0, sorted_experts.to(torch.long), torch.ones_like(sorted_experts)
    )
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    x_sorted = x.index_select(0, torch.div(sort_order, k, rounding_mode="floor"))
    h = torch._grouped_mm(x_sorted, up_w, offs=offs, out_dtype=x.dtype)
    h = F.relu(h)
    h = h * h
    y_sorted = torch._grouped_mm(h, down_w, offs=offs, out_dtype=x.dtype)
    inv_order = torch.argsort(sort_order)
    y_unsorted = y_sorted.index_select(0, inv_order).view(n, k, h_dim).to(torch.float32)
    return (y_unsorted * top_k_weights.to(torch.float32).unsqueeze(-1)).sum(dim=1)


def run_prefill_test(dtype: torch.dtype, T: int, E: int = 128, I: int = 512, H: int = 2688, K: int = 6) -> None:
    device = torch.device("tpu")
    c_sparse = torch.compile(sparse_grouped_mm, backend="tpu", dynamic=False, fullgraph=True)

    torch.manual_seed(42 + T)
    x = (torch.randn(T, H, dtype=torch.float32) * 0.2).to(dtype).to(device)
    up_w = (torch.randn(E, H, I, dtype=torch.float32) * 0.02).to(dtype).to(device)
    down_w = (torch.randn(E, I, H, dtype=torch.float32) * 0.02).to(dtype).to(device)
    scores = torch.randn(T, E, dtype=torch.float32)
    top_k_idx = scores.topk(K, dim=-1).indices.to(torch.int32).to(device)
    top_k_weights = torch.softmax(torch.randn(T, K, dtype=torch.float32), dim=-1).to(device)

    with torch.inference_mode():
        if dtype == torch.float32:
            with torch.tpu.precision(torch.tpu.Precision.HIGHEST):
                y_ref = dense_reference(x, up_w, down_w, top_k_idx, top_k_weights)
                y_gmm = sparse_grouped_mm(x, up_w, down_w, top_k_idx, top_k_weights)
                torch.accelerator.synchronize()
            gmm_ms = 0.0
        else:
            y_ref = dense_reference(x, up_w, down_w, top_k_idx, top_k_weights)
            y_gmm = c_sparse(x, up_w, down_w, top_k_idx, top_k_weights)
            torch.accelerator.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                y_gmm = c_sparse(x, up_w, down_w, top_k_idx, top_k_weights)
            torch.accelerator.synchronize()
            gmm_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    diff = (y_ref.float() - y_gmm.float()).abs()
    max_abs = float(diff.max().item())
    scale = max(1e-6, float(y_ref.float().abs().max().item()))
    rel = max_abs / scale
    print(
        f"[prefill dtype={str(dtype).split('.')[-1]:8s} T={T:4d}] max_abs={max_abs:.3e} (rel={rel:.3e}, scale={scale:.3f}), "
        f"gmm_ms={gmm_ms:.3f} ms/layer",
        flush=True,
    )
    if dtype == torch.float32:
        assert rel < 1e-4, f"FP32 rel diff too high: {rel}"
    else:
        assert rel < 5e-2, f"BF16 rel diff too high: {rel}"


def run_decode_pallas_test(E: int = 128, I: int = 512, H: int = 2688, K: int = 6) -> None:
    device = torch.device("tpu")
    op = get_pallas_moe_tp_decode_op()
    c_op = torch.compile(op, backend="tpu", dynamic=False, fullgraph=True)

    torch.manual_seed(99)
    x = (torch.randn(1, H, dtype=torch.float32) * 0.2).to(torch.bfloat16).to(device)
    up_w = (torch.randn(E, H, I, dtype=torch.float32) * 0.02).to(torch.bfloat16).to(device)
    down_w = (torch.randn(E, I, H, dtype=torch.float32) * 0.02).to(torch.bfloat16).to(device)
    idx = torch.tensor([99, 12, 124, 3, 67, 45], dtype=torch.int32, device=device)
    w = torch.tensor([0.28, 0.22, 0.17, 0.14, 0.11, 0.08], dtype=torch.float32, device=device)

    with torch.inference_mode():
        up_sel = up_w.index_select(0, idx.to(torch.long))
        down_sel = down_w.index_select(0, idx.to(torch.long))
        h = F.relu(torch.einsum("h,khi->ki", x[0], up_sel))
        h = h * h
        out_k = torch.einsum("ki,kih->kh", h.float(), down_sel.float())
        y_ref = torch.einsum("kh,k->h", out_k, w).unsqueeze(0)

        y_pal = c_op(x, up_w, down_w, idx, w)
        torch.accelerator.synchronize()

    diff = float((y_ref.float() - y_pal.float()).abs().max().item())
    scale = max(1e-6, float(y_ref.float().abs().max().item()))
    print(f"[decode Pallas k02/iter5 unified layout] max_abs={diff:.3e} (rel={diff/scale:.3e})", flush=True)
    assert diff / scale < 5e-2, f"Decode Pallas rel diff too high: {diff/scale}"


if __name__ == "__main__":
    run_prefill_test(torch.float32, T=256)
    run_prefill_test(torch.bfloat16, T=256)
    run_prefill_test(torch.bfloat16, T=2048)
    run_decode_pallas_test()
    print("ALL_SPARSE_MOE_PREFILL_TESTS_PASSED", flush=True)
