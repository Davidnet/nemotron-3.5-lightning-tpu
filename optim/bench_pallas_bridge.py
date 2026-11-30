"""Isolate single-layer latency of pallas::nemotron_sparse_moe_decode via torch.tpu.pallas.jax_op."""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F
import torch_tpu  # noqa: F401
from pallas_moe_decode import get_pallas_moe_decode_op

device = torch.device("tpu")
torch.manual_seed(42)

E, I, H, K = 32, 1856, 2688, 6
x = torch.randn(1, H, dtype=torch.bfloat16, device=device)
up = (torch.randn(E, I, H, dtype=torch.bfloat16) * 0.02).to(device)
down = (torch.randn(E, H, I, dtype=torch.bfloat16) * 0.02).to(device)
idx = torch.tensor([3, 17, 0, 0, 0, 0], dtype=torch.int32, device=device)
w_2 = torch.tensor([0.62, 0.48, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
w_0 = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)

op = get_pallas_moe_decode_op()


def run_pallas(x, idx, w):
    return op(x, up, down, idx, w)


def run_dense32(x, idx, w):
    rw = torch.zeros((E,), dtype=w.dtype, device=x.device).scatter_add(0, idx.to(torch.long), w)
    h = F.relu(torch.einsum("h,eih->ei", x[0], up)).pow(2)
    out = torch.einsum("ei,ehi->eh", h, down)
    return torch.einsum("eh,e->h", out.float(), rw).unsqueeze(0)


cp = torch.compile(run_pallas, backend="tpu", dynamic=False, fullgraph=True)
cd = torch.compile(run_dense32, backend="tpu", dynamic=False, fullgraph=True)

with torch.inference_mode(), torch.tpu.precision(torch.tpu.Precision.HIGHEST):
    for label, fn, w in [
        ("dense32 (2-active)", cd, w_2),
        ("pallas_jax_op (2-active)", cp, w_2),
        ("pallas_jax_op (0-active)", cp, w_0),
    ]:
        for _ in range(10):
            out = fn(x, idx, w)
        torch.accelerator.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            out = fn(x, idx, w)
        torch.accelerator.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / 100
        print(f"{label:28s}: {us:8.1f} us/layer ({us*23/1000:6.2f} ms x23)", flush=True)

    ref = cd(x, idx, w_2)
    got = cp(x, idx, w_2)
    torch.accelerator.synchronize()
    print(f"max_abs_err vs dense32: {(ref - got).abs().max().item():.6f}", flush=True)
