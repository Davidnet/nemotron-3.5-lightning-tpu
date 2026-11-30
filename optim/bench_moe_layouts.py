"""Microbenchmark MoE decode gather/matmul layouts on TPU v6e under torch.compile(backend='tpu')."""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F
import torch_tpu  # noqa: F401

device = torch.device("tpu")
torch.manual_seed(42)

E, I, H, K = 32, 1856, 2688, 6
x = torch.randn(1, H, dtype=torch.bfloat16, device=device)
up = (torch.randn(E, I, H, dtype=torch.bfloat16) * 0.02).to(device)
down = (torch.randn(E, H, I, dtype=torch.bfloat16) * 0.02).to(device)
idx = torch.tensor([3, 17, 0, 0, 0, 0], dtype=torch.long, device=device)
w = torch.tensor([0.62, 0.48, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)

# Pre-transformed weight layouts
up_t = up.transpose(1, 2).contiguous()       # [32, H, I]
down_t = down.transpose(1, 2).contiguous()   # [32, I, H]
up_2d = up.reshape(E, I * H).contiguous()
down_2d = down.reshape(E, H * I).contiguous()
# Split along H into 2 chunks <= 1408? Or [E, I, 2, H//2]?
up_split = up.reshape(E, I, 2, H // 2).contiguous()
down_split = down.reshape(E, 2, H // 2, I).contiguous()

# Reference output
with torch.inference_mode(), torch.tpu.precision(torch.tpu.Precision.HIGHEST):
    w_up_ref = torch.index_select(up, 0, idx)
    h_ref = F.relu(torch.einsum("h,kih->ki", x[0], w_up_ref)).pow(2)
    w_down_ref = torch.index_select(down, 0, idx)
    out_ref = (torch.einsum("ki,khi->kh", h_ref, w_down_ref).float() * w.unsqueeze(-1)).sum(0, keepdim=True)
    torch.accelerator.synchronize()


def bench(name, fn, n_warmup=5, n_iters=50):
    try:
        cfn = torch.compile(fn, backend="tpu", dynamic=False, fullgraph=True)
        with torch.inference_mode(), torch.tpu.precision(torch.tpu.Precision.HIGHEST):
            for _ in range(n_warmup):
                out = cfn(x, idx, w)
            torch.accelerator.synchronize()
            max_err = (out - out_ref).abs().max().item()
            t0 = time.perf_counter()
            for _ in range(n_iters):
                out = cfn(x, idx, w)
            torch.accelerator.synchronize()
            us = (time.perf_counter() - t0) * 1e6 / n_iters
        print(f"{name:32s}: {us:8.1f} us/layer  ({us*23/1000:6.2f} ms/tok x23)  max_err={max_err:.5f}", flush=True)
    except Exception as e:
        print(f"{name:32s}: FAILED ({type(e).__name__}: {str(e)[:120]})", flush=True)


# A: Current index_select on [32, I, H]
def var_a(x, idx, w):
    wu = torch.index_select(up, 0, idx)
    h = F.relu(torch.einsum("h,kih->ki", x[0], wu)).pow(2)
    wd = torch.index_select(down, 0, idx)
    o = torch.einsum("ki,khi->kh", h, wd)
    return (o.float() * w.unsqueeze(-1)).sum(0, keepdim=True)


# B: Pre-transposed [32, H, I] / [32, I, H]
def var_b(x, idx, w):
    wu = torch.index_select(up_t, 0, idx)
    h = F.relu(torch.einsum("h,khi->ki", x[0], wu)).pow(2)
    wd = torch.index_select(down_t, 0, idx)
    o = torch.einsum("ki,kih->kh", h, wd)
    return (o.float() * w.unsqueeze(-1)).sum(0, keepdim=True)


# C: 2D F.embedding on [32, I*H]
def var_c(x, idx, w):
    wu = F.embedding(idx, up_2d).view(K, I, H)
    h = F.relu(torch.einsum("h,kih->ki", x[0], wu)).pow(2)
    wd = F.embedding(idx, down_2d).view(K, H, I)
    o = torch.einsum("ki,khi->kh", h, wd)
    return (o.float() * w.unsqueeze(-1)).sum(0, keepdim=True)


# D: Dense 32-expert einsum (zero gather!)
def var_d_dense(x, idx, w):
    rw = torch.zeros(E, dtype=w.dtype, device=w.device)
    rw = rw.scatter_add(0, idx, w)
    h = F.relu(torch.einsum("h,eih->ei", x[0], up)).pow(2)
    o = torch.einsum("ei,ehi->eh", h, down)
    return torch.einsum("eh,e->h", o.float(), rw).unsqueeze(0)


# E: Split H into (2, 1344) so inner dim < 1408!
def var_e_split(x, idx, w):
    wu = torch.index_select(up_split, 0, idx).reshape(K, I, H)
    h = F.relu(torch.einsum("h,kih->ki", x[0], wu)).pow(2)
    wd = torch.index_select(down_split, 0, idx).reshape(K, H, I)
    o = torch.einsum("ki,khi->kh", h, wd)
    return (o.float() * w.unsqueeze(-1)).sum(0, keepdim=True)


# F: Loop of 6 unrolled scalar gathers + matmuls (no [6, I, H] materialization!)
def var_f_unrolled(x, idx, w):
    acc = torch.zeros(H, dtype=torch.float32, device=x.device)
    x0 = x[0]
    for k in range(K):
        ek = idx[k]
        h = F.relu(torch.matmul(up[ek], x0)).pow(2)
        o = torch.matmul(down[ek], h)
        acc = acc + o.float() * w[k]
    return acc.unsqueeze(0)


# G: Unrolled loop with pre-transposed up_t [32, H, I] and down_t [32, I, H]
def var_g_unrolled_t(x, idx, w):
    acc = torch.zeros(H, dtype=torch.float32, device=x.device)
    x0 = x[0]
    for k in range(K):
        ek = idx[k]
        h = F.relu(torch.matmul(x0, up_t[ek])).pow(2)
        o = torch.matmul(h, down_t[ek])
        acc = acc + o.float() * w[k]
    return acc.unsqueeze(0)


# H: Check torch._grouped_mm availability
print("has _grouped_mm:", hasattr(torch, "_grouped_mm"), flush=True)
print("has ops.tpu:", hasattr(torch.ops, "tpu"), dir(torch.ops.tpu) if hasattr(torch.ops, "tpu") else [], flush=True)

bench("A_index_select_3d", var_a)
bench("B_pretransposed_3d", var_b)
bench("C_2d_embedding", var_c)
bench("D_dense_32_einsum", var_d_dense)
bench("E_split_dim_1344", var_e_split)
bench("F_unrolled_6_matmul", var_f_unrolled)
bench("G_unrolled_6_matmul_T", var_g_unrolled_t)
