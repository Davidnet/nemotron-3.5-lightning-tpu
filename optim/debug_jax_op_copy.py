"""Diagnose the 565 us/layer copy at the torch.tpu.pallas.jax_op boundary."""

from __future__ import annotations

import time
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import torch
import torch_tpu  # noqa: F401

device = torch.device("tpu")
E, I, H, K = 32, 1856, 2688, 6
x = torch.randn(1, H, dtype=torch.bfloat16, device=device)
up = (torch.randn(E, I, H, dtype=torch.bfloat16) * 0.02).to(device)
down = (torch.randn(E, H, I, dtype=torch.bfloat16) * 0.02).to(device)


def noop_jax(x: jax.Array, up: jax.Array, down: jax.Array) -> jax.Array:
    return jnp.zeros((1, H), dtype=jnp.float32)


def min_kernel(x_ref, up_ref, down_ref, out_ref):
    out_ref[...] = jnp.zeros((1, H), dtype=jnp.float32)


def min_pallas_any(x: jax.Array, up: jax.Array, down: jax.Array) -> jax.Array:
    return pl.pallas_call(
        min_kernel,
        out_shape=jax.ShapeDtypeStruct((1, H), jnp.float32),
        in_specs=[
            pl.BlockSpec((1, H), lambda: (0, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec((1, H), lambda: (0, 0)),
        grid=(),
    )(x, up, down)


def min_pallas_hbm(x: jax.Array, up: jax.Array, down: jax.Array) -> jax.Array:
    return pl.pallas_call(
        min_kernel,
        out_shape=jax.ShapeDtypeStruct((1, H), jnp.float32),
        in_specs=[
            pl.BlockSpec((1, H), lambda: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec((1, H), lambda: (0, 0)),
        grid=(),
    )(x, up, down)


noop_op = torch.tpu.pallas.jax_op("pallas::test_noop_hbm", noop_jax)
op_any = torch.tpu.pallas.jax_op("pallas::test_min_any", min_pallas_any)
op_hbm = torch.tpu.pallas.jax_op("pallas::test_min_hbm", min_pallas_hbm)

up_1920 = torch.zeros(E, 1920, H, dtype=torch.bfloat16, device=device)
down_1920 = torch.zeros(E, H, 1920, dtype=torch.bfloat16, device=device)


def bench(name, fn):
    cfn = torch.compile(fn, backend="tpu", dynamic=False, fullgraph=True)
    with torch.inference_mode():
        for _ in range(10):
            _ = cfn()
        torch.accelerator.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = cfn()
        torch.accelerator.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / 100
    print(f"{name:32s}: {us:8.1f} us", flush=True)


bench("noop_jax_op(up, down)", lambda: noop_op(x, up, down))
bench("min_pallas_ANY(1856)", lambda: op_any(x, up, down))
bench("min_pallas_HBM(1856)", lambda: op_hbm(x, up, down))
bench("min_pallas_ANY(1920_aligned)", lambda: op_any(x, up_1920, down_1920))
bench("min_pallas_HBM(1920_aligned)", lambda: op_hbm(x, up_1920, down_1920))
