#!/bin/bash
# Generic 4-rank recipe for `compute submit`.
# Usage: run_arm.sh <arm_tag> [KEY=VALUE ...] <script.py> [script args...]
# Each arm gets a fresh TORCHINDUCTOR_CACHE_DIR so no compiled artifact is shared across arms.
set -eo pipefail

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HOME=/mnt/data/hf_cache
export HF_HUB_OFFLINE=1
if [ -f /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]; then
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
fi

TAG="$1"; shift
while [[ "$1" == *=* ]]; do export "$1"; shift; done
SCRIPT="$1"; shift

export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT:-/mnt/data/compile_cache/tpu_tier3}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/mnt/data/compile_cache/jax}"
export NEMOTRON_PERSISTENT_CACHE="${NEMOTRON_PERSISTENT_CACHE:-1}"

if [ "${CLEAR_PERSISTENT_CACHE:-0}" = "1" ]; then
  rm -rf /mnt/data/compile_cache /dev/shm/torch_tpu_cache
elif [ "${CLEAR_TIER2_SHM:-0}" = "1" ]; then
  rm -rf /dev/shm/torch_tpu_cache
fi

PY="${TPU_AGENT_SUITE_PYTHON:-/mnt/data/venvs/tpu_venv/bin/python3}"
VENV_BIN="$(dirname "$PY")"

if [ "${NEMOTRON_PERSISTENT_CACHE}" = "1" ]; then
  mkdir -p "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}" "${JAX_COMPILATION_CACHE_DIR}" /mnt/data/compile_cache/inductor
  PKG_VERSIONS="$("$PY" -c '
import importlib.metadata as m
pkgs = [("torch", ("torch",)), ("torch_tpu", ("torch_tpu", "torch-tpu")), ("libtpu", ("libtpu", "libtpu-nightly")), ("jax", ("jax",)), ("transformers", ("transformers",))]
parts = []
for name, dists in pkgs:
    ver = "none"
    for d in dists:
        try:
            ver = m.version(d)
            break
        except m.PackageNotFoundError:
            pass
    parts.append(f"{name}={ver}")
print(" ".join(parts))
')"
  CACHE_KEY="$(
    {
      echo "${PKG_VERSIONS}"
      for f in nemotron_fast_decode.py pallas_moe_decode.py; do
        [ -f "$f" ] && sha256sum "$f"
      done
      env | grep '^NEMOTRON_' | sort || true
    } | sha256sum | cut -c1-12
  )"
  export TORCHINDUCTOR_CACHE_DIR="/mnt/data/compile_cache/inductor/${CACHE_KEY}"
else
  unset TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT
  export TORCHINDUCTOR_CACHE_DIR="/mnt/data/inductor_cache/${TAG}_$(date +%s)"
fi
mkdir -p "${TORCHINDUCTOR_CACHE_DIR}"

eval "$("$PY" -m torch.tpu.distributed | sed 's/^/export /')"
echo "arm=${TAG} script=${SCRIPT} WORLD_SIZE=${WORLD_SIZE} LD_PRELOAD=${LD_PRELOAD:-none} PERSISTENT_CACHE=${NEMOTRON_PERSISTENT_CACHE} PKGS=[${PKG_VERSIONS:-none}] TIER3=${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT:-disabled} JAX_CACHE=${JAX_COMPILATION_CACHE_DIR:-disabled} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR} NEMOTRON_PREFILL_HIGHEST=${NEMOTRON_PREFILL_HIGHEST:-0} NEMOTRON_PREFILL_AR_BF16=${NEMOTRON_PREFILL_AR_BF16:-1} NEMOTRON_PREFILL_CHUNK_SIZE=${NEMOTRON_PREFILL_CHUNK_SIZE:-2048}"
exec "$VENV_BIN/torchrun" --nproc_per_node="${WORLD_SIZE}" "${SCRIPT}" "$@"
