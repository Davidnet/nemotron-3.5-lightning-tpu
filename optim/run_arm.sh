#!/bin/bash
# Generic 4-rank recipe for `compute submit`.
# Usage: run_arm.sh <arm_tag> [KEY=VALUE ...] <script.py> [script args...]
# With NEMOTRON_PERSISTENT_CACHE=1 (default), reuses content-keyed caches under COMPILE_CACHE_ROOT.
# With NEMOTRON_PERSISTENT_CACHE=0, disables persistent caches and uses a fresh dir under INDUCTOR_CACHE_ROOT.
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ $# -lt 2 ]; then
  echo "Usage: $0 <arm_tag> [KEY=VALUE ...] <script.py> [script args...]" >&2
  exit 2
fi

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HOME="${HF_HOME:-/mnt/data/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
if [ -f /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]; then
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
fi

TAG="$1"; shift
while [[ $# -gt 0 && "$1" == *=* ]]; do export "$1"; shift; done
if [ $# -lt 1 ]; then
  echo "Usage: $0 <arm_tag> [KEY=VALUE ...] <script.py> [script args...]" >&2
  exit 2
fi
SCRIPT="$1"; shift
if [ ! -f "${SCRIPT}" ] && [ -f "${SCRIPT_DIR}/${SCRIPT}" ]; then
  SCRIPT="${SCRIPT_DIR}/${SCRIPT}"
fi

export COMPILE_CACHE_ROOT="${COMPILE_CACHE_ROOT:-/mnt/data/compile_cache}"
export INDUCTOR_CACHE_ROOT="${INDUCTOR_CACHE_ROOT:-/mnt/data/inductor_cache}"
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT:-${COMPILE_CACHE_ROOT}/tpu_tier3}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-${COMPILE_CACHE_ROOT}/jax}"
export NEMOTRON_PERSISTENT_CACHE="${NEMOTRON_PERSISTENT_CACHE:-1}"

_validate_cache_dir() {
  local target="$1"
  local norm="${target}"
  while [ "${#norm}" -gt 1 ] && [[ "${norm}" == */ ]]; do
    norm="${norm%/}"
  done
  local home_norm="${HOME:-}"
  while [ "${#home_norm}" -gt 1 ] && [[ "${home_norm}" == */ ]]; do
    home_norm="${home_norm%/}"
  done
  if [ -z "${norm}" ] || [ "${norm}" = "/" ] || [ "${norm}" = "." ] || [ "${norm}" = ".." ] || { [ -n "${home_norm}" ] && [ "${norm}" = "${home_norm}" ]; }; then
    echo "Refusing to delete unsafe cache path: '${target}'" >&2
    exit 1
  fi
}

if [ "${CLEAR_PERSISTENT_CACHE:-0}" = "1" ]; then
  _validate_cache_dir "${COMPILE_CACHE_ROOT}"
  _validate_cache_dir "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}"
  _validate_cache_dir "${JAX_COMPILATION_CACHE_DIR}"
  rm -rf "${COMPILE_CACHE_ROOT%/}/inductor" "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}" "${JAX_COMPILATION_CACHE_DIR}" /dev/shm/torch_tpu_cache
elif [ "${CLEAR_TIER2_SHM:-0}" = "1" ]; then
  rm -rf /dev/shm/torch_tpu_cache
fi

PY="${TPU_AGENT_SUITE_PYTHON:-/mnt/data/venvs/tpu_venv/bin/python3}"
VENV_BIN="$(dirname "$PY")"

if [ "${NEMOTRON_PERSISTENT_CACHE}" = "1" ]; then
  mkdir -p "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}" "${JAX_COMPILATION_CACHE_DIR}" "${COMPILE_CACHE_ROOT%/}/inductor"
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
        if [ -f "${SCRIPT_DIR}/$f" ]; then
          (cd "${SCRIPT_DIR}" && sha256sum "$f")
        fi
      done
      env | grep '^NEMOTRON_' | sort || true
    } | sha256sum | cut -c1-12
  )"
  export TORCHINDUCTOR_CACHE_DIR="${COMPILE_CACHE_ROOT%/}/inductor/${CACHE_KEY}"
else
  unset TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT
  unset JAX_COMPILATION_CACHE_DIR
  export TORCHINDUCTOR_CACHE_DIR="${INDUCTOR_CACHE_ROOT%/}/${TAG}_$(date +%s)"
fi
mkdir -p "${TORCHINDUCTOR_CACHE_DIR}"

eval "$("$PY" -m torch.tpu.distributed | sed 's/^/export /')"
echo "arm=${TAG} script=${SCRIPT} WORLD_SIZE=${WORLD_SIZE} LD_PRELOAD=${LD_PRELOAD:-none} PERSISTENT_CACHE=${NEMOTRON_PERSISTENT_CACHE} PKGS=[${PKG_VERSIONS:-none}] TIER3=${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT:-disabled} JAX_CACHE=${JAX_COMPILATION_CACHE_DIR:-disabled} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR} NEMOTRON_PREFILL_HIGHEST=${NEMOTRON_PREFILL_HIGHEST:-0} NEMOTRON_PREFILL_AR_BF16=${NEMOTRON_PREFILL_AR_BF16:-1} NEMOTRON_PREFILL_CHUNK_SIZE=${NEMOTRON_PREFILL_CHUNK_SIZE:-2048}"
exec "$VENV_BIN/torchrun" --nproc_per_node="${WORLD_SIZE}" "${SCRIPT}" "$@"
