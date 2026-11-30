#!/bin/bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HOME="${HF_HOME:-/mnt/data/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export OMP_NUM_THREADS=1

if [ -f /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]; then
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
fi

PY="${TPU_AGENT_SUITE_PYTHON:-/mnt/data/venvs/tpu_venv/bin/python3}"
VENV_BIN="$(dirname "$PY")"

eval "$("$PY" -m torch.tpu.distributed | sed 's/^/export /')"
echo "Launching Step 4 unprofiled OSL=256 histogram: WORLD_SIZE=${WORLD_SIZE} LD_PRELOAD=${LD_PRELOAD:-none}"

exec "$VENV_BIN/torchrun" --nproc_per_node="${WORLD_SIZE}" "${SCRIPT_DIR}/bench_step_histogram.py" "$@"
