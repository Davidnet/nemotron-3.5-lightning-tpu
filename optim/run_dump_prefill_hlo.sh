#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HOME="${HF_HOME:-/mnt/data/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

if [ -f /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]; then
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
fi

PY="${TPU_AGENT_SUITE_PYTHON:-/mnt/data/venvs/tpu_venv/bin/python3}"

PH1_DIR="/tmp/hlo_prefill_ph1_$$"
PH0_DIR="/tmp/hlo_prefill_ph0_$$"
rm -rf "${PH1_DIR}" "${PH0_DIR}"
mkdir -p "${PH1_DIR}" "${PH0_DIR}"

echo "=== Worker 1: --prefill-highest 1 ==="
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 \
TORCHINDUCTOR_CACHE_DIR="${PH1_DIR}/inductor_cache" \
LIBTPU_INIT_ARGS="--xla_jf_dump_to=${PH1_DIR}" \
  "$PY" "${SCRIPT_DIR}/dump_prefill_chunk_hlo.py" --mode worker --prefill-highest 1 --dump-dir "${PH1_DIR}"

echo "=== Worker 2: --prefill-highest 0 ==="
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 \
TORCHINDUCTOR_CACHE_DIR="${PH0_DIR}/inductor_cache" \
LIBTPU_INIT_ARGS="--xla_jf_dump_to=${PH0_DIR}" \
  "$PY" "${SCRIPT_DIR}/dump_prefill_chunk_hlo.py" --mode worker --prefill-highest 0 --dump-dir "${PH0_DIR}"

echo "=== Summarizing HLO dumps ==="
"$PY" "${SCRIPT_DIR}/dump_prefill_chunk_hlo.py" --mode summarize \
  --ph1-dir "${PH1_DIR}" --ph0-dir "${PH0_DIR}" \
  --output-json prefill_chunk_hlo_report.json

rm -rf "${PH1_DIR}" "${PH0_DIR}"
