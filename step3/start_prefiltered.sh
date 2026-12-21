#!/usr/bin/env bash
# Two pre-filtered baseline representations on sets A and C (see prefiltered_eval.py). Run under flock /tmp/gpu.lock.
#   bash start_prefiltered.sh [--models a,b] [--score-only] [--check-only]
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
PY=.venv/bin/python
export VLLM_BIN="$PWD/vllm_run.sh"
export PATH="$PWD/.venv-vllm/bin:$PATH"
[[ -z "${CUDA_HOME:-}" && -d /usr/local/cuda ]] && export CUDA_HOME=/usr/local/cuda
$PY prefiltered_eval.py "$@" 2>&1 | tee -a logs/prefiltered.log
echo "Done."
