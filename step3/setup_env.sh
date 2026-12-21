#!/usr/bin/env bash
# One-time environment setup on the 5090 machine (Linux). Safe to rerun.
#   .venv       pipeline packages (pandas, torch, graphiti-core, neo4j, sentence-transformers)
#   .venv-vllm  vLLM in its own environment (it pins its own torch version)
# 5090 machine note: the system python3 is 3.14 (no vLLM wheels) and python3.12 lacks ensurepip, so the venvs are
# created with uv on Python 3.12. The original script is kept as setup_env.sh.orig.
set -euo pipefail
cd "$(dirname "$0")"
PYV=3.12
uv venv --python $PYV --allow-existing .venv
uv pip install --python .venv/bin/python -q torch --index-url https://download.pytorch.org/whl/cu128 || uv pip install --python .venv/bin/python -q torch
uv pip install --python .venv/bin/python -q -r requirements.txt
uv pip install --python .venv/bin/python -q -r ../step2/requirements.txt
uv venv --python $PYV --allow-existing .venv-vllm
uv pip install --python .venv-vllm/bin/python -q vllm
.venv/bin/python -c "import torch; print('pipeline torch', torch.__version__, 'CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
.venv-vllm/bin/vllm --version
echo "Environment ready."
