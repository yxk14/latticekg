#!/usr/bin/env bash
# LatticeKG Step 3 on the RTX 5090: LLM baselines, real Graphiti check, box embeddings, Neo4j as-of latency.
#   bash start.sh             full run (needs step2/data from a full step-2 run; see ../START_HERE.md)
#   bash start.sh --smoke     5-minute test: step-2 smoke data + a fake LLM server (no GPU, no downloads)
#   bash start.sh --from N    resume from stage N (1-6); LLM answers are cached, so stage 2 resumes mid-way
#   --models a,b              only these LLMs (names from config.json)
#   --skip-graphiti --skip-neo4j   leave out the optional Docker stages
# Results: results/SUMMARY_step3.md (+ JSON). Logs: logs/step3.log, logs/vllm_<model>.log
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
FROM=1; SMOKE=0; MODELS=""; SKIPG=0; SKIPN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1; shift;;
    --from) FROM="$2"; shift 2;;
    --models) MODELS="$2"; shift 2;;
    --skip-graphiti) SKIPG=1; shift;;
    --skip-neo4j) SKIPN=1; shift;;
    *) echo "unknown option $1"; exit 1;;
  esac
done
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
[[ -x .venv-vllm/bin/vllm ]] && export VLLM_BIN="$PWD/.venv-vllm/bin/vllm" && export PATH="$PWD/.venv-vllm/bin:$PATH"   # ninja for FlashInfer JIT
[[ -z "${CUDA_HOME:-}" && -d /usr/local/cuda ]] && export CUDA_HOME=/usr/local/cuda
run() { echo "== stage $1: $2 =="; shift 2; $PY "$@" 2>&1 | tee -a logs/step3.log; }

if [[ $SMOKE == 1 ]]; then
  export LKG3_SMOKE=1 LKG3_SERVER=external
  [[ -f ../step2/data_smoke/processed/qa_items_C.pkl ]] || (cd ../step2 && bash start.sh --smoke)
  $PY mock_llm.py 8000 & MOCK=$!; trap 'kill $MOCK 2>/dev/null' EXIT; sleep 1
  SKIPG=1; SKIPN=1
else
  for f in benchmark.pkl qa_items_A.pkl qa_items_B.pkl qa_items_C.pkl; do
    if [[ ! -f ../step2/data/processed/$f ]]; then
      echo "ERROR: ../step2/data/processed/$f is missing. Run the full step 2 first (cd ../step2 && bash start.sh)"
      echo "       or copy step2/data and step2/results from the Mac run (see ../START_HERE.md)."; exit 1
    fi
  done
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "WARNING: nvidia-smi failed"
fi
$PY -c "import torch; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"

[[ $FROM -le 1 ]] && run 1 "build question sets and five representations" build_items.py
if [[ $FROM -le 2 ]]; then
  if [[ -n "$MODELS" ]]; then run 2 "local LLMs x representations" llm_eval.py --models "$MODELS"
  else run 2 "local LLMs x representations (longest stage)" llm_eval.py; fi
fi
[[ $FROM -le 3 ]] && run 3 "box vs point embeddings (Phase 2 preview)" box_embed.py
if [[ $FROM -le 4 && $SKIPG == 0 ]]; then
  bash start_neo4j.sh && run 4 "real Graphiti on real report versions" graphiti_check.py || echo "stage 4 failed (optional); continuing"
fi
if [[ $FROM -le 5 && $SKIPN == 0 ]]; then
  if [[ -f ../step2/data/export/kgx_edges.tsv.gz ]]; then
    bash start_neo4j.sh && run 5 "as-of cut latency in Neo4j" neo4j_latency.py || echo "stage 5 failed (optional); continuing"
  else echo "stage 5 skipped: ../step2/data/export/kgx_edges.tsv.gz not found (run step 2 stage 8)"; fi
fi
run 6 "summary" report3.py
OUT=results; [[ $SMOKE == 1 ]] && OUT=results_smoke
echo "Done. Open step3/$OUT/SUMMARY_step3.md and send me the step3/$OUT folder."
