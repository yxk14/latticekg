#!/usr/bin/env bash
# LatticeKG Step 3b: the LLM comparison with real retrieval (k = 5, 20, 50 retrieved reports/edges).
#   bash start.sh               full run (needs step 3 finished: ../step3/work/items.jsonl and ../step3/.venv*)
#   bash start.sh --smoke       2-minute test with a fake LLM and a hash embedder
#   bash start.sh --skip-prepare  reuse work/items_retrieval.jsonl (skip corpus embedding)
#   bash start.sh --score-only    re-score cached answers
# Results: results/SUMMARY_step3b.md, results/retrieval_eval.json. Log: logs/step3b.log
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
ARGS=(); SMOKE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1; shift;;
    --skip-prepare|--score-only) ARGS+=("$1"); shift;;
    --models) ARGS+=("--models" "$2"); shift 2;;
    *) echo "unknown option $1"; exit 1;;
  esac
done
PY=python3
[[ -x ../step3/.venv/bin/python ]] && PY=../step3/.venv/bin/python
if [[ -x ../step3/.venv-vllm/bin/vllm ]]; then
  export VLLM_BIN="$PWD/../step3/.venv-vllm/bin/vllm" PATH="$PWD/../step3/.venv-vllm/bin:$PATH"
fi
[[ -z "${CUDA_HOME:-}" && -d /usr/local/cuda ]] && export CUDA_HOME=/usr/local/cuda
if [[ $SMOKE == 1 ]]; then
  export LKG3_SMOKE=1 LKG3_SERVER=external
  [[ -f ../step3/work_smoke/items.jsonl ]] || (cd ../step3 && LKG3_SMOKE=1 $PY build_items.py)
  $PY ../step3/mock_llm.py 8000 & MOCK=$!; trap 'kill $MOCK 2>/dev/null' EXIT; sleep 1
else
  [[ -f ../step3/work/items.jsonl ]] || { echo "ERROR: ../step3/work/items.jsonl missing: run step 3 first"; exit 1; }
fi
$PY retrieval_eval.py "${ARGS[@]}" 2>&1 | tee -a logs/step3b.log
OUT=results; [[ $SMOKE == 1 ]] && OUT=results_smoke
echo "Done. Open step3b/$OUT/SUMMARY_step3b.md"
