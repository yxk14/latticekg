#!/usr/bin/env bash
# LatticeKG Step 2–3 on real FAERS data (RTX 5090).
#   bash start.sh            full run: download → parse → enrich → benchmark → train → QA → summary
#   bash start.sh --smoke    5-minute test on synthetic FAERS-format data (no network, CPU is fine)
#   bash start.sh --from N   resume from stage N (1–8) after a failure; --from 8 runs only the KG export
#   --skip-training          skip stage 5 (keeps the learned-model results of the previous run)
# Results: results/SUMMARY.md (+ JSON files). Logs: logs/run.log
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
FROM=1; SMOKE=0; SKIPTRAIN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1; shift;;
    --from) FROM="$2"; shift 2;;
    --skip-training) SKIPTRAIN=1; shift;;
    *) echo "unknown option $1"; exit 1;;
  esac
done
if [[ $SMOKE == 1 ]]; then
  export LKG_CONFIG=config_smoke.json LKG_DATA=data_smoke LKG_RESULTS=results_smoke
fi

echo "== installing Python packages =="
python3 -m pip install -q -r requirements.txt 2>/dev/null || python3 -m pip install -q --break-system-packages -r requirements.txt
python3 -c "import torch; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"

DATA_DIR="${LKG_DATA:-data}"
if [[ $FROM -ge 5 && ! -f "$DATA_DIR/processed/benchmark.pkl" ]]; then
  echo "ERROR: $PWD/$DATA_DIR/processed/benchmark.pkl not found."
  echo "  --from $FROM reuses the data built by stages 1-4. Run it inside the step2 folder that holds"
  echo "  the earlier full run (the one with data/ and results/), or copy the new .py files into that folder."
  exit 1
fi
run() { echo "== stage $1: $2 =="; shift 2; python3 "$@" 2>&1 | tee -a logs/run.log; }
if [[ $SMOKE == 1 ]]; then
  [[ $FROM -le 1 ]] && run 1 "synthetic FAERS-format data" make_smoke_data.py
else
  [[ $FROM -le 1 ]] && run 1 "download FAERS (about 6 GB, resumable)" download.py
fi
[[ $FROM -le 2 ]] && run 2 "parse FAERS" parse_faers.py
if [[ $SMOKE == 0 ]]; then
  [[ $FROM -le 3 ]] && run 3 "ATC classes + DailyMed label versions" labels_atc.py
fi
[[ $FROM -le 4 ]] && run 4 "deleted-case lists (from the zips already downloaded)" deleted_cases.py
[[ $FROM -le 4 ]] && run 4 "build lattice benchmark" build_benchmark.py
if [[ $SKIPTRAIN == 1 ]]; then
  echo "== stage 5 skipped (--skip-training): keeping the learned-model results of the previous run =="
else
  [[ $FROM -le 5 ]] && run 5 "train and evaluate narrowing (longest stage)" train_narrowing.py
fi
[[ $FROM -le 6 ]] && run 6 "logic-first rule (no training)" rules_eval.py
[[ $FROM -le 6 ]] && run 6 "ordinary KG on the same vague dates" pointkg_eval.py
[[ $FROM -le 6 ]] && run 6 "question answering" qa_eval.py
[[ $FROM -le 6 ]] && run 6 "audit sheet for checking answers by hand" audit_sheet.py
[[ $FROM -le 6 ]] && run 6 "robustness to wrong dates (no training)" robustness_eval.py
[[ $FROM -le 8 ]] && run 8 "Biolink/KGX export + ontology metrics at FAERS scale" export_kg.py
[[ $FROM -le 8 ]] && run 8 "real cases drawn as graphs (results/case_graphs.html)" visualize_cases.py
run 9 "summary" report.py
echo "Done. Open ${LKG_RESULTS:-results}/SUMMARY.md and send me the ${LKG_RESULTS:-results} folder."
