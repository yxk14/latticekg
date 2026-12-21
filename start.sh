#!/usr/bin/env bash
# LatticeKG — Step 1 checks. Run:  bash start.sh
# Builds the ontology, validates it with HermiT + SHACL, computes ontology metrics,
# runs the worked example against two baselines, the DatalogMTL (MeTeoR) checks,
# and the SSM reference tests. Add --demo to also train the medical SSM demo (needs torch). Results go to results/ and ontology/*.json.
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1/6 Python packages =="
python3 -m pip install -q -r requirements.txt 2>/dev/null || python3 -m pip install -q --break-system-packages -r requirements.txt
command -v java >/dev/null || { echo "Java is required for the HermiT reasoner (sudo apt install default-jre)"; exit 1; }

echo "== 2/6 Build ontology =="
python3 ontology/build_ontology.py

echo "== 3/6 Validate ontology (HermiT + SHACL) =="
python3 ontology/validate.py | tail -1

echo "== 4/6 Ontology metrics preview =="
python3 ontology/metrics.py > /dev/null && echo "ontology/metrics.json written"

cd engine
echo "== 5/6 Worked example + baselines + MeTeoR checks =="
python3 worked_example.py > /dev/null && echo "results/worked_example.json written"
python3 meteor_check.py   > /dev/null && echo "results/meteor_check.json written"

echo "== 6/6 SSM reference tests =="
python3 ssm_reference.py  > /dev/null && echo "results/ssm_reference.json written"
if [[ "${1:-}" == "--demo" ]]; then
  echo "== 7/7 Medical SSM demo (trains 3 models; about 7 min on CPU, faster on GPU) =="
  python3 -m pip install -q torch 2>/dev/null || python3 -m pip install -q --break-system-packages torch
  python3 ssm_medical_demo.py > /dev/null && echo "results/ssm_medical_demo.json and ssm_trace.json written"
  python3 ssm_explain.py > /dev/null && echo "results/ssm_explain.json written (state probes, heatmap data)"
fi
cd ..
echo "Done. See results/ and ontology/validation.json"
