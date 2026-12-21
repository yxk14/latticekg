# LatticeKG Step 2–3: real FAERS data on the RTX 5090

## Run it

```bash
cd step2
bash start.sh --smoke     # 5-minute test on synthetic FAERS-format data; run this first
bash start.sh             # full run on real data (download ~6 GB; training is the long part)
bash start.sh --from 5    # resume from a stage after a failure (1–8)
bash start.sh --from 6    # rerun the training-free rule, QA, robustness, export and summary
bash start.sh --from 8    # only the Biolink/KGX export + ontology metrics, then the summary
bash start.sh --from 4 --skip-training   # rebuild the benchmark (e.g. after deleted-case removal) without retraining
python3 audit_score.py    # after filling reviewer_verdict in results/audit_sheet.xlsx
```

When it finishes, open `results/SUMMARY.md` and send the `results/` folder back.

Needs Python 3.10+, internet access, about 60 GB of free disk, and a CUDA GPU (it also runs on CPU, slowly).
Settings are in `config.json`: quarters, top-K drugs, split dates, coarsening mix, model size, epochs and seeds.

## Stages

| # | Script | What it does |
|---|---|---|
| 1 | `download.py` | Downloads FAERS quarterly ASCII zips (2016Q1–2025Q4 by default). Links are scraped from the FDA page, and downloads are cached and resumable. |
| 2 | `parse_faers.py` | Finds the top-K primary-suspect drugs, then keeps all versions of their reports. |
| 3 | `labels_atc.py` | Fetches ATC classes (RxNav) for the ontology hierarchy and DailyMed label-version dates (label revisions become end events). Optional; failures are tolerated. |
| 4 | `build_benchmark.py` | Puts real FAERS partial dates on the lattice (`faers_lattice_stats.json`). Builds the narrowing benchmark: exact onset dates coarsened to month / quarter / year / "after therapy start", with the truth hidden. Builds per-drug event streams in recorded-time order. Splits by FDA receipt date: train ≤ 2021, calibration 2022, test 2023+. |
| 5 | `train_narrowing.py` | Compares recorded range, axioms, fixed shrink, empirical latency, no-state MLP, GRU state, SSM state, and SSM + ontology gating. Learned models are residuals on the empirical-latency prior, so any gain comes from the state. All are conformally calibrated to 90%; 3 seeds; rare vs common drugs reported separately. |
| 6 | `rules_eval.py` | Logic-first practitioner rule (no training): soft 'after start' bound, statistics only for wide calendar ranges; slack and threshold chosen on the calibration split. |
| 6 | `qa_eval.py` | QA-A: "known as of t?" with leakage traps. QA-B: "onset within 30 days?" three-valued, before and after refinement. QA-C: "fatal as of t?" over follow-up versions. LatticeKG vs date-stamp KG vs static KG. |
| 8 | `export_kg.py` | Exports the FAERS graph as Biolink/KGX TSV (RxNorm ids via RxNav, ATC classes, EDTF time qualifiers) to `data/export/`, writes an RDF sample, checks it with HermiT and SHACL, and computes the Phase 2 ontology metrics (`results/kg_metrics.json`). About 20–40 minutes. |
| 8 | `visualize_cases.py` | Draws three real FAERS cases and the most-reported drug's neighbourhood as LatticeKG graphs: `results/case_graphs.html` (open in a browser) and `results/case_examples.json`. A few minutes; also runs alone with `python3 visualize_cases.py`. |
| 4 | `deleted_cases.py` | Reads the FDA's deleted-case lists inside the downloaded zips (2019Q1 on); `build_benchmark.py` drops those cases. No download. |
| 6 | `audit_sheet.py` | Samples 150 questions (50 per QA set) with the raw FAERS fields and an independent recomputation of each answer: `results/audit_sheet.xlsx`. Fill `reviewer_verdict`, then run `python3 audit_score.py`. |
| 6 | `pointkg_eval.py` | Scores an ordinary KG (one stored day per fact: first day or midpoint of the recorded range) on the same hidden onset dates as the narrowing benchmark, against LatticeKG's ranges: `results/pointkg.json`. Seconds; also runs alone. |
| 6 | `robustness_eval.py` | Injects 0–30% wrong onset dates (year/month typos, small shifts, false precision, fabricated days) and measures how often the guard flags them and how many confidently wrong answers each system gives. No training, a few minutes. |
| 7 | `report.py` | Writes `results/SUMMARY.md`. |

## What to expect

- **Stages 1–4:** about an hour, mostly download and parsing.
- **Stage 5:** several hours on the 5090 (4 learned models × 3 seeds × 8 epochs). To get a quick first look, reduce `seeds` to `[0]` in `config.json`.
- **Smoke mode:** synthetic data with no time drift, so the learned models only tie the empirical-latency baseline there. Only real data can show whether the state adds anything.
