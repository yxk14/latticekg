"""Stage 7: one readable summary of all results (results/SUMMARY.md)."""
import json
from common import RES, log


def load(n):
    try:
        return json.load(open(RES / n))
    except FileNotFoundError:
        return None


def fmt(v):
    return f"{v[0]:.3f} ± {v[1]:.3f}" if isinstance(v, list) else ("" if v is None else str(v))


if __name__ == "__main__":
    L, N, Q, RU = load("faers_lattice_stats.json"), load("narrowing.json"), load("qa.json"), load("rules.json")
    out = ["# LatticeKG Step 2–3 results\n"]
    if L:
        out += ["## Real FAERS dates on the lattice\n", f"Cases: {L['cases']:,} · report versions: {L['report_versions']:,} · cases with follow-ups: {L['cases_with_followups']:,}\n",
                f"Deleted cases removed (FDA lists): {L.get('deleted_cases_removed', 'not applied')}\n",
                "| Onset date given as | share |", "|---|---|"] + [f"| {k} | {v:.1%} |" for k, v in sorted(L["onset_share"].items())] + [""]
    if N:
        out += ["## Onset-date narrowing (test split, conformal target %.0f%%)\n" % (100 * (1 - N['setup']['alpha'])),
                f"Setup: {N['setup']}\n", "| Method | coverage | width ratio | width (days) | interval score |", "|---|---|---|---|---|"]
        for k, v in N.items():
            if k == "setup":
                continue
            a = v["all"]
            out.append(f"| {k} | {fmt(a['coverage'])} | {fmt(a['width_ratio'])} | {fmt(a['mean_width_days'])} | {fmt(a['interval_score'])} |")
        out += ["", "### Rare vs common drugs (interval score, lower is better)\n", "| Method | rare | common |", "|---|---|---|"]
        for k, v in N.items():
            if k == "setup" or not v.get("rare_drugs"):
                continue
            out.append(f"| {k} | {fmt(v['rare_drugs'].get('interval_score'))} | {fmt(v['common_drugs'].get('interval_score'))} |")
        out.append("")
    if RU:
        out += ["## Logic-first rule (no training)\n", f"Findings: {RU['findings']}\n",
                f"Threshold sweep on calibration: {RU['threshold_sweep_on_calibration (interval score)']} -> chosen {RU['chosen_threshold_days']}\n",
                f"Same sweep with the slack from the calibration split: {RU.get('threshold_sweep_on_calibration, slack from calibration')} -> chosen {RU.get('chosen_threshold_days, slack from calibration')}\n",
                "| Method | coverage | width ratio | interval score | rare | common |", "|---|---|---|---|---|---|"]
        for k, v in RU.items():
            if isinstance(v, dict) and "all" in v:
                out.append(f"| {k} | {v['all']['coverage']} | {v['all']['width_ratio']} | {v['all']['interval_score']} | {v['rare_drugs']['interval_score']} | {v['common_drugs']['interval_score']} |")
        out.append("")
    PK = load("pointkg.json")
    if PK:
        out += ["## Ordinary KG vs LatticeKG on the same vague onset dates\n", "```", json.dumps(PK, indent=1), "```", ""]
    AU = load("audit_auto.json")
    if AU:
        out += ["## Answer audit (automatic independent re-check of 150 sampled questions)\n", "```", json.dumps(AU, indent=1), "```",
                "Open results/audit_sheet.xlsx, fill 'reviewer_verdict', then run: python3 audit_score.py", ""]
    AR = load("audit_result.json")
    if AR:
        out += ["## Answer audit (human review)\n", "```", json.dumps(AR, indent=1), "```", ""]
    RB = load("robustness.json")
    if RB:
        out += ["## Robustness to wrong dates (no training)\n", f"Setup: {RB['setup']}\n",
                "| Error rate | system | accuracy | Brier | confidently wrong (all) | confidently wrong (corrupted) |", "|---|---|---|---|---|---|"]
        for k, v in RB.items():
            if k == "setup":
                continue
            for sname in ("date-stamp KG", "lattice, no guard", "LatticeKG (guard)"):
                m = v[sname]
                out.append(f"| {k} | {sname} | {m['accuracy']} | {m['brier']} | {m['confidently_wrong']} | {m['confidently_wrong_on_corrupted']} |")
        out += ["", "| Error rate | flagged | detection | false alarm | precision | detection by type |", "|---|---|---|---|---|---|"]
        for k, v in RB.items():
            if k != "setup":
                g = v["guard"]
                out.append(f"| {k} | {g['flagged_share']} | {g['detection_rate']} | {g['false_alarm_rate']} | {g['precision']} | {g['detection_by_type']} |")
        out.append("")
    KG = load("kg_metrics.json")
    if KG:
        out += ["## Biolink/KGX export and ontology metrics at FAERS scale\n", "```", json.dumps(KG, indent=1), "```", ""]
    if Q:
        out += ["## Question answering\n", "```", json.dumps(Q, indent=1), "```"]
    (RES / "SUMMARY.md").write_text("\n".join(out))
    log("results/SUMMARY.md written")
