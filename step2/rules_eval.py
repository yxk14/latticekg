"""Stage 6a (no training): logic-first narrowing with the practitioner rule.

Three changes from the first real-data runs:
  1. Restore the axiom 'onset <= report date' (measured violation rate 0.0%) next to 'onset <= FDA receipt'.
  2. Treat 'after therapy start' as a SOFT lower bound: about 6% of real onsets precede the recorded
     therapy start, so the bound is relaxed by the 1st percentile of onset-minus-start delays (train split).
  3. Practitioner rule: narrow with per-drug onset-delay statistics ONLY when the logical range is wider
     than a threshold; otherwise keep the logical range. The threshold is chosen on the calibration split
     and then applied once to the test split.
  4. (v3) The share of onsets before therapy start rose after 2021 (train 1.4%, calib/test about 6%), so a
     second variant takes the soft-bound slack from the calibration split; the final rule picks the variant
     with the lower calibration score.
Scored on the same reports as the learned models (eval_targets.pkl). Writes results/rules.json.
"""
import json, math
from collections import defaultdict
import numpy as np, pandas as pd
from common import CFG, PROC, RES, log

A = CFG["alpha"]


def iscore(l, u, y, w0):
    return ((u - l) + (2 / A) * max(l - y, 0) + (2 / A) * max(y - u, 0)) / max(w0, 1)


def load():
    B = pd.read_pickle(PROC / "benchmark.pkl"); T = B["targets"].copy()
    try:
        keep = set(pd.read_pickle(PROC / "eval_targets.pkl")); T = T[T.primaryid.isin(keep)].copy()
    except FileNotFoundError:
        log("eval_targets.pkl not found: scoring all targets")
    rept = B["reports"].drop_duplicates("primaryid").set_index("primaryid").rept
    T["rept"] = T.primaryid.map(rept)
    return T


def latency_tables(T):
    tr = T[T.split == "train"]; lat = (tr.truth - tr.start).to_numpy()
    by_pair, by_drug = defaultdict(list), defaultdict(list)
    for x, l in zip(tr.itertuples(), lat):
        by_pair[(x.drug, x.pts[0] if len(x.pts) else "")].append(l); by_drug[x.drug].append(l)
    return by_pair, by_drug, lat


def axioms(T, soft_slack):
    lo, hi = T.lo.astype(float).copy(), T.hi.astype(float).copy()
    hi = np.minimum(hi, T.init)                                                   # onset <= FDA receipt
    r = T.rept.astype(float); ok = r.notna() & (r >= lo)
    hi = np.where(ok, np.minimum(hi, r), hi)                                      # onset <= report date (restored)
    rel = T.kind.eq("relative")
    lo = np.where(rel, T.start + soft_slack, lo)                                  # soft 'after therapy start'
    return np.asarray(lo, float), np.asarray(hi, float)


def stats_interval(x, lo, hi, tabs):
    by_pair, by_drug, allv = tabs
    v = by_pair.get((x.drug, x.pts[0] if len(x.pts) else ""), [])
    q = np.quantile(v, [0.05, 0.95]) if len(v) >= 20 else (
        np.quantile(by_drug[x.drug], [0.05, 0.95]) if len(by_drug[x.drug]) >= 20 else np.quantile(allv, [0.05, 0.95]))
    a, b = max(lo, x.start + q[0]), min(hi, x.start + q[1])
    return (a, b) if b >= a else (lo, hi)


def evaluate(T, L, U, rare):
    rows = []
    for x, l, u in zip(T.itertuples(), L, U):
        rows.append(dict(hit=l <= x.truth <= u, wr=(u - l) / max(x.hi - x.lo, 1), wd=u - l,
                         isc=iscore(l, u, x.truth, x.hi - x.lo), kind=x.kind, rare=x.drug in rare))
    D = pd.DataFrame(rows)
    agg = lambda d: dict(n=int(len(d)), coverage=round(float(d.hit.mean()), 3), width_ratio=round(float(d.wr.mean()), 3),
                         mean_width_days=round(float(d.wd.mean()), 1), interval_score=round(float(d.isc.mean()), 3))
    return dict(all=agg(D), rare_drugs=agg(D[D.rare]), common_drugs=agg(D[~D.rare]),
                by_kind={k: agg(g) for k, g in D.groupby("kind")})


if __name__ == "__main__":
    T = load(); tabs = latency_tables(T)
    neg = tabs[2][tabs[2] < 0]
    slack = float(np.quantile(tabs[2], 0.01)) if len(tabs[2]) else -30.0
    slack = min(0.0, max(slack, -30.0))
    rel_tr = T[(T.split == "train") & T.kind.eq("relative")]
    findings = {"share_onset_before_therapy_start (train)": round(float((tabs[2] < 0).mean()), 4),
                "soft_bound_slack_days (1st percentile)": round(slack, 1),
                "report_date_axiom_violation_rate": round(float(((T.rept.notna()) & (T.truth > T.rept)).mean()), 4)}
    ntr = T[T.split == "train"].drug.value_counts(); cut = ntr.quantile(0.2)
    rare = {d for d in T.drug.unique() if ntr.get(d, 0) <= cut}

    lo_h, hi_h = axioms(T, 0.0)          # hard 'after start' (old behaviour) with restored report-date axiom
    # Diagnostic: why do 'after therapy start' ranges miss the truth? (all splits, by cause)
    rel = T[T.kind.eq("relative")]
    diag = {}
    for sp, g in rel.groupby("split"):
        diag[sp] = dict(n=int(len(g)), onset_before_start=round(float((g.truth < g.start).mean()), 4),
                        onset_after_receipt=round(float((g.truth > g.init).mean()), 4),
                        empty_or_inverted_range=round(float((g.hi < g.lo).mean()), 4),
                        q01_q05_of_onset_minus_start_days=[float(np.quantile(g.truth - g.start, 0.01)), float(np.quantile(g.truth - g.start, 0.05))])
    findings["relative_bound_diagnostic"] = diag
    # v3: the share of onsets before therapy start rose after 2021, so also take the slack from the
    # calibration split (1st percentile of onset - start), clipped to [-60, 0]. Test data is never used.
    ca = T[T.split == "calib"]; dc = (ca.truth - ca.start).to_numpy()
    slack_cal = min(0.0, max(float(np.quantile(dc, 0.01)), -60.0)) if len(dc) else slack
    findings["soft_bound_slack_days_from_calibration (1st percentile)"] = round(slack_cal, 1)

    # Rule: statistics only for GRANULAR (calendar) ranges at least `th` days wide; relative and
    # month-level ranges keep the logical range. The lattice level is known at query time, so this is
    # a legitimate rule input. Threshold chosen on the calibration split.
    gran = T.kind.isin(["month", "quarter", "year"]).to_numpy(); cal = (T.split == "calib").to_numpy()

    def variant(sl):
        lo_s, hi_s = axioms(T, sl)
        st = [stats_interval(x, l, u, tabs) for x, l, u in zip(T.itertuples(), lo_s, hi_s)]
        st_lo, st_hi = np.array([a for a, _ in st]), np.array([b for _, b in st])
        width = hi_s - lo_s; sweep = {}
        for th in (0, 30, 60, 90, 120, 180, 270, 365, 10**9):
            use = (width >= th) & gran
            L = np.where(use, st_lo, lo_s); U = np.where(use, st_hi, hi_s)
            sc = [iscore(l, u, y, w) for l, u, y, w, c in zip(L, U, T.truth, T.hi - T.lo, cal) if c]
            sweep[str(th) if th < 10**9 else "never"] = round(float(np.mean(sc)), 4)
        best = min(sweep, key=sweep.get); th = 10**9 if best == "never" else int(best)
        use = (width >= th) & gran
        return dict(lo_s=lo_s, hi_s=hi_s, st_lo=st_lo, st_hi=st_hi, sweep=sweep, best=best, th=th,
                    lo=np.where(use, st_lo, lo_s), hi=np.where(use, st_hi, hi_s))

    V1, V2 = variant(slack), variant(slack_cal)
    pick = V2 if min(V2["sweep"].values()) < min(V1["sweep"].values()) else V1     # chosen on calibration
    findings["slack_used_by_final_rule"] = "calibration" if pick is V2 else "train"
    lo_s, hi_s, st_lo, st_hi = V1["lo_s"], V1["hi_s"], V1["st_lo"], V1["st_hi"]
    sweep, best, th, rule_lo, rule_hi = V1["sweep"], V1["best"], V1["th"], V1["lo"], V1["hi"]

    te = (T.split == "test").to_numpy(); Tt = T[te]
    res = {"setup": dict(test_targets=int(te.sum()), rare_drugs=len(rare), alpha=A), "findings": findings,
           "threshold_sweep_on_calibration (interval score)": sweep, "chosen_threshold_days": best,
           "axioms, hard 'after start' (+ report-date axiom)": evaluate(Tt, lo_h[te], hi_h[te], rare),
           "axioms, soft 'after start' (+ report-date axiom)": evaluate(Tt, lo_s[te], hi_s[te], rare),
           "statistics everywhere (soft axioms)": evaluate(Tt, st_lo[te], st_hi[te], rare),
           "PRACTITIONER RULE: statistics only for wide granular ranges": evaluate(Tt, rule_lo[te], rule_hi[te], rare),
           "axioms, soft 'after start', slack from calibration split": evaluate(Tt, V2["lo_s"][te], V2["hi_s"][te], rare),
           "PRACTITIONER RULE, slack from calibration split": evaluate(Tt, V2["lo"][te], V2["hi"][te], rare),
           "threshold_sweep_on_calibration, slack from calibration": V2["sweep"], "chosen_threshold_days, slack from calibration": V2["best"]}
    pd.to_pickle(dict(pid=T.primaryid.to_numpy(), lo=pick["lo"], hi=pick["hi"], lo_s=pick["lo_s"], hi_s=pick["hi_s"], th=pick["th"]), PROC / "rule_ranges.pkl")
    json.dump(res, open(RES / "rules.json", "w"), indent=1)
    log(json.dumps({k: (v["all"] if isinstance(v, dict) and "all" in v else v) for k, v in res.items()}, indent=1))
