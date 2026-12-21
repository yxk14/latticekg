"""Stage 6b (no training): what an ordinary knowledge graph does with the same vague onset dates.

An ordinary KG (or Graphiti) stores one datetime per fact. A vague onset ("March 2023", "2023", "after
therapy start") must be imputed to a single day. Two common conventions are scored here on exactly the
test targets of §6.5, against the hidden true day:
  first day   the first day of the recorded range (the usual database convention, and our date-stamp KG)
  midpoint    the middle of the recorded range (the most favourable single day without extra data)
and compared with LatticeKG's practitioner-rule ranges (rule_ranges.pkl from rules_eval.py).
Measures: share of stored dates that are exactly right; share within 7 / 30 days; mean absolute error in
days; share of facts stated with day precision that are wrong ('false precision'); coverage and interval
score (a single day is a zero-width range). Writes results/pointkg.json.
"""
import json
import numpy as np, pandas as pd
from common import CFG, PROC, RES, log

A = CFG["alpha"]


def iscore(l, u, y, w0):
    return ((u - l) + (2 / A) * np.maximum(l - y, 0) + (2 / A) * np.maximum(y - u, 0)) / np.maximum(w0, 1)


def point_metrics(p, y, w0, lo, hi):
    err = np.abs(p - y)
    return dict(exact_day_right=round(float((err == 0).mean()), 4), within_7_days=round(float((err <= 7).mean()), 4),
                within_30_days=round(float((err <= 30).mean()), 4), mean_abs_error_days=round(float(err.mean()), 1),
                stated_with_day_precision=1.0, false_precision=round(float((err > 0).mean()), 4),
                interval_score=round(float(iscore(p, p, y, w0).mean()), 3))


def range_metrics(l, u, y, w0):
    mid = (l + u) / 2; inside = (l <= y) & (y <= u)
    return dict(truth_inside_range=round(float(inside.mean()), 4), mean_width_days=round(float((u - l).mean()), 1),
                mean_abs_error_of_midpoint_days=round(float(np.abs(mid - y).mean()), 1),
                stated_with_day_precision=round(float(((u - l) == 0).mean()), 4),
                false_precision=round(float((((u - l) == 0) & ~inside).mean()), 4),
                interval_score=round(float(iscore(l, u, y, w0).mean()), 3))


if __name__ == "__main__":
    B = pd.read_pickle(PROC / "benchmark.pkl"); T = B["targets"]
    try:
        keep = set(pd.read_pickle(PROC / "eval_targets.pkl")); T = T[T.primaryid.isin(keep)]
    except FileNotFoundError:
        pass
    T = T[T.split == "test"].copy()
    RR = pd.read_pickle(PROC / "rule_ranges.pkl")
    rr = pd.DataFrame(dict(primaryid=RR["pid"], rlo=RR["lo"], rhi=RR["hi"]))
    T = T.merge(rr, on="primaryid", how="left")
    out = {"setup": dict(test_reports=int(len(T)), note="same hidden-onset targets as the narrowing benchmark (§6.5)")}
    def block(D):
        y, lo, hi = D.truth.to_numpy(float), D.lo.to_numpy(float), D.hi.to_numpy(float); w0 = hi - lo
        res = {"ordinary KG, first day of the range": point_metrics(lo, y, w0, lo, hi),
               "ordinary KG, midpoint of the range": point_metrics(np.floor((lo + hi) / 2), y, w0, lo, hi),
               "LatticeKG, recorded range (no narrowing)": range_metrics(lo, hi, y, w0)}
        ok = D.rlo.notna().to_numpy()
        if ok.any():
            res["LatticeKG, practitioner rule"] = range_metrics(D.rlo.to_numpy(float)[ok], D.rhi.to_numpy(float)[ok], y[ok], w0[ok])
        return res
    out["all"] = block(T)
    out["by_how_recorded"] = {k: block(g) for k, g in T.groupby("kind")}
    json.dump(out, open(RES / "pointkg.json", "w"), indent=1)
    log(json.dumps(out["all"], indent=1))
