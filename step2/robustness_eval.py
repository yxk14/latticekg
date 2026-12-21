"""Stage 6c (no training): robustness to wrong dates.

Inject errors into the recorded onset dates of the test reports and compare what each system does with them:
  date-stamp KG   stores one day (first day of the recorded range) and answers from it; no checks.
  lattice, no guard   stores the recorded range as given (three-valued answers + onset-delay probability).
  LatticeKG (guard)   joins the recorded range with what the other facts imply (onset >= therapy start + soft
                  slack, onset <= FDA receipt, onset <= report date). An empty join is a CONFLICT: the onset fact is
                  flagged for review and the answer falls back to the range the other facts allow.
Error types (each corrupted report gets one, uniformly):
  year_typo        range shifted by +/-365 days
  month_typo       range shifted by +/-30k days, k = 1..11
  small_shift      range shifted by +/-1..20 days (mostly undetectable by design; reported honestly)
  false_precision  a month/quarter/year/relative range stored as an exact day (its first day)
  fabricated_day   an exact day drawn from [therapy start - 365, receipt + 30]
Question: "Did the reaction start within 30 days of therapy start?" (QA-B). Error rates 0-30%, 3 seeds.
Writes results/robustness.json.
"""
import json
import numpy as np, pandas as pd
from common import CFG, PROC, RES, log

RATES = (0.0, 0.05, 0.10, 0.20, 0.30)
TYPES = ("year_typo", "month_typo", "small_shift", "false_precision", "fabricated_day")
SEEDS = (0, 1, 2)


def load():
    B = pd.read_pickle(PROC / "benchmark.pkl"); T = B["targets"].copy()
    try:
        keep = set(pd.read_pickle(PROC / "eval_targets.pkl")); T = T[T.primaryid.isin(keep)].copy()
    except FileNotFoundError:
        log("eval_targets.pkl not found: using all targets")
    rept = B["reports"].drop_duplicates("primaryid").set_index("primaryid").rept
    T["rept"] = T.primaryid.map(rept)
    return T


class Latency:
    """Empirical onset-delay distribution from the training split, with per-pair -> per-drug -> global backoff."""
    def __init__(self, tr):
        lat = (tr.truth - tr.start).to_numpy(float); pt = tr.pts.map(lambda v: v[0] if len(v) else "").to_numpy()
        self.pair, self.drug = {}, {}
        for (d, p), g in pd.DataFrame(dict(d=tr.drug.to_numpy(), p=pt, l=lat)).groupby(["d", "p"]):
            self.pair[(d, p)] = np.sort(g.l.to_numpy())
        for d, g in pd.DataFrame(dict(d=tr.drug.to_numpy(), l=lat)).groupby("d"):
            self.drug[d] = np.sort(g.l.to_numpy())
        self.all = np.sort(lat)

    def p(self, drug, pt, lo, hi, cut):
        """P(onset <= cut | onset in [lo, hi]), all in days relative to therapy start."""
        for v in (self.pair.get((drug, pt)), self.drug.get(drug), self.all):
            if v is None:
                continue
            a, b = np.searchsorted(v, lo, "left"), np.searchsorted(v, hi, "right")
            if b - a >= 10:
                return float(np.searchsorted(v[a:b], cut, "right") / (b - a))
        return min(max((cut - lo + 1) / (hi - lo + 1), 0.0), 1.0)


def corrupt(T, rate, rng):
    lo, hi, lvl = T.lo.to_numpy(float).copy(), T.hi.to_numpy(float).copy(), T.level.to_numpy(object).copy()
    n = len(T); bad = rng.random(n) < rate; typ = np.full(n, "", object)
    typ[bad] = rng.choice(TYPES, bad.sum())
    sgn = rng.choice([-1, 1], n)
    for i in np.flatnonzero(bad):
        t = typ[i]
        if t == "year_typo":
            lo[i] += 365 * sgn[i]; hi[i] += 365 * sgn[i]
        elif t == "month_typo":
            k = 30 * rng.integers(1, 12) * sgn[i]; lo[i] += k; hi[i] += k
        elif t == "small_shift":
            k = rng.integers(1, 21) * sgn[i]; lo[i] += k; hi[i] += k
        elif t == "false_precision":
            hi[i] = lo[i]; lvl[i] = "E"
        else:
            d = rng.integers(int(T.start.iloc[i]) - 365, int(T.init.iloc[i]) + 31); lo[i] = hi[i] = d; lvl[i] = "E"
    return lo, hi, lvl, bad, typ


def answer(lo, hi, cut, lat, x):
    """Three-valued answer with probability for 'onset <= cut'."""
    if hi <= cut:
        return 1.0, True
    if lo > cut:
        return 0.0, True
    return lat.p(x.drug, x.pts[0] if len(x.pts) else "", lo - x.start, hi - x.start, cut - x.start), False


def run(T, lat, slack, rate, seed):
    rng = np.random.default_rng(seed)
    lo, hi, lvl, bad, typ = corrupt(T, rate, rng)
    W = int(CFG["qa"]["onset_window_days"])
    wlo = T.start.to_numpy(float) + slack
    whi = np.minimum(T.init.to_numpy(float), np.where(T.rept.notna(), T.rept.astype(float), np.inf))
    jlo, jhi = np.maximum(lo, wlo), np.minimum(hi, whi)
    flag = jhi < jlo                                                    # empty join = conflict
    rows = []
    for i, x in enumerate(T.itertuples()):
        cut = x.start + W; gold = x.truth <= cut
        ds = 1.0 if lo[i] <= cut else 0.0                                # date-stamp: first day, always definite
        pn, dn = answer(lo[i], hi[i], cut, lat, x)                       # lattice without guard
        if flag[i]:
            pg, dg = answer(wlo[i], whi[i], cut, lat, x)                 # conflict: fall back to the other facts
            gl, gh = wlo[i], whi[i]
        else:
            pg, dg = answer(jlo[i], jhi[i], cut, lat, x); gl, gh = jlo[i], jhi[i]
        rows.append((gold, ds, pn, dn, pg, dg, lo[i] <= x.truth <= hi[i], gl <= x.truth <= gh))
    D = pd.DataFrame(rows, columns=["gold", "ds", "pn", "dn", "pg", "dg", "cov_n", "cov_g"])
    D["bad"], D["typ"], D["flag"] = bad, typ, flag

    def sysm(p, definite):
        wrong_def = definite & ((p >= 0.5) != D.gold)
        return dict(accuracy=float(((p >= 0.5) == D.gold).mean()), brier=float(((p - D.gold) ** 2).mean()),
                    confidently_wrong=float(wrong_def.mean()),
                    confidently_wrong_on_corrupted=float(wrong_def[D.bad].mean()) if D.bad.any() else 0.0)
    out = {"date-stamp KG": sysm(D.ds, pd.Series(True, index=D.index)),
           "lattice, no guard": sysm(D.pn, D.dn), "LatticeKG (guard)": sysm(D.pg, D.dg)}
    out["LatticeKG (guard)"]["truth_inside_stored_range"] = float(D.cov_g.mean())
    out["lattice, no guard"]["truth_inside_stored_range"] = float(D.cov_n.mean())
    out["guard"] = dict(flagged_share=float(D.flag.mean()),
                        detection_rate=float(D.flag[D.bad].mean()) if D.bad.any() else None,
                        false_alarm_rate=float(D.flag[~D.bad].mean()),
                        precision=float(D.bad[D.flag].mean()) if D.flag.any() else None,
                        detection_by_type={t: float(D.flag[D.typ == t].mean()) for t in TYPES if (D.typ == t).any()})
    return out


def mean_over(rs):
    if isinstance(rs[0], dict):
        return {k: mean_over([r[k] for r in rs]) for k in rs[0]}
    v = [r for r in rs if r is not None]
    return round(float(np.mean(v)), 4) if v else None


if __name__ == "__main__":
    T = load(); lat = Latency(T[T.split == "train"])
    ca = T[T.split == "calib"]; dc = (ca.truth - ca.start).to_numpy()
    slack = min(0.0, max(float(np.quantile(dc, 0.01)), -60.0)) if len(dc) else -30.0
    Tt = T[T.split == "test"].reset_index(drop=True)
    log(f"robustness: {len(Tt)} test reports, soft slack {slack:.0f} days, rates {RATES}, seeds {SEEDS}")
    res = {"setup": dict(test_reports=int(len(Tt)), soft_slack_days=slack, error_rates=list(RATES), seeds=list(SEEDS),
                         error_types=list(TYPES), window_days=CFG["qa"]["onset_window_days"])}
    for r in RATES:
        res[f"error rate {int(r * 100)}%"] = mean_over([run(Tt, lat, slack, r, s) for s in SEEDS])
        g = res[f"error rate {int(r * 100)}%"]
        log(f"rate {r:.2f}: date-stamp acc {g['date-stamp KG']['accuracy']}, guard acc {g['LatticeKG (guard)']['accuracy']}, "
            f"detect {g['guard']['detection_rate']}, false alarm {g['guard']['false_alarm_rate']}")
    json.dump(res, open(RES / "robustness.json", "w"), indent=1)
    log("results/robustness.json written")
