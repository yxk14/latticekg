"""Stage 6: question answering on real FAERS data — LatticeKG vs date-stamp KG vs static KG.

QA-A  "As of date t, had FDA received any report of reaction R with drug D?"
      Traps: the reaction happened before t but was reported after t. A valid-time-only system leaks.
QA-B  "Did the reaction start within W days of therapy start?" on coarsened test targets
      (three-valued from the lattice; also after model refinement, labeled as a prediction).
QA-C  "As of date t, was case C reported as fatal?" for cases whose fatal outcome arrived in a
      follow-up version. Bi-temporal versions vs 'latest version' systems.
"""
import json, random
from collections import defaultdict
import numpy as np, pandas as pd
from common import CFG, PROC, RES, log

rng = random.Random(0)


def signal_pairs(r):
    """Per (drug, reaction) pair: the first FDA receipt of a report version that LISTS the reaction (a reaction
    added in a follow-up counts from the follow-up's receipt, not from the case's initial receipt), and the
    earliest onset day a date-stamp KG would store. All reactions of every version are used."""
    r = r.sort_values(["caseid", "version"])
    latest = r.drop_duplicates("caseid", keep="last").set_index("caseid")
    on = pd.Series([o[0] if isinstance(o, tuple) else i for o, i in zip(latest.onset, latest.init)], index=latest.index)
    e = r[["caseid", "drug", "fda", "pts", "primaryid", "version"]].explode("pts").dropna(subset=["pts"])
    e["pts"] = e.pts.astype("category"); e["drug"] = e.drug.astype("category")
    e = e.sort_values(["fda", "version"]).drop_duplicates(["caseid", "pts"], keep="first")      # first version listing it
    e["on"] = e.caseid.map(on)
    g = e.sort_values("fda").groupby(["drug", "pts"], sort=False, observed=True)
    P = g.agg(first_rec=("fda", "min"), first_on=("on", "min"), first_pid=("primaryid", "first"),
              first_case=("caseid", "first"), n_cases=("caseid", "nunique")).reset_index()
    return P


def qa_signal(r):
    P = signal_pairs(r)
    P["drug"] = P.drug.astype(str); P["pts"] = P.pts.astype(str)
    P = P.sample(frac=1.0, random_state=0).head(CFG["qa"]["n_signal_items"]).reset_index(drop=True)
    res, items = {}, []
    for name, stress in (("natural", False), ("stress (half the items forced into the gap)", True)):
        rr = random.Random(0 if not stress else 1); rows = []
        for x in P.itertuples():
            fo, fr = int(x.first_on), int(x.first_rec)
            if stress and fo < fr and rr.random() < 0.5:
                t = rr.randint(fo, fr - 1)                       # deliberately inside the gap
            else:                                               # natural: any date around the first report
                t = rr.randint(min(fo, fr) - 365, fr + 365)
            gold = fr <= t
            rows.append(dict(set=name, drug=x.drug, pt=x.pts, t=t, first_on=fo, first_rec=fr, first_pid=x.first_pid,
                             first_case=x.first_case, gold=gold, trap=(fo <= t and not gold),
                             lattice=fr <= t, datestamp=fo <= t, static=True))
        D = pd.DataFrame(rows); items.append(D)
        acc = lambda d, m: round(float((d[m] == d.gold).mean()), 4) if len(d) else None
        res[name] = {"items": int(len(D)), "trap_rate": round(float(D.trap.mean()), 4)}
        for m in ("lattice", "datestamp", "static"):
            res[name][m] = {"accuracy_all": acc(D, m), "accuracy_traps": acc(D[D.trap], m)}
    res["note"] = "v2: a reaction counts as received when the first report version listing it was received"
    pd.concat(items).to_pickle(PROC / "qa_items_A.pkl")
    return res


def qa_fatal(r):
    items = []
    multi = r.groupby("caseid").agg(n=("version", "size"), f=("fatal", "any"))
    keep = multi[(multi.n > 1) & multi.f].index
    for cid, g in r[r.caseid.isin(keep)].sort_values("version").groupby("caseid"):
        if len(g) < 2 or not g.fatal.iloc[-1] or g.fatal.iloc[0]:
            continue
        first_fatal = g[g.fatal].fda.min(); first = g.fda.min()
        if not (first < first_fatal):
            continue
        t = rng.randint(int(first), int(first_fatal) - 1)          # fatal outcome not yet reported at t
        known = g[g.fda <= t]
        gold = bool(known.fatal.iloc[-1]) if len(known) else False
        items.append(dict(caseid=cid, t=t, first=int(first), first_fatal=int(first_fatal),
                          gold=gold, lattice=gold, latest=bool(g.fatal.iloc[-1])))
    D = pd.DataFrame(items)
    D.to_pickle(PROC / "qa_items_C.pkl")
    if D.empty:
        return {"items": 0}
    return {"items": int(len(D)), "lattice_bitemporal_accuracy": round(float((D.lattice == D.gold).mean()), 4),
            "latest_version_accuracy (date-stamp and static)": round(float((D.latest == D.gold).mean()), 4)}


def latency_table(T):
    tr = T[T.split == "train"]; by_pair = defaultdict(list); by_drug = defaultdict(list); allv = []
    for x in tr.itertuples():
        l = x.truth - x.start; pt = x.pts[0] if len(x.pts) else ""
        by_pair[(x.drug, pt)].append(l); by_drug[x.drug].append(l); allv.append(l)
    return {k: np.sort(v) for k, v in by_pair.items()}, {k: np.sort(v) for k, v in by_drug.items()}, np.sort(allv)


def p_prior(x, cut, tables):
    """P(onset <= cut | onset in [lo, hi]) from the empirical latency distribution (train split only)."""
    pair, drug, allv = tables; pt = x.pts[0] if len(x.pts) else ""
    lo, hi = x.sym_lo - x.start, x.sym_hi - x.start; c = cut - x.start
    for v in (pair.get((x.drug, pt)), drug.get(x.drug), allv):
        if v is None:
            continue
        inr = v[(v >= lo) & (v <= hi)]
        if len(inr) >= 10:
            return float((inr <= c).mean())
    return (cut - x.sym_lo + 1) / (x.sym_hi - x.sym_lo + 1)


def p_refined(l, u, cut, cover):
    """Probability from a calibrated prediction interval: 'cover' of the mass inside [l, u] (uniform),
    the rest split equally into the two tails."""
    tail = (1 - cover) / 2
    if u <= l:
        return 1.0 - tail if l <= cut else tail
    return tail + cover * min(max((cut - l + 1) / (u - l + 1), 0.0), 1.0)


def qa_window(T, preds, soft=None):
    W = CFG["qa"]["onset_window_days"]; te = T[T.split == "test"]; rows = []
    pp, q = preds if preds else (None, 1.0); tables = latency_table(T); cover = 1 - CFG["alpha"]
    for x in te.itertuples():
        cut = x.start + W; gold = x.truth <= cut
        lo, hi = x.sym_lo, x.sym_hi
        v = "yes" if hi <= cut else ("no" if lo > cut else "possible")
        pu = 1.0 if v == "yes" else 0.0 if v == "no" else (cut - lo + 1) / (hi - lo + 1)
        pe = 1.0 if v == "yes" else 0.0 if v == "no" else p_prior(x, cut, tables)
        row = dict(primaryid=x.primaryid, caseid=x.caseid, kind=x.kind, lo=x.lo, hi=x.hi, start=x.start, truth=x.truth, cut=cut,
                   gold=gold, v=v, pu=pu, pe=pe, ds=x.lo <= cut)       # date-stamp: forced first day
        if soft is not None and x.primaryid in soft:   # restored report-date axiom + soft 'after start'
            slo, shi = soft[x.primaryid]
            vs = "yes" if shi <= cut else ("no" if slo > cut else "possible")
            row["vs"] = vs
            row["ps"] = 1.0 if vs == "yes" else 0.0 if vs == "no" else p_prior(x._replace(sym_lo=slo, sym_hi=shi), cut, tables)
        if pp is not None and x.primaryid in pp:
            c, r = pp[x.primaryid]; l, u = max(lo, c - q * r), min(hi, c + q * r)
            row["pr"] = 1.0 if v == "yes" else 0.0 if v == "no" else p_refined(l, u, cut, cover)
        rows.append(row)
    D = pd.DataFrame(rows); D.to_pickle(PROC / "qa_items_B.pkl")
    dfn = D[D.v != "possible"]; pos = D[D.v == "possible"]
    acc = lambda p: round(float(((p >= 0.5) == D.gold).mean()), 4)
    brier = lambda p: round(float(((p - D.gold) ** 2).mean()), 4)
    out = {"items": int(len(D)), "window_days": W,
           "share_definite_from_lattice": round(float(len(dfn) / len(D)), 4),
           "definite_answers_accuracy": round(float(((dfn.v == "yes") == dfn.gold).mean()), 4) if len(dfn) else None,
           "date-stamp (forced first day)": {"accuracy": acc(D.ds.astype(float)), "brier": brier(D.ds.astype(float))},
           "lattice + uniform p": {"accuracy": acc(D.pu), "brier": brier(D.pu)},
           "lattice + empirical-latency p": {"accuracy": acc(D.pe), "brier": brier(D.pe)}}
    if "ps" in D:
        ds_ = D[D.vs.notna()]; dd = ds_[ds_.vs != "possible"]
        out["soft axioms + empirical-latency p"] = {
            "accuracy": round(float(((ds_.ps >= 0.5) == ds_.gold).mean()), 4), "brier": round(float(((ds_.ps - ds_.gold) ** 2).mean()), 4),
            "share_definite": round(float(len(dd) / len(ds_)), 4),
            "definite_accuracy": round(float(((dd.vs == "yes") == dd.gold).mean()), 4) if len(dd) else None}
    if "pr" in D:
        out["lattice + refined interval p (prediction)"] = {"accuracy": acc(D.pr), "brier": brier(D.pr)}
    out["note"] = "Definite answers come from the lattice alone; 'possible' items get a probability. Brier: lower is better."
    return out


if __name__ == "__main__":
    B = pd.read_pickle(PROC / "benchmark.pkl")
    T = B["targets"]; T["sym_lo"], T["sym_hi"] = T.lo, np.minimum(T.hi, T.init)   # same axiom set as stage 5
    try:                                            # same target subset as stage 5
        keep = set(pd.read_pickle(PROC / "eval_targets.pkl")); B["targets"] = T[T.primaryid.isin(keep)].copy()
    except FileNotFoundError:
        B["targets"] = T
    try:
        RR = pd.read_pickle(PROC / "rule_ranges.pkl"); SOFT = dict(zip(RR["pid"], zip(RR["lo_s"], RR["hi_s"])))
    except FileNotFoundError:
        SOFT = None
    try:
        P = pd.read_pickle(PROC / "narrowing_preds.pkl").get("SSM + ontology gating")
    except FileNotFoundError:
        P = None
    res = {"QA-A signal known as of t": qa_signal(B["reports"]),
           "QA-B onset within window": qa_window(B["targets"], P, SOFT),
           "QA-C fatal as of t": qa_fatal(B["reports"])}
    json.dump(res, open(RES / "qa.json", "w"), indent=1)
    log(json.dumps(res, indent=1))
