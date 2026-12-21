"""Stage 4: turn parsed FAERS tables into (a) lattice-annotated reports, (b) real-data lattice
statistics, (c) the date-narrowing benchmark (exact onset dates coarsened, truth hidden), and
(d) per-drug event streams ordered by RECORDED time (FDA receipt), with label revisions as end events."""
import json, random, collections
import numpy as np, pandas as pd
from common import CFG, PROC, RES, parse_partial, quarter_range, month_range, year_range, iso_day, log

rng = random.Random(0)


DELETED = {"cases": 0, "versions": 0}


def load():
    t = {k: pd.read_pickle(PROC / f"{k}.pkl") for k in ("demo", "drug", "reac", "ther", "outc")}
    for k in t:
        t[k] = t[k].drop_duplicates()
    try:                                   # drop cases the FDA has deleted (deleted_cases.py)
        dele = set(json.load(open(PROC / "deleted_cases.json"))["deleted_caseids"])
    except FileNotFoundError:
        dele = set()
    if dele:
        cid = t["demo"].caseid.astype(str).str.strip().str.lstrip("0")
        gone = set(t["demo"].primaryid[cid.isin(dele)])
        DELETED.update(cases=int(cid[cid.isin(dele)].nunique()), versions=len(gone))
        for k in t:
            t[k] = t[k][~t[k].primaryid.isin(gone)]
        log(f"removed {DELETED['cases']:,} deleted cases ({DELETED['versions']:,} report versions)")
    return t


def build_reports(t):
    demo = t["demo"].drop_duplicates("primaryid")
    drug = t["drug"]; ps = drug[drug.role_cod.str.upper().eq("PS")].drop_duplicates("primaryid")
    ps = ps[["primaryid", "drug_seq", "prod_ai_n"]].rename(columns={"prod_ai_n": "drug"})
    ther = t["ther"].drop_duplicates(["primaryid", "dsg_drug_seq"]).rename(columns={"dsg_drug_seq": "drug_seq"})
    m = demo.merge(ps, on="primaryid").merge(ther[["primaryid", "drug_seq", "start_dt", "end_dt"]], on=["primaryid", "drug_seq"], how="left")
    reac = t["reac"].assign(pt=t["reac"].pt.astype(str).str.strip().str.lower())
    reac = reac[reac.pt.ne("nan")].groupby("primaryid").pt.apply(lambda s: sorted(set(s)))
    fatal = set(t["outc"][t["outc"].outc_cod.astype(str).str.upper().eq("DE")].primaryid)
    init = m.init_fda_dt.map(parse_partial); fda = m.fda_dt.map(parse_partial); rept = m.rept_dt.map(parse_partial)
    r = pd.DataFrame(dict(
        primaryid=m.primaryid, caseid=m.caseid,
        version=pd.to_numeric(m.caseversion, errors="coerce").fillna(1).astype(int),
        drug=m.drug.fillna("unknown"),
        init=[x[0] if x and x[2] == "E" else None for x in init],
        fda=[(y or x or (None,))[0] for x, y in zip(init, fda)],
        rept=[x[1] if x else None for x in rept],
        onset=m.event_dt.map(parse_partial), start=m.start_dt.map(parse_partial), end=m.end_dt.map(parse_partial),
        pts=m.primaryid.map(reac).map(lambda v: v if isinstance(v, list) else []),
        fatal=m.primaryid.isin(fatal), age=m.age, sex=m.sex.astype(str).str.upper().str[:1], quarter=m.quarter))
    r = r[r.init.notna()].copy(); r["init"] = r.init.astype(int)
    return r


def lattice_stats(r):
    latest = r.sort_values("version").groupby("caseid").tail(1)
    def lvl(x):
        return "U" if x is None or (isinstance(x, float)) else x[3]
    s = {"cases": int(len(latest)), "report_versions": int(len(r)),
         "onset_granularity": collections.Counter(lvl(x) for x in latest.onset),
         "therapy_start_granularity": collections.Counter(lvl(x) for x in latest.start),
         "cases_with_followups": int((r.groupby("caseid").size() > 1).sum())}
    s = {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in s.items()}
    tot = sum(s["onset_granularity"].values())
    s["onset_share"] = {k: round(v / tot, 4) for k, v in s["onset_granularity"].items()}
    return s


def coarsen(onset_day, start_day, init_day):
    u = rng.random(); c = CFG["coarsen"]
    if u < c["month"]:
        lo, hi = month_range(onset_day); kind, lvl = "month", "G"
    elif u < c["month"] + c["quarter"]:
        lo, hi = quarter_range(onset_day); kind, lvl = "quarter", "G"
    elif u < c["month"] + c["quarter"] + c["year"]:
        lo, hi = year_range(onset_day); kind, lvl = "year", "G"
    else:  # relative: 'after therapy start', bounded by receipt
        lo, hi = start_day, init_day; kind, lvl = "relative", "R"
    return lo, hi, kind, lvl


def targets(r):
    latest = r.sort_values("version").groupby("caseid").tail(1)
    ok = latest[latest.onset.map(lambda x: isinstance(x, tuple) and x[2] == "E") &
                latest.start.map(lambda x: isinstance(x, tuple) and x[2] == "E")].copy()
    ok["onset_day"] = ok.onset.map(lambda x: x[0]); ok["start_day"] = ok.start.map(lambda x: x[0])
    ok = ok[(ok.onset_day <= ok.init) & (ok.onset_day - ok.start_day).between(-30, 3650)]
    out = []
    for _, x in ok.iterrows():
        lo, hi, kind, lvl = coarsen(x.onset_day, x.start_day, x.init)
        if hi <= lo:
            continue
        s_hi = min(hi, x.init)                                    # axiom: onset <= FDA receipt
        if pd.notna(x.rept) and x.rept >= lo:
            s_hi = min(s_hi, int(x.rept))                         # axiom: onset <= report date
        out.append(dict(primaryid=x.primaryid, caseid=x.caseid, drug=x.drug, pts=x.pts, fatal=x.fatal,
                        start=x.start_day, init=x.init, truth=x.onset_day, lo=lo, hi=hi, kind=kind, level=lvl,
                        sym_lo=lo, sym_hi=s_hi))
    T = pd.DataFrame(out)
    tr, ca = iso_day(CFG["split"]["train_until"]), iso_day(CFG["split"]["calib_until"])
    T["split"] = np.where(T.init <= tr, "train", np.where(T.init <= ca, "calib", "test"))
    return T


def streams(r, T, enrich):
    """One stream per drug, ordered by recorded time (receipt). Targets carry COARSENED onset."""
    tmap = T.set_index("primaryid")
    latest = r.sort_values("version").groupby("caseid").tail(1)
    S = {}
    for d, g in latest.sort_values("init").groupby("drug"):
        if len(g) > CFG["max_reports_per_drug"]:   # uniform subsample, keeps every period represented
            g = g.sample(n=CFG["max_reports_per_drug"], random_state=0).sort_values("init")
        ev = []
        for _, x in g.iterrows():
            if x.primaryid in tmap.index:
                t = tmap.loc[x.primaryid]; ob = (int(t.lo), int(t.hi), t.level)
            elif isinstance(x.onset, tuple):
                ob = (x.onset[0], x.onset[1], x.onset[2])
            else:
                ob = None
            sb = (x.start[0], x.start[1], x.start[2]) if isinstance(x.start, tuple) else None
            ev.append(dict(cls="FatalReport" if x.fatal else "Report", rec=int(x.init), onset=ob, start=sb,
                           pt=(x.pts[0] if x.pts else ""), pid=x.primaryid))
        for ds in (enrich.get("labels", {}).get(d) or []):
            ev.append(dict(cls="LabelRevision", rec=iso_day(ds), onset=None, start=None, pt="", pid=None))
        ev.sort(key=lambda e: (e["rec"], e["cls"] == "LabelRevision"))
        S[d] = ev
    return S


if __name__ == "__main__":
    t = load(); r = build_reports(t); log(f"{len(r)} report versions for {r.drug.nunique()} drugs")
    st = lattice_stats(r); st["deleted_cases_removed"] = dict(DELETED)
    json.dump(st, open(RES / "faers_lattice_stats.json", "w"), indent=1)
    log("real-data lattice stats:", st["onset_share"])
    T = targets(r); log(f"{len(T)} narrowing targets: " + str(T.split.value_counts().to_dict()))
    try:
        enrich = json.load(open(PROC / "enrichment.json"))
    except FileNotFoundError:
        enrich = {"atc": {}, "labels": {}}
    S = streams(r, T, enrich)
    pd.to_pickle(dict(reports=r, targets=T, streams=S, enrich=enrich), PROC / "benchmark.pkl")
    log("benchmark written to data/processed/benchmark.pkl")
