"""Stage 8b: real FAERS cases drawn as LatticeKG graphs.

Picks three real cases and one real drug neighbourhood from the processed FAERS data and writes
  results/case_examples.json   the selected cases as plain data (send this file back for the report)
  results/case_graphs.html     the same cases drawn as SVG figures; open it in a browser
Case types:
  A  fatal outcome reported only in a follow-up version, onset known to the month   (bi-temporal)
  B  one version, exact onset and therapy start, several reactions                   (exact facts)
  C  no onset date at all: only a relative bound (after therapy start, before receipt) (relative)
Run on its own:  python3 visualize_cases.py   (a few minutes; it loads the benchmark)
"""
import json, random
import pandas as pd
from common import PROC, RES, to_date, log
from viz_render import render_case, render_drug, render_schema

SLACK = 22


def bound(b, level=None):
    if not isinstance(b, tuple):
        return None
    lo, hi, lv, gran = b
    if lv == "E":
        e = to_date(lo)
    elif gran == "month":
        e = to_date(lo)[:7]
    elif gran == "year":
        e = to_date(lo)[:4]
    else:
        e = f"[{to_date(lo)}..{to_date(hi)}]"
    return dict(lo=int(lo), hi=int(hi), level=lv, edtf=e + "/")


def case_dict(cid, g, rx, atc):
    g = g.sort_values("version"); x = g.iloc[-1]
    on = bound(x.onset)
    if on is None:                                   # relative bound from the other dates
        hi = int(min(x.init, x.rept)) if pd.notna(x.rept) else int(x.init)
        lo = int(x.start[0] - SLACK) if isinstance(x.start, tuple) else None
        on = dict(lo=lo, hi=hi, level="R", edtf=(f"[{to_date(lo)}..{to_date(hi)}]/" if lo is not None else f"[..{to_date(hi)}]/"))
    first = {}
    for v in g.itertuples():
        for p in v.pts:
            first.setdefault(p, to_date(v.fda))
    fatal = g[g.fatal]
    return dict(caseid=str(cid), drug=x.drug, rxcui=rx.get(x.drug), atc=atc.get(x.drug), init=int(x.init),
                start=bound(x.start), onset=on,
                pts=[dict(name=p, first_recorded=first[p]) for p in x.pts],
                versions=[dict(version=int(v.version), primaryid=str(v.primaryid), fda=to_date(v.fda), fda_n=int(v.fda),
                               fatal=bool(v.fatal), pts=list(v.pts)) for v in g.itertuples()],
                fatal_first=to_date(fatal.fda.min()) if len(fatal) else None,
                fatal_first_n=int(fatal.fda.min()) if len(fatal) else None)


def pick(cands, n_pts, rng):
    for lo_, hi_ in (n_pts, (1, 6)):
        c = cands[cands.npts.between(lo_, hi_)]
        if len(c):
            return c.index[rng.randrange(len(c))]
    return None


if __name__ == "__main__":
    rng = random.Random(7)
    B = pd.read_pickle(PROC / "benchmark.pkl"); r = B["reports"]
    atc = (B.get("enrich") or {}).get("atc") or {}
    try:
        rx = json.load(open(PROC / "rxcui.json"))
    except FileNotFoundError:
        rx = {}
    r = r.sort_values(["caseid", "version"])
    agg = r.groupby("caseid").agg(nver=("version", "size"), fatal_first=("fatal", "first"), fatal_last=("fatal", "last"))
    last = r.drop_duplicates("caseid", keep="last").set_index("caseid")
    agg["lv"] = last.onset.map(lambda b: b[2] if isinstance(b, tuple) else "U")
    agg["gran"] = last.onset.map(lambda b: b[3] if isinstance(b, tuple) else "")
    agg["startE"] = last.start.map(lambda b: isinstance(b, tuple) and b[2] == "E")
    agg["npts"] = last.pts.map(len)
    agg["onset_after_start"] = [isinstance(o, tuple) and isinstance(s, tuple) and o[0] >= s[0] for o, s in zip(last.onset, last.start)]
    sel = {}
    A = agg[(agg.nver >= 2) & ~agg.fatal_first & agg.fatal_last & (agg.gran == "month") & agg.startE]
    if not len(A):
        A = agg[(agg.nver >= 2) & ~agg.fatal_first & agg.fatal_last]
    sel["A"] = pick(A, (2, 4), rng)
    sel["B"] = pick(agg[(agg.nver == 1) & (agg.lv == "E") & agg.startE & agg.onset_after_start], (2, 4), rng)
    sel["C"] = pick(agg[(agg.lv == "U") & agg.startE], (1, 3), rng)
    titles = {"A": "Case A: fatal outcome known only from a follow-up report; onset known to the month",
              "B": "Case B: exact onset and therapy start, several reactions",
              "C": "Case C: no onset date at all; the lattice keeps a relative bound"}
    cases = {k: case_dict(cid, r[r.caseid == cid], rx, atc) for k, cid in sel.items() if cid is not None}
    # drug neighbourhood: the most-reported drug
    d = last.drug.value_counts().index[0]
    ld = last[last.drug == d]
    e = ld[["pts", "onset"]].explode("pts").dropna(subset=["pts"])
    e["lv"] = e.onset.map(lambda b: b[2] if isinstance(b, tuple) else "R")
    tab = e.groupby("pts").lv.agg(["size", lambda s: (s == "E").mean(), lambda s: (s == "G").mean(), lambda s: (s == "R").mean()])
    tab.columns = ["cases", "E", "G", "R"]; tab = tab.sort_values("cases", ascending=False).head(10)
    allv = e.lv.value_counts(normalize=True).to_dict()
    drug = dict(drug=d, rxcui=rx.get(d), atc=atc.get(d), cases=int(len(ld)), edges=int(len(e)),
                level_share={k: float(allv.get(k, 0)) for k in "EGR"},
                reactions=[dict(name=n, cases=int(t.cases), level_share=dict(E=float(t.E), G=float(t.G), R=float(t.R))) for n, t in tab.iterrows()])
    out = dict(cases=cases, titles=titles, drug=drug)
    json.dump(out, open(RES / "case_examples.json", "w"), indent=1, default=str)
    parts = ["<!doctype html><meta charset='utf-8'><title>LatticeKG: real FAERS cases</title>",
             "<body style='font-family:Inter,Helvetica,Arial,sans-serif;max-width:800px;margin:24px auto'>",
             "<h2>LatticeKG: real FAERS cases as graphs</h2>"]
    try:
        parts.append("<h3>The exported graph (schema with real counts)</h3>" + render_schema(json.load(open(RES / "kg_metrics.json"))))
    except FileNotFoundError:
        pass
    for k, c in cases.items():
        parts.append(f"<h3>{titles[k]}</h3>" + render_case(c))
    parts.append(f"<h3>Drug neighbourhood: {drug['drug']}</h3>" + render_drug(drug))
    (RES / "case_graphs.html").write_text("".join(parts) + "</body>")
    log(f"cases {', '.join(f'{k}={v}' for k, v in sel.items())}; drug {d}")
    log("results/case_examples.json and results/case_graphs.html written (open the .html in a browser)")
