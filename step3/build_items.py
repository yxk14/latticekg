"""Stage S1: build the LLM question sets and render each question's retrieved facts in five representations.

Every representation gets the SAME retrieved facts (oracle retrieval of the relevant case or drug-reaction
pair), so differences between representations come from how time is stored, not from retrieval:

  text              raw report text, dates exactly as reported, FDA receipt dates included
  plain_kg          ordinary KG: one date per fact (first day of the reported range), no recorded time
  graphiti_ingest   Graphiti data model as usually deployed: valid_at = one datetime, created_at = loading time
  graphiti_receipt  Graphiti data model loaded carefully: created_at = FDA receipt of the report version
  latticekg         LatticeKG: as-of cut on recorded time, then ranges [lo, hi] with certainty levels

Question sets (all yes / no / possible):
  A   "As of t, had the FDA received any report of R with D?"         recorded time, leakage traps
  B   "Did R start within W days of starting D?"                       vague valid time
  C   "As of t, had case C been reported as fatal?" (balanced yes/no)  report versions
  N1  "Has R ever been reported with D?"                               non-temporal control
  N2  "Was case C reported as fatal in any version?"                   non-temporal control
Three paraphrase templates per set. Writes work/items.jsonl.
"""
import json, random
import numpy as np, pandas as pd
from common3 import CFG, PROC, WORK, to_date, month_name, log, save_json

R = random.Random(CFG["seed"])
REPS = ["text", "plain_kg", "graphiti_ingest", "graphiti_receipt", "latticekg"]
INGEST = CFG["graphiti_ingest_datetime"]
W = CFG["onset_window_days"]

TEMPLATES = {
    "A": ["As of {t}, had the FDA received any adverse event report of {R} with {D}?",
          "On {t}, would the FDA's database already have contained a report linking {D} to {R}?",
          "By the date {t}, was there at least one FAERS report of {R} in a patient taking {D}?"],
    "B": ["Did the {R} start within {W} days of starting {D}?",
          "Was the onset of {R} no more than {W} days after the patient began {D}?",
          "Is it true that {R} began within the first {W} days of {D} therapy?"],
    "C": ["As of {t}, had case {C} been reported to the FDA as fatal?",
          "On {t}, did the FDA's information about case {C} include a death?",
          "By {t}, was case {C} known to the FDA to have a fatal outcome?"],
    "N1": ["Has {R} ever been reported with {D}?",
           "Is there any FAERS report of {R} in a patient taking {D}?",
           "Do the reports include at least one case of {R} with {D}?"],
    "N2": ["Was case {C} reported as fatal in any version of its report?",
           "Did any report version of case {C} record a death?",
           "Is case {C} a fatal case?"],
}

LEGEND = {
    "text": "Facts are excerpts of FAERS report text. Dates are written exactly as the reporter gave them. "
            "'Received by FDA' is the date the FDA received that report version.",
    "plain_kg": "Facts are knowledge-graph edges. Each edge carries one date (the date of the event).",
    "graphiti_ingest": "Facts are knowledge-graph edges in the Graphiti temporal model. valid_at / invalid_at: when the fact "
                       "became true / stopped being true in the world. created_at: when the edge was added to the graph.",
    "graphiti_receipt": "Facts are knowledge-graph edges in the Graphiti temporal model. valid_at / invalid_at: when the fact "
                        "became true / stopped being true in the world. created_at: when the edge was added to the graph.",
    "latticekg": "Facts are LatticeKG edges. A date range [a .. b] means the event happened on some day in that range; "
                 "level E = exact day, G = calendar unit (month, quarter or year), R = bounded only by other events. "
                 "recorded_at is the date the FDA received the report version that stated the fact. When a question asks "
                 "'as of' a date, only facts recorded on or before that date are shown (the as-of cut).",
}


# ------------------------------------------------------------------ date rendering
def raw_date(lo, hi, kind, start=None):
    """How a reporter would have written the date."""
    if kind in ("day", "E") or lo == hi:
        return to_date(lo)
    if kind == "month":
        return month_name(lo)
    if kind == "quarter":
        m = int(to_date(lo)[5:7]); return f"Q{(m - 1) // 3 + 1} {to_date(lo)[:4]}"
    if kind == "year":
        return to_date(lo)[:4]
    return "not given (after therapy start)"


def rng_str(lo, hi, level):
    return f"[{to_date(lo)} .. {to_date(hi)}] level {level}" if lo != hi else f"{to_date(lo)} level E"


def fact_lines(facts, rep, cut=None):
    """facts: dicts with s, r, o, lo, hi, level, kind, rec (FDA receipt day), pid, version."""
    out = []
    if rep == "latticekg" and cut is not None:
        facts = [f for f in facts if f["rec"] <= cut]
        if not facts:
            return [f"(no facts recorded on or before {to_date(cut)})"]
    first = {}
    for f in sorted(facts, key=lambda f: f["rec"]):                   # first FDA receipt that stated each edge
        first.setdefault((f["s"], f["r"], f["o"]), f["rec"])
    if rep in ("plain_kg", "graphiti_ingest", "graphiti_receipt"):      # these keep one edge per (s, r, o)
        seen, keep = set(), []
        for f in sorted(facts, key=lambda f: -f["version"]):          # latest version wins
            k = (f["s"], f["r"], f["o"])
            if k not in seen:
                seen.add(k); keep.append(f)
        facts = sorted(keep, key=lambda f: first[(f["s"], f["r"], f["o"])])
    if rep == "latticekg":                                            # restated facts are joined, not duplicated
        merged = {}
        for f in sorted(facts, key=lambda f: f["rec"]):
            k = (f["s"], f["r"], f["o"])
            if k not in merged:
                merged[k] = dict(f); continue
            m = merged[k]
            if f["lo"] is not None and m["lo"] is not None:            # join = intersection of the ranges
                lo, hi = max(m["lo"], f["lo"]), min(m["hi"], f["hi"])
                if lo <= hi:
                    m["lo"], m["hi"] = lo, hi
                    m["level"] = "E" if lo == hi else min(m["level"], f["level"], key="EGRU".index)
                else:
                    m["conflict"] = True
            elif m["lo"] is None and f["lo"] is not None:
                m.update(lo=f["lo"], hi=f["hi"], level=f["level"])
        facts = list(merged.values())
    for f in facts:
        if rep == "text":
            continue
        if rep == "plain_kg":
            d = f" {{date: {to_date(f['lo'])}}}" if f["lo"] is not None else ""
            out.append(f"({f['s']}) -[{f['r']}{d}]-> ({f['o']})")
        elif rep.startswith("graphiti"):
            va = f"{to_date(f['lo'])}T00:00:00Z" if f["lo"] is not None else "null"
            ca = INGEST if rep == "graphiti_ingest" else f"{to_date(first[(f['s'], f['r'], f['o'])])}T00:00:00Z"
            out.append(f"({f['s']}) -[{f['r']} {{valid_at: {va}, invalid_at: null, created_at: {ca}}}]-> ({f['o']})")
        else:
            if f["lo"] is not None:
                t = f" {{time: {rng_str(f['lo'], f['hi'], f['level'])},"
            elif f["r"] == "has_outcome":
                t = f" {{time: [after the reaction onset .. before {to_date(f['rec'])}] level R,"
            else:
                t = " {time: unknown level U,"
            if f.get("conflict"):
                t += " CONFLICT between report versions,"
            out.append(f"({f['s']}) -[{f['r']}{t} recorded_at: {to_date(f['rec'])}}}]-> ({f['o']})")
    return out


def text_block(versions):
    """versions: list of dicts pid, caseid, version, rec, drug, start, pts, onset_raw, fatal."""
    out = []
    for v in sorted(versions, key=lambda v: (v["caseid"], v["version"])):
        s = (f"FAERS report {v['pid']} (case {v['caseid']}, version {v['version']}), received by FDA {to_date(v['rec'])}. "
             f"Primary suspect drug: {v['drug']}")
        if v.get("start") is not None:
            s += f", therapy started {to_date(v['start'])}"
        s += f". Reactions: {', '.join(v['pts'])}."
        if v.get("onset_raw"):
            s += f" Reaction onset: {v['onset_raw']}."
        s += " Outcome: death." if v.get("fatal") else ""
        out.append(s)
    return out


# ------------------------------------------------------------------ helpers over FAERS reports
def version_facts(v):
    """Graph facts stated by one report version."""
    F = []
    case = f"case {v['caseid']}"
    F.append(dict(s=case, r="treated_with", o=v["drug"], lo=v.get("start"), hi=v.get("start"), level="E", kind="day",
                  rec=v["rec"], pid=v["pid"], version=v["version"]))
    for pt in v["pts"]:
        lo, hi, lvl, kind = v.get("on_lo"), v.get("on_hi"), v.get("on_level", "G"), v.get("on_kind", "month")
        F.append(dict(s=case, r="has_adverse_event", o=pt, lo=lo, hi=hi, level=lvl, kind=kind, rec=v["rec"], pid=v["pid"],
                      version=v["version"]))
    if v.get("fatal"):
        F.append(dict(s=case, r="has_outcome", o="death", lo=None, hi=None, level="R", kind="relative", rec=v["rec"],
                      pid=v["pid"], version=v["version"]))
    return F


def as_version(x):
    on = x.onset if isinstance(x.onset, tuple) else None
    st = x.start if isinstance(x.start, tuple) else None
    d = dict(pid=int(x.primaryid), caseid=int(x.caseid), version=int(x.version), rec=int(x.fda), drug=str(x.drug),
             start=st[0] if st else None, pts=[str(p) for p in (x.pts if isinstance(x.pts, (list, tuple, np.ndarray)) else [])],
             fatal=bool(x.fatal))
    if on:
        d.update(on_lo=on[0], on_hi=on[1], on_level=on[2], on_kind=on[3], onset_raw=raw_date(on[0], on[1], on[3]))
    return d


class LazyByCase:
    """by_case.get(caseid, default): the report versions of one case as dicts, computed on first use.
    Same values as {cid: [as_version(x) for x in g.sort_values("version").itertuples()] for cid, g in rep.groupby("caseid")}."""

    def __init__(self, rep):
        self.rep = rep.sort_values(["caseid", "version"]).set_index("caseid", drop=False)
        self.cache = {}

    def get(self, cid, default=None):
        if cid not in self.cache:
            if cid not in self.rep.index:
                return default
            g = self.rep.loc[[cid]]
            self.cache[cid] = [as_version(x) for x in g.itertuples(index=False)]
        return self.cache[cid]


def render(item, facts, versions, cut):
    reps = {}
    for rep in REPS:
        if rep == "text":
            lines = text_block(versions)
        else:
            lines = fact_lines(facts, rep, cut)
        reps[rep] = "\n".join(lines) if lines else "(no facts)"
    item["contexts"] = reps
    return item


# ------------------------------------------------------------------ question sets
def build():
    B = pd.read_pickle(PROC / "benchmark.pkl"); rep = B["reports"]; T = B["targets"]
    n = CFG["n_items"]; items = []
    by_case = LazyByCase(rep)   # versions of a case, built on first use (a dict over all 8.4M cases took hours)

    # A: signal known as of t (step-2 natural items, so the answers match the audited key)
    A = pd.read_pickle(PROC / "qa_items_A.pkl"); A = A[A.set == "natural"]
    e = rep[["caseid", "drug", "pts", "fda", "version"]].explode("pts").dropna(subset=["pts"])
    e = e.sort_values(["fda", "version"]).drop_duplicates(["caseid", "pts"], keep="first")
    first_cases = e.groupby(["drug", "pts"], sort=False).head(CFG["cases_per_pair"]).groupby(["drug", "pts"]).caseid.agg(list)
    trapsA = A[A.trap]; rest = A[~A.trap]
    k = min(len(trapsA), int(n["A"] * CFG["A_trap_share"]))
    A = pd.concat([trapsA.sample(k, random_state=0), rest.sample(min(len(rest), n["A"] - k), random_state=0)])
    for x in A.itertuples():
        cases = first_cases.get((x.drug, x.pt), [x.first_case])
        vers, facts = [], []
        for c in cases:
            vs = [v for v in by_case.get(c, []) if x.pt in v["pts"]][:1] or by_case.get(c, [])[:1]  # version that first listed R
            for v in vs:
                v = dict(v, pts=[x.pt]); vers.append(v); facts += version_facts(v)
        it = dict(set="A", id=f"A{len(items)}", gold="yes" if x.gold else "no", trap=bool(x.trap), t=int(x.t),
                  fields=dict(D=x.drug, R=x.pt, t=to_date(x.t)))
        items.append(render(it, facts, vers, int(x.t)))

    # B: onset within W days, stratified by how the onset was reported
    Bq = pd.read_pickle(PROC / "qa_items_B.pkl")
    tg = T.drop_duplicates("primaryid").set_index("primaryid")
    per = max(1, n["B"] // max(1, Bq.kind.nunique()))
    Bs = pd.concat([g.sample(min(len(g), per), random_state=0) for _, g in Bq.groupby("kind")])
    for x in Bs.itertuples():
        t = tg.loc[x.primaryid]; pt = str(t.pts[0]) if len(t.pts) else "the reaction"
        hi = min(int(x.hi), int(t.init)); lvl = "R" if x.kind == "relative" else "G"
        v = dict(pid=int(x.primaryid), caseid=int(x.caseid), version=1, rec=int(t.init), drug=str(t.drug), start=int(x.start),
                 pts=[pt], fatal=False, onset_raw=raw_date(x.lo, x.hi, x.kind))
        facts = [dict(s=f"case {x.caseid}", r="treated_with", o=str(t.drug), lo=int(x.start), hi=int(x.start), level="E", kind="day",
                      rec=int(t.init), pid=int(x.primaryid), version=1),
                 dict(s=f"case {x.caseid}", r="has_adverse_event", o=pt, lo=int(x.lo), hi=hi,
                      level=lvl, kind=x.kind, rec=int(t.init), pid=int(x.primaryid), version=1)]
        # LatticeKG applies the axiom onset <= FDA receipt; the other representations store what was reported
        it = dict(set="B", id=f"B{len(items)}", gold="yes" if x.gold else "no", kind=x.kind, lattice_verdict=x.v,
                  fields=dict(D=str(t.drug), R=pt, W=W), truth=int(x.truth), cut=int(x.cut), lo=int(x.lo), hi=hi)
        items.append(render(it, facts, [v], None))

    # C: fatal as of t, balanced: half before the death was reported (gold no), half after (gold yes)
    C = pd.read_pickle(PROC / "qa_items_C.pkl").sample(frac=1.0, random_state=0).head(n["C"])
    for i, x in enumerate(C.itertuples()):
        after = i % 2 == 1
        t = R.randint(int(x.first_fatal), int(x.first_fatal) + 365) if after else int(x.t)
        vers = by_case.get(x.caseid, []); facts = sum((version_facts(v) for v in vers), [])
        it = dict(set="C", id=f"C{len(items)}", gold="yes" if after else "no", t=t, fields=dict(C=x.caseid, t=to_date(t)))
        items.append(render(it, facts, vers, t))

    # N1: non-temporal control, ever reported?
    pairs = first_cases
    common_pts = e.pts.value_counts().index[:200].tolist()
    keys = list(pairs.index); R.shuffle(keys); half = n["N1"] // 2
    drug_pts = e.groupby("drug").pts.apply(set)
    for (d, pt) in keys[:half]:
        vers = [dict(v, pts=[pt]) for c in pairs[(d, pt)] for v in [x for x in by_case.get(c, []) if pt in x["pts"]][:1]]
        it = dict(set="N1", id=f"N1{len(items)}", gold="yes", fields=dict(D=d, R=pt))
        items.append(render(it, sum((version_facts(v) for v in vers), []), vers, None))
    drugs = list(drug_pts.index); made = 0; tries = 0
    keys_by_drug = {}
    for k in keys:
        keys_by_drug.setdefault(k[0], []).append(k)
    all_pts = e.pts.value_counts().index.tolist()
    while made < n["N1"] - half and tries < 100 * n["N1"]:
        tries += 1
        d = R.choice(drugs); cand = [p for p in common_pts if p not in drug_pts[d]] or [p for p in all_pts if p not in drug_pts[d]]
        if not cand:
            continue
        pt = R.choice(cand); other = keys_by_drug.get(d, [])[:CFG["cases_per_pair"]]
        vers = [dict(v, pts=[k[1]]) for k in other for c in pairs[k][:1] for v in [x for x in by_case.get(c, []) if k[1] in x["pts"]][:1]]
        it = dict(set="N1", id=f"N1{len(items)}", gold="no", fields=dict(D=d, R=pt))
        items.append(render(it, sum((version_facts(v) for v in vers), []), vers, None)); made += 1
    if made < n["N1"] - half:
        log(f"N1: only {made} negative items possible (every common reaction is reported with every drug in this data)")

    # N2: non-temporal control, fatal in any version?
    fatal_cases = list(C.caseid)[: n["N2"] // 2]
    multi = rep.groupby("caseid").agg(n=("version", "size"), f=("fatal", "any"))
    nonfatal = multi[(multi.n > 1) & ~multi.f].index.tolist(); R.shuffle(nonfatal)
    for cid, gold in [(c, "yes") for c in fatal_cases] + [(c, "no") for c in nonfatal[: n["N2"] - len(fatal_cases)]]:
        vers = by_case.get(cid, [])
        it = dict(set="N2", id=f"N2{len(items)}", gold=gold, fields=dict(C=cid))
        items.append(render(it, sum((version_facts(v) for v in vers), []), vers, None))

    for it in items:                                  # paraphrase template, deterministic per item
        it["template"] = R.randrange(3)
        it["question"] = TEMPLATES[it["set"]][it["template"]].format(**it["fields"])
    with open(WORK / "items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, default=int) + "\n")
    stats = {s: dict(n=sum(1 for i in items if i["set"] == s), yes=sum(1 for i in items if i["set"] == s and i["gold"] == "yes"))
             for s in TEMPLATES}
    stats["A_traps"] = sum(1 for i in items if i.get("trap"))
    save_json(stats, "items_stats.json"); log("items:", stats)


if __name__ == "__main__":
    build()
