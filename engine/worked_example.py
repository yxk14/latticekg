"""Runs the worked example through LatticeKG and two baselines, plus refinement scenarios.
Writes results/worked_example.json.
"""
import json, random
from pathlib import Path
from lattice import Bound, Level, Fact, TV, d, show, before, holds_at, as_of, p_before_uniform, is_conflict, POS_INF

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
TQ = d("2022-12-31")      # "as of 2022"
V2 = d("2021-06-01")


def E(s):
    return Bound(Level.E, d(s), d(s))


def G(a, b):
    return Bound(Level.G, d(a), d(b))


U = Bound(Level.U)

FACTS = [
    Fact("f1", "FirstLineRec", "guideline", "drugD", E("2015-03-01"), E("2021-06-01"), d("2015-03-01")),
    Fact("f2", "SecondLineRec", "guideline", "drugD", E("2021-06-01"), U, d("2021-06-01")),
    Fact("f3", "LiverSignal", "study", "drugD", G("2019-08-01", "2019-08-31"), U, d("2019-08-15"), conf=0.6),
    Fact("f4", "Refutes_f3", "meta-analysis", "f3", G("2019-08-01", "2019-08-31"), U, d("2023-03-01"), conf=0.9),
    Fact("f5", "Failed", "patient1", "drugA", G("2019-10-01", "2019-12-31"), G("2019-10-01", "2019-12-31"), d("2020-01-20"), conf=0.9),
    Fact("f6", "OnDrug", "patient1", "drugD", E("2020-02-10"), U, d("2020-02-11")),
    # "after starting D": half-bounded (relative) range; open end capped by the query time when used
    Fact("f7", "EnzymeRise", "patient1", "lab", Bound(Level.R, d("2020-02-10"), POS_INF), U, d("2022-06-30")),
]
# Extra patient where forcing a vague date flips the answer
FACTS_P2 = [
    Fact("g5", "Failed", "patient2", "drugA", G("2019-10-01", "2019-12-31"), G("2019-10-01", "2019-12-31"), d("2020-01-05"), conf=0.9),
    Fact("g6", "OnDrug", "patient2", "drugD", E("2019-11-20"), U, d("2019-11-21")),
]


def by(fs, fid):
    return next(f for f in fs if f.fid == fid)


def latticekg(facts, rng):
    kb = as_of(facts, TQ)                         # step 1: as-of cut (removes f4)
    ids = {f.fid for f in kb}
    res = {"as_of_removed": sorted({f.fid for f in facts} - ids)}
    # Q1 concordance in 2022: v2 holds at TQ, patient on D at TQ, failure before D start
    v2_holds = holds_at(by(kb, "f2"), TQ, cap=TQ)
    order = before(by(kb, "f5").end, by(kb, "f6").start)
    verdict = TV(min(v2_holds, order))
    conf = by(kb, "f5").conf if verdict == TV.TRUE else None
    # Monte Carlo check: sample truth of f5 and its date
    n, hit = 100000, 0
    f5, f6 = by(kb, "f5"), by(kb, "f6")
    for _ in range(n):
        exists = rng.random() < f5.conf
        t = rng.randint(f5.end.lo, f5.end.hi)
        hit += exists and t < f6.start.lo
    res["Q1"] = {"verdict": verdict.name, "confidence_exact": conf, "confidence_sampled": hit / n}
    # Q2 signal known in 2022: f3 recorded before TQ and not refuted in the snapshot
    refuted = any(f.pred == "Refutes_f3" for f in kb)
    res["Q2"] = {"verdict": "TRUE" if ("f3" in ids and not refuted) else "FALSE",
                 "signal_real_p": by(kb, "f3").conf}
    # Q3 enzyme rise before v2 start? f7 start in [2020-02-10, TQ]
    f7s = Bound(Level.G, by(kb, "f7").start.lo, TQ)
    v3 = before(f7s, by(kb, "f2").start)
    exact = p_before_uniform(f7s, by(kb, "f2").start)
    mc = sum(rng.randint(f7s.lo, f7s.hi) < V2 for _ in range(n)) / n
    res["Q3"] = {"verdict": v3.name, "p_exact_uniform": exact, "p_sampled": mc,
                 "range": [show(f7s.lo), show(f7s.hi)], "verify": "obtain lab result date"}
    # Q4 (patient 2): failure 'Q4 2019', D started 2019-11-20
    v4 = before(by(FACTS_P2, "g5").end, by(FACTS_P2, "g6").start)
    p4 = p_before_uniform(by(FACTS_P2, "g5").end, by(FACTS_P2, "g6").start)
    res["Q4_patient2"] = {"verdict": v4.name, "p_order": p4, "p_concordant": p4 * 0.9}
    return res


def date_stamp_baseline(facts):
    """The obvious approach: one valid date per fact (vague dates forced to the first day,
    unknown dates forced to the record date), filter by VALID time only, no recorded-time cut."""
    def forced(b, f):
        return b.lo if b.lo > -10**8 else f.recorded
    res = {}
    f5, f6 = by(facts, "f5"), by(facts, "f6")
    res["Q1"] = "yes" if forced(f5.end, f5) < forced(f6.start, f6) else "no"
    refutation_valid = any(f.pred == "Refutes_f3" and forced(f.start, f) <= TQ for f in facts)
    res["Q2"] = "no signal (refutation leaked)" if refutation_valid else "signal known"
    f7 = by(facts, "f7")
    t7 = f7.recorded  # date unknown -> lab record date used
    res["Q3"] = "definitely after v2 (date forced to record date %s)" % show(t7) if t7 >= V2 else "before"
    g5, g6 = by(FACTS_P2, "g5"), by(FACTS_P2, "g6")
    res["Q4_patient2"] = "concordant, certain (failure forced to %s)" % show(g5.end.lo) if g5.end.lo < g6.start.lo else "not concordant"
    return res


def static_baseline(facts):
    preds = {f.pred for f in facts}
    return {"Q1": "ambiguous: D is both first-line and second-line" if {"FirstLineRec", "SecondLineRec"} <= preds else "?",
            "Q2": "no signal (refutation present, no notion of when it was learned)",
            "Q3": "cannot answer (no time)", "Q4_patient2": "cannot check order"}


def refinements():
    f7 = Bound(Level.G, d("2020-02-10"), TQ)
    v2 = E("2021-06-01")
    out = {}
    for name, src in [("lab report 2021-09-14", E("2021-09-14")),
                      ("clinic note 'early 2021'", G("2021-01-01", "2021-04-30")),
                      ("source says '2019'", G("2019-01-01", "2019-12-31"))]:
        j = f7.join(src)
        if is_conflict(j):
            out[name] = {"result": "CONFLICT (empty intersection)"}
        else:
            out[name] = {"new_range": [show(j.lo), show(j.hi)], "level": j.level.name,
                         "Q3_verdict": before(j, v2).name}
    return out


if __name__ == "__main__":
    rng = random.Random(7)
    res = {"query_time": show(TQ),
           "positions": {f.fid: f.position() for f in FACTS},
           "LatticeKG": latticekg(FACTS, rng),
           "date_stamp_baseline": date_stamp_baseline(FACTS),
           "static_baseline": static_baseline(FACTS),
           "refinement": refinements()}
    (OUT / "worked_example.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
