"""DatalogMTL (MeTeoR) checks.

1. Worked-example Q1 with the 'occurrence fluent' encoding: an event known to happen
   somewhere in [lo, hi] becomes HasHappened@[hi, inf) in the CORE dataset (true in every
   world) and HasHappened@[lo, inf) in the HULL dataset (true in some world).
2. Property test of Proposition 3 (sandwich): for a negation-free program,
   consequences(CORE) is contained in consequences(world) is contained in consequences(HULL),
   for every exact world consistent with the uncertain data. Checked on random instances.
Writes results/meteor_check.json.
"""
import contextlib, io, json, random
from pathlib import Path
from meteor_reasoner.utils.loader import load_dataset, load_program
from meteor_reasoner.materialization.materialize import materialize
from lattice import d

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
INF = 5000  # beyond every date used here


def run(data, prog, K=30):
    D = load_dataset(data)
    with contextlib.redirect_stdout(io.StringIO()):
        materialize(D, load_program(prog), K=K)
    return D


def points(D, pred):
    """predicate -> {entity: set of integer time points covered}"""
    out = {}
    for ent, ivs in D.get(pred, {}).items():
        key = ",".join(str(t) for t in ent)
        s = out.setdefault(key, set())
        for iv in ivs:
            lo, hi = int(iv.left_value) + (1 if iv.left_open and iv.left_value == int(iv.left_value) else 0), int(iv.right_value)
            if iv.right_open and iv.right_value == int(iv.right_value):
                hi -= 1
            s.update(range(max(lo, -1), min(hi, INF) + 1))
    return out


Q1_PROG = [
    "Eligible(P):-StartD(P),HasFailed(P)",
    "EligibleSince(P):-Diamondminus[0,10000]Eligible(P)",
    "Concordant(P):-OnDrug(P),SecondLine(D),EligibleSince(P)",
]


def q1():
    tq, v2, start = d("2022-12-31"), d("2021-06-01"), d("2020-02-10")
    f_lo, f_hi = d("2019-10-01"), d("2019-12-31")
    common = [f"StartD(p1)@[{start},{start}]", f"OnDrug(p1)@[{start},{tq}]", f"SecondLine(d)@[{v2},{tq}]"]
    core = run(common + [f"HasFailed(p1)@[{f_hi},{INF}]"], Q1_PROG)
    hull = run(common + [f"HasFailed(p1)@[{f_lo},{INF}]"], Q1_PROG)
    c, h = points(core, "Concordant").get("p1", set()), points(hull, "Concordant").get("p1", set())
    return {"core_derives_Concordant_at_query_time": tq in c, "hull_derives": tq in h,
            "verdict": "TRUE (definite)" if tq in c else ("POSSIBLE" if tq in h else "FALSE"),
            "core_interval_days": [min(c), max(c)] if c else None}


PROG = ["C(X):-A(X),Diamondminus[0,30]B(X)",
        "D(X):-Boxminus[0,10]C(X)",
        "E(X):-A(X),B(X)",
        "F(X):-Diamondminus[0,5]E(X)"]


def random_instance(rng, n_ent=4):
    facts = []
    for p in ("A", "B"):
        for e in range(n_ent):
            s_lo = rng.randint(0, 150); s_hi = s_lo + rng.choice([0, 0, rng.randint(1, 30)])
            e_lo = s_hi + rng.randint(0, 60); e_hi = e_lo + rng.choice([0, 0, rng.randint(1, 30)])
            facts.append((p, f"e{e}", s_lo, s_hi, e_lo, e_hi))
    return facts


def datasets(facts, rng):
    core = [f"{p}({e})@[{s_hi},{e_lo}]" for p, e, s_lo, s_hi, e_lo, e_hi in facts if s_hi <= e_lo]
    hull = [f"{p}({e})@[{s_lo},{e_hi}]" for p, e, s_lo, s_hi, e_lo, e_hi in facts]
    worlds = []
    for _ in range(3):
        w = []
        for p, e, s_lo, s_hi, e_lo, e_hi in facts:
            s = rng.randint(s_lo, s_hi); t = rng.randint(max(e_lo, s), max(e_hi, s))
            w.append(f"{p}({e})@[{s},{t}]")
        worlds.append(w)
    return core, hull, worlds


def sandwich(n=100, seed=1):
    rng = random.Random(seed)
    checks = violations = 0
    gap_num = gap_den = 0
    for _ in range(n):
        facts = random_instance(rng)
        core, hull, worlds = datasets(facts, rng)
        Dc, Dh = run(core, PROG), run(hull, PROG)
        for w in worlds:
            Dw = run(w, PROG)
            for pred in ("C", "D", "E", "F"):
                pc, pw, ph = points(Dc, pred), points(Dw, pred), points(Dh, pred)
                for ent in set(pc) | set(pw) | set(ph):
                    c, ww, h = pc.get(ent, set()), pw.get(ent, set()), ph.get(ent, set())
                    checks += 1
                    if not (c <= ww <= h):
                        violations += 1
        for pred in ("C", "D", "E", "F"):
            pc, ph = points(Dc, pred), points(Dh, pred)
            for ent in ph:
                gap_den += len(ph[ent]); gap_num += len(ph[ent] - pc.get(ent, set()))
    return {"instances": n, "worlds_per_instance": 3, "containment_checks": checks,
            "violations": violations, "share_of_hull_points_left_POSSIBLE": round(gap_num / max(gap_den, 1), 3)}


if __name__ == "__main__":
    res = {"Q1_via_MeTeoR": q1(), "sandwich_property_test": sandwich()}
    (OUT / "meteor_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
