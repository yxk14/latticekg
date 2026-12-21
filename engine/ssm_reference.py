"""Reference forward pass of the ontology-gated, two-clock selective SSM (numpy, untrained).

Purpose: show the equations in the Step 1 note are implementable, and test two properties:
  P4 (no leakage): the state after the k-th event, ordered by RECORDED time, is unchanged by any
     event recorded later, whatever its valid time.
  P5 (narrowing by construction): the refinement head's output range is always inside the input
     range, so a refinement never contradicts what is already known.
Training and the real model (PyTorch / mamba-ssm) come in Step 3 on the RTX 5090.
Writes results/ssm_reference.json.
"""
import json
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results"
rng = np.random.default_rng(0)

N_STATE, D_IN = 16, 12
# Ontology: predicate classes with parents (parameter sharing B_c = sum of B over c and ancestors)
PARENT = {"Association": None, "TemporalFact": "Association", "TreatmentEpisode": "TemporalFact",
          "TreatmentFailure": "TemporalFact", "GuidelineRecommendation": "TemporalFact",
          "EvidenceClaim": "TemporalFact", "EvidenceRefutation": "TemporalFact"}
END_EVENTS = {"EvidenceRefutation"}           # ontology-defined 'end' events -> forgetting
B_OWN = {c: rng.normal(0, 0.3, (N_STATE, D_IN)) for c in PARENT}
A = -np.exp(rng.normal(0, 0.5, N_STATE))      # stable diagonal (negative real parts)
W_DELTA = rng.normal(0, 0.2, D_IN)
C_HEAD = rng.normal(0, 0.3, (2, N_STATE))


def B_of(c):
    B = np.zeros((N_STATE, D_IN))
    while c is not None:
        B += B_OWN[c]; c = PARENT[c]
    return B


def features(ev, now):
    """x_k: valid-time range relative to the recorded time + lattice level one-hot + confidence."""
    lvl = np.eye(4)[ev["level"]]
    rel = np.array([ev["s_lo"] - now, ev["s_hi"] - now, ev["e_lo"] - now, ev["e_hi"] - now]) / 365.0
    width = np.array([(ev["s_hi"] - ev["s_lo"]) / 365.0, (ev["e_hi"] - ev["e_lo"]) / 365.0])
    return np.concatenate([rel, width, lvl, [ev["conf"]], [1.0]])


def scan(events, gamma_end=5.0):
    """Two-clock scan: steps in RECORDED-time order; valid time enters only through x_k."""
    h = np.zeros(N_STATE); states = []
    for ev in sorted(events, key=lambda e: e["recorded"]):
        x = features(ev, ev["recorded"])
        delta = np.log1p(np.exp(W_DELTA @ x))                  # softplus, input-selective
        if ev["cls"] in END_EVENTS:
            delta += gamma_end                                  # ontology end event: forget faster
        Abar = np.exp(delta * A)                                # zero-order hold
        Bbar = delta * B_of(ev["cls"])                          # Euler step for B, as in Mamba
        h = Abar * h + Bbar @ x
        states.append((ev["recorded"], h.copy()))
    return states


def refine(h, lo, hi):
    """Narrowing head: centre and half-width predicted inside [lo, hi]."""
    z = C_HEAD @ h
    w = hi - lo
    c = lo + w / (1 + np.exp(-z[0]))
    half = 0.5 * w / (1 + np.exp(-z[1]))
    return max(lo, c - half), min(hi, c + half)


def random_events(n):
    evs = []
    for _ in range(n):
        s_lo = rng.integers(0, 3000); s_hi = s_lo + rng.choice([0, 30, 90, 365])
        e_lo = s_hi + rng.integers(0, 400); e_hi = e_lo + rng.choice([0, 30, 365])
        evs.append(dict(cls=rng.choice(list(PARENT)[1:]), level=int(rng.integers(0, 4)), s_lo=s_lo, s_hi=s_hi,
                        e_lo=e_lo, e_hi=e_hi, conf=float(rng.uniform(0.5, 1)), recorded=int(s_lo + rng.integers(0, 200))))
    return evs


def test_no_leakage(trials=200):
    bad = 0
    for _ in range(trials):
        evs = random_events(30)
        cut = sorted(e["recorded"] for e in evs)[15]
        before = [s for t, s in scan(evs) if t <= cut]
        # perturb everything recorded after the cut, including valid times that reach into the past
        evs2 = [dict(e) if e["recorded"] <= cut else dict(e, s_lo=0, s_hi=10, conf=0.01, cls="EvidenceRefutation")
                for e in evs]
        after = [s for t, s in scan(evs2) if t <= cut]
        bad += not all(np.allclose(a, b) for a, b in zip(before, after))
    return {"trials": trials, "violations": bad}


def test_narrowing(trials=5000):
    bad = 0; shrink = []
    for _ in range(trials):
        h = rng.normal(0, 2, N_STATE)
        lo = int(rng.integers(0, 3000)); hi = lo + int(rng.integers(1, 1000))
        a, b = refine(h, lo, hi)
        bad += not (lo <= a <= b <= hi)
        shrink.append((b - a) / (hi - lo))
    return {"trials": trials, "violations": bad, "mean_width_ratio_untrained": round(float(np.mean(shrink)), 3)}


if __name__ == "__main__":
    res = {"P4_no_leakage": test_no_leakage(), "P5_narrowing": test_narrowing()}
    OUT.mkdir(exist_ok=True)
    (OUT / "ssm_reference.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
