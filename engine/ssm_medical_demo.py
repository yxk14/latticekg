"""Synthetic medical demo of the two-clock, ontology-gated SSM (CPU, PyTorch).

Clinical setting (illustrative and simplified; synthetic patients; not clinical guidance):
type 2 diabetes with declining kidney function.
  T2D diagnosis -> metformin start -> eGFR falls below 45 (true date hidden)
  -> metformin dose reduced (exact order date; usually ~3 weeks after the eGFR drop)
  -> SGLT2 inhibitor started (exact) -> sometimes a genital mycotic infection
     (true date hidden; the note says only "after starting the SGLT2 inhibitor")
  plus routine HbA1c labs (exact, uninformative noise).

The eGFR date is coarsened to its calendar month or quarter, or to "before the clinic visit"
(the last 180 days). The infection date is relative: between the SGLT2 start and the visit
where it was noted. The task: narrow each uncertain range so it still contains the hidden truth.

Models (same head, same features): GRU memory (TGN-style), SSM without ontology gating,
SSM with ontology gating. Baselines: no refinement, and a fixed shrink tuned on training data.
A guard rejects refinements that violate the axioms
  eGFR drop <= dose reduction date      and      infection >= SGLT2 start.
Writes results/ssm_medical_demo.json and results/ssm_trace.json.
"""
import json, math, random
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

OUT = Path(__file__).resolve().parent.parent / "results"; OUT.mkdir(exist_ok=True)
torch.manual_seed(0); random.seed(0); np.random.seed(0)
DAY0 = date(2015, 1, 1)
def ds(n): return (DAY0 + timedelta(days=int(n))).isoformat()

# ---------------- ontology: classes and hierarchy ----------------
CLASSES = ["Diagnosis", "MetforminStart", "EGFRDecline", "DoseReduction", "SGLT2Start", "GenitalInfection", "HbA1cLab"]
PARENTS = {  # class -> ancestors (used for parameter sharing)
    "Diagnosis": ["ClinicalEvent"], "MetforminStart": ["DrugStart", "MedicationEvent", "ClinicalEvent"],
    "SGLT2Start": ["DrugStart", "MedicationEvent", "ClinicalEvent"], "DoseReduction": ["MedicationEvent", "ClinicalEvent"],
    "EGFRDecline": ["LabObservation", "ClinicalEvent"], "HbA1cLab": ["LabObservation", "ClinicalEvent"],
    "GenitalInfection": ["AdverseEvent", "ClinicalEvent"]}
ALL_NODES = sorted(set(CLASSES) | {a for v in PARENTS.values() for a in v})
END_EVENTS = {"DoseReduction"}      # supersedes 'full-dose metformin'
TARGETS = {"EGFRDecline", "GenitalInfection"}
LEVEL = {"E": 0, "G": 1, "R": 2, "U": 3}

# ---------------- synthetic patients ----------------
def month_range(t):
    d0 = DAY0 + timedelta(days=int(t)); a = date(d0.year, d0.month, 1)
    b = date(d0.year + (d0.month == 12), d0.month % 12 + 1, 1) - timedelta(days=1)
    return (a - DAY0).days, (b - DAY0).days
def quarter_range(t):
    d0 = DAY0 + timedelta(days=int(t)); q = (d0.month - 1) // 3
    a = date(d0.year, 3 * q + 1, 1); b = date(d0.year + (q == 3), (3 * q + 3) % 12 + 1, 1) - timedelta(days=1)
    return (a - DAY0).days, (b - DAY0).days

def patient(rng):
    t0 = rng.randint(0, 1500); ev = []
    ev.append(dict(cls="Diagnosis", lo=t0, hi=t0, lvl="E", rec=t0, true=t0))
    m = t0 + rng.randint(0, 30); ev.append(dict(cls="MetforminStart", lo=m, hi=m, lvl="E", rec=m + 1, true=m))
    te = t0 + rng.randint(300, 1800)
    lag = 7 + int(rng.gammavariate(2, 7)); dr = te + lag
    visit = te + rng.randint(0, 60)
    kind = rng.random()
    if kind < 0.4: lo, hi = month_range(te); lvl = "G"
    elif kind < 0.8: lo, hi = quarter_range(te); lvl = "G"
    else: lo, hi = visit - 180, visit; lvl = "R"
    ev.append(dict(cls="EGFRDecline", lo=lo, hi=hi, lvl=lvl, rec=visit, true=te))
    ev.append(dict(cls="DoseReduction", lo=dr, hi=dr, lvl="E", rec=dr, true=dr))
    s = te + rng.randint(30, 150); ev.append(dict(cls="SGLT2Start", lo=s, hi=s, lvl="E", rec=s + 1, true=s))
    if rng.random() < 0.6:
        ti = s + rng.randint(14, 90); v2 = ti + rng.randint(3, 60)
        ev.append(dict(cls="GenitalInfection", lo=s, hi=v2, lvl="R", rec=v2, true=ti))
    end = max(e["rec"] for e in ev); t = t0 + rng.randint(30, 120)
    while t < end:
        ev.append(dict(cls="HbA1cLab", lo=t, hi=t, lvl="E", rec=t, true=t)); t += rng.randint(70, 110)
    ev.sort(key=lambda e: (e["rec"], CLASSES.index(e["cls"])))   # two-clock: RECORDED-time order
    return ev

def symbolic(e, p):
    """Step A, logic before learning: intersect the range with bounds implied by the axioms
    (a lattice join with axiom-derived bounds). eGFR drop <= dose reduction; infection >= SGLT2 start."""
    lo, hi = e["lo"], e["hi"]
    if e["cls"] == "EGFRDecline":
        hi = min(hi, next(x["lo"] for x in p if x["cls"] == "DoseReduction"))
    if e["cls"] == "GenitalInfection":
        lo = max(lo, next(x["lo"] for x in p if x["cls"] == "SGLT2Start"))
    return lo, hi

def featurize(ev):
    tf = ev[0]["rec"]; X = []; prev = tf
    for e in ev:
        x = [(e["lo"] - tf) / 365, (e["hi"] - tf) / 365, (e["hi"] - e["lo"]) / 365, (e["rec"] - tf) / 365,
             math.log1p(max(e["rec"] - prev, 0)) / 5]
        x += [1.0 if LEVEL[e["lvl"]] == i else 0.0 for i in range(4)]
        x += [1.0 if e["cls"] == c else 0.0 for c in CLASSES]
        X.append(x); prev = e["rec"]
    return X
D_IN = 5 + 4 + len(CLASSES)

def build(n, seed):
    rng = random.Random(seed); P = [patient(rng) for _ in range(n)]
    L = max(len(p) for p in P)
    X = torch.zeros(n, L, D_IN); C = torch.zeros(n, L, dtype=torch.long); M = torch.zeros(n, L)
    tgt = []  # (patient, index, lo, hi, true, class, tf)
    for i, p in enumerate(P):
        f = featurize(p); X[i, :len(p)] = torch.tensor(f); M[i, :len(p)] = 1
        for k, e in enumerate(p):
            C[i, k] = CLASSES.index(e["cls"])
            if e["cls"] in TARGETS:
                slo, shi = symbolic(e, p)
                tgt.append((i, k, slo, shi, e["true"], e["cls"], p[0]["rec"], e["lo"], e["hi"]))
    return P, X, C, M, tgt

# ---------------- models ----------------
class SSM(nn.Module):
    def __init__(self, gated, N=64, D=48):
        super().__init__(); self.gated = gated
        self.inp = nn.Linear(D_IN, D)
        self.A_log = nn.Parameter(torch.log(torch.linspace(0.05, 3.0, N)))      # multiple timescales
        self.B_shared = nn.Parameter(torch.randn(N, D) * 0.05)
        self.B_node = nn.ParameterDict({n: nn.Parameter(torch.zeros(N, D)) for n in ALL_NODES})
        self.w_delta = nn.Linear(D, 1); self.gamma = nn.Parameter(torch.tensor(1.0)); self.N = N
        self.anc = {c: [c] + PARENTS[c] for c in CLASSES}
    def B_of(self, ci):
        if not self.gated: return self.B_shared
        c = CLASSES[ci]; return self.B_shared + sum(self.B_node[n] for n in self.anc[c])
    def forward(self, X, C, M, trace=False):
        b, L, _ = X.shape; h = torch.zeros(b, self.N); A = -torch.exp(self.A_log); H = []; tr = []
        Bstack = torch.stack([self.B_of(ci) for ci in range(len(CLASSES))])   # (classes, N, D)
        for k in range(L):
            u = torch.tanh(self.inp(X[:, k]))
            delta = nn.functional.softplus(self.w_delta(u)).squeeze(-1)
            end = torch.tensor([CLASSES[c] in END_EVENTS for c in C[:, k].tolist()], dtype=torch.float)
            delta = delta + nn.functional.softplus(self.gamma) * end
            Abar = torch.exp(delta[:, None] * A[None, :])
            Bu = torch.einsum("bnd,bd->bn", Bstack[C[:, k]], u)
            hn = Abar * h + delta[:, None] * Bu
            m = M[:, k][:, None]; h = m * hn + (1 - m) * h; H.append(h)
            if trace: tr.append(dict(delta=delta.tolist(), decay_fast=float(Abar[0, -1]), decay_slow=float(Abar[0, 0]), hnorm=float(h[0].norm())))
        return torch.stack(H, 1), tr

class GRUMem(nn.Module):
    def __init__(self, N=64, D=48):
        super().__init__(); self.inp = nn.Linear(D_IN, D); self.cell = nn.GRUCell(D, N); self.N = N
    def forward(self, X, C, M, trace=False):
        b, L, _ = X.shape; h = torch.zeros(b, self.N); H = []
        for k in range(L):
            hn = self.cell(torch.tanh(self.inp(X[:, k])), h); m = M[:, k][:, None]; h = m * hn + (1 - m) * h; H.append(h)
        return torch.stack(H, 1), []

class Refiner(nn.Module):
    """Head: from the state at query time (last event) + the target's features -> narrowed range."""
    def __init__(self, enc, N=64):
        super().__init__(); self.enc = enc
        self.head = nn.Sequential(nn.Linear(N + D_IN + 3, 64), nn.GELU(), nn.Linear(64, 2))
    def forward(self, X, C, M, idx, trace=False, sym=None):
        H, tr = self.enc(X, C, M, trace); last = M.sum(1).long() - 1
        hq = H[torch.arange(len(H)), last]                      # as-of the patient's last record
        pi, ki = idx[:, 0], idx[:, 1]
        z = self.head(torch.cat([hq[pi], X[pi, ki], sym], -1))
        return torch.sigmoid(z[:, 0]), torch.sigmoid(z[:, 1]), tr

def narrowed(cfrac, rfrac, lo, hi):
    w = hi - lo; c = lo + w * cfrac; r = 0.5 * w * rfrac
    return torch.maximum(lo, c - r), torch.minimum(hi, c + r)

def interval_score(l, u, y, alpha=0.1):
    return (u - l) + (2 / alpha) * torch.relu(l - y) + (2 / alpha) * torch.relu(y - u)

def tensors(tgt):
    idx = torch.tensor([[t[0], t[1]] for t in tgt]); lo = torch.tensor([t[2] for t in tgt], dtype=torch.float)
    hi = torch.tensor([t[3] for t in tgt], dtype=torch.float); y = torch.tensor([t[4] for t in tgt], dtype=torch.float)
    return idx, lo, hi, y

def symfeat(tgt):
    return torch.tensor([[(t[2] - t[6]) / 365, (t[3] - t[6]) / 365, (t[3] - t[2]) / 365] for t in tgt], dtype=torch.float)

def train(model, data, epochs=40, bs=256):
    P, X, C, M, tgt = data; opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    pat = list(range(len(P)))
    for ep in range(epochs):
        random.shuffle(pat)
        for s in range(0, len(pat), bs):
            sel = set(pat[s:s + bs]); tt = [t for t in tgt if t[0] in sel]
            if not tt: continue
            ids = sorted(sel); remap = {p: i for i, p in enumerate(ids)}
            idx, lo, hi, y = tensors([(remap[t[0]],) + t[1:] for t in tt])
            tt2 = [(remap[t[0]],) + t[1:] for t in tt]
            cf, rf, _ = model(X[ids], C[ids], M[ids], idx, sym=symfeat(tt2))
            l, u = narrowed(cf, rf, lo, hi)
            loss = (interval_score(l, u, y) / (hi - lo).clamp(min=1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return model

def guard(cls, l, u, P, pi):
    """Axioms: eGFR drop <= dose reduction date; infection >= SGLT2 start. Reject if violated."""
    p = P[pi]
    if cls == "EGFRDecline":
        dr = next(e["lo"] for e in p if e["cls"] == "DoseReduction"); return u <= dr
    if cls == "GenitalInfection":
        s = next(e["lo"] for e in p if e["cls"] == "SGLT2Start"); return l >= s
    return True

def evaluate(name, l, u, data):
    P, X, C, M, tgt = data; rows = {}
    for cls in sorted(TARGETS):
        cov = wr = wd = isc = n = rej = 0
        for j, t in enumerate(tgt):
            if t[5] != cls: continue
            lo, hi, y = t[2], t[3], t[4]; olo, ohi = t[7], t[8]; a, b = float(l[j]), float(u[j])
            if not guard(cls, a, b, P, t[0]): rej += 1
            n += 1; cov += a <= y <= b; wr += (b - a) / max(ohi - olo, 1); wd += (b - a)
            isc += float(interval_score(torch.tensor(a), torch.tensor(b), torch.tensor(float(y)))) / max(ohi - olo, 1)
        rows[cls] = dict(n=n, coverage=round(cov / n, 3), width_ratio=round(wr / n, 3), mean_width_days=round(wd / n, 1),
                         interval_score_norm=round(isc / n, 3), guard_rejections=rej)
    return rows

if __name__ == "__main__":
    train_d = build(4000, 1); test_d = build(1000, 2)
    idx, lo, hi, y = tensors(test_d[4])
    res = {"setup": dict(train_patients=4000, test_patients=1000, test_targets=len(test_d[4]),
                         alpha=0.1, note="synthetic patients; illustrative clinical logic")}
    olo = torch.tensor([t[7] for t in test_d[4]], dtype=torch.float); ohi = torch.tensor([t[8] for t in test_d[4]], dtype=torch.float)
    res["original_range"] = evaluate("orig", olo, ohi, test_d)
    res["symbolic_only (axioms)"] = evaluate("sym", lo, hi, test_d)
    # fixed shrink: centred interval with the width fraction that gives ~90% coverage on training data
    _, _, tlo, thi = None, None, None, None
    tri, trlo, trhi, trY = tensors(train_d[4]); rel = ((trY - trlo) / (trhi - trlo).clamp(min=1) - 0.5).abs() * 2
    f = float(torch.quantile(rel, 0.9)); w = (hi - lo) * f / 2; mid = (lo + hi) / 2
    res["fixed_shrink"] = evaluate("fixed", mid - w, mid + w, test_d); res["fixed_shrink_fraction"] = round(f, 3)
    models = {"GRU memory (TGN-style)": Refiner(GRUMem()), "SSM, no ontology gating": Refiner(SSM(False)),
              "SSM, ontology-gated (LatticeKG)": Refiner(SSM(True))}
    for name, mdl in models.items():
        torch.manual_seed(0); train(mdl, train_d)
        with torch.no_grad():
            cf, rf, _ = mdl(test_d[1], test_d[2], test_d[3], idx, sym=symfeat(test_d[4])); l, u = narrowed(cf, rf, lo, hi)
        res[name] = evaluate(name, l, u, test_d); print(name, res[name])
    (OUT / "ssm_medical_demo.json").write_text(json.dumps(res, indent=2))

    # ---------- trace one test patient through the gated model ----------
    mdl = models["SSM, ontology-gated (LatticeKG)"]; P = test_d[0]
    cand = [i for i, p in enumerate(P) if any(e["cls"] == "GenitalInfection" for e in p) and
            any(e["cls"] == "EGFRDecline" and e["lvl"] == "G" and e["hi"] - e["lo"] > 80 for e in p) and len(p) <= 12]
    pi = cand[0]; p = P[pi]
    sub = [(0,) + t[1:] for t in test_d[4] if t[0] == pi]
    sidx, slo, shi, sy = tensors(sub)
    with torch.no_grad():
        cf, rf, tr = mdl(test_d[1][pi:pi + 1], test_d[2][pi:pi + 1], test_d[3][pi:pi + 1], sidx, trace=True, sym=symfeat(sub))
        l, u = narrowed(cf, rf, slo, shi)
    events = []
    for k, e in enumerate(p):
        events.append(dict(k=k + 1, cls=e["cls"], recorded=ds(e["rec"]), lattice=e["lvl"],
                           valid=[ds(e["lo"]), ds(e["hi"])], true=ds(e["true"]),
                           x=[round(v, 3) for v in featurize(p)[k][:9]],
                           delta=round(tr[k]["delta"][0], 3), decay_fast=round(tr[k]["decay_fast"], 4),
                           decay_slow=round(tr[k]["decay_slow"], 4), hnorm=round(tr[k]["hnorm"], 3)))
    refs = []
    for j, t in enumerate(sub):
        a, b = float(l[j]), float(u[j]); ok = guard(t[5], a, b, P, pi)
        refs.append(dict(cls=t[5], original=[ds(t[7]), ds(t[8])], width_original=t[8] - t[7],
                         symbolic=[ds(t[2]), ds(t[3])], width_symbolic=t[3] - t[2],
                         after=[ds(a), ds(b)], width_after=round(b - a, 1), truth=ds(t[4]),
                         contains_truth=a <= t[4] <= b, guard="accepted" if ok else "rejected"))
    # clinical question: infection within 30 days of SGLT2 start?
    s = next(e["lo"] for e in p if e["cls"] == "SGLT2Start"); inf = next(r for r in refs if r["cls"] == "GenitalInfection")
    j = [t[5] for t in sub].index("GenitalInfection"); lo_i, hi_i = sub[j][7], sub[j][8]; a, b = float(l[j]), float(u[j])
    def verdict(x, y):
        if y <= s + 30: return "definitely yes"
        if x > s + 30: return "definitely no"
        return "possibly (p=%.2f, uniform)" % ((s + 30 - x + 1) / (y - x + 1))
    trace = dict(patient_index=pi, events=events, refinements=refs,
                 question="Did the genital infection start within 30 days of starting the SGLT2 inhibitor?",
                 sglt2_start=ds(s), answer_before=verdict(lo_i, hi_i), answer_after=verdict(a, b),
                 truth="yes" if sub[j][4] <= s + 30 else "no")
    (OUT / "ssm_trace.json").write_text(json.dumps(trace, indent=2)); print(json.dumps(trace, indent=2))
