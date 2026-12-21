"""Stage 5: onset-date narrowing on real FAERS data.

Each drug has one state, scanned over its reports in RECORDED-time order (FDA receipt).
For a target report, the head reads the drug's state just BEFORE that report was recorded
(no leakage), plus the report's own coarsened range, and proposes a narrower range inside the
axiom-narrowed range R_sym. All methods are conformally calibrated to the same 1 - alpha target.

Methods: recorded range | symbolic (axioms) | fixed shrink | empirical latency quantiles |
no-state MLP | GRU state | SSM state | SSM state + ontology gating (event classes + ATC hierarchy).
"""
import json, math, random, time
from collections import defaultdict
import numpy as np, pandas as pd, torch, torch.nn as nn
from common import CFG, PROC, RES, log

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["Report", "FatalReport", "LabelRevision"]
CLASS_ANC = {"Report": ["Report", "ReportEvent"], "FatalReport": ["FatalReport", "Report", "ReportEvent"], "LabelRevision": ["LabelRevision"]}
END = {"LabelRevision"}
KINDS = ["month", "quarter", "year", "relative"]
LV = {"E": 0, "G": 1, "R": 2, "U": 3}
Y = 365.0


# ---------------------------------------------------------------- data
def prepare(B):
    T, S, enrich = B["targets"], B["streams"], B["enrich"]
    pts = pd.Series([e["pt"] for ev in S.values() for e in ev if e["pt"]]).value_counts()
    vocab = {p: i + 1 for i, p in enumerate(pts.index[:500])}
    drugs = sorted(S); d_ix = {d: i for i, d in enumerate(drugs)}
    # ATC hierarchy nodes: A, A10, A10B, A10BA, drug
    nodes = {}; anc = {}
    for d in drugs:
        code = (enrich.get("atc") or {}).get(d) or ""
        chain = [code[:1], code[:3], code[:4], code[:5]] if code else []
        chain = ["ATC:" + c for c in chain if c] + ["DRUG:" + d]
        for c in chain:
            nodes.setdefault(c, len(nodes))
        anc[d] = [nodes[c] for c in chain]
    tmap = T.set_index("primaryid")
    seqs = []
    for d in drugs:
        ev = S[d]; L = len(ev)
        X = np.zeros((L, 14), np.float32); C = np.zeros(L, np.int64); P = np.zeros(L, np.int64); prev = ev[0]["rec"] if ev else 0
        tgt = []
        for k, e in enumerate(ev):
            rec = e["rec"]; C[k] = CLASSES.index(e["cls"]); P[k] = vocab.get(e["pt"], 0)
            if e["onset"]:
                lo, hi, lv = e["onset"]; X[k, 0] = np.clip((lo - rec) / Y, -20, 1); X[k, 1] = np.clip((hi - rec) / Y, -20, 1)
                X[k, 2] = min((hi - lo) / Y, 5); X[k, 3 + LV[lv]] = 1
            else:
                X[k, 3 + LV["U"]] = 1
            if e["start"]:
                lo, hi, lv = e["start"]; X[k, 7] = np.clip((lo - rec) / Y, -20, 1); X[k, 8 + min(LV[lv], 2)] = 1
            else:
                X[k, 11] = 1
            X[k, 12] = math.log1p(max(rec - prev, 0)) / 5; X[k, 13] = (rec - 6000) / 3650; prev = rec
            if e["pid"] in tmap.index:
                t = tmap.loc[e["pid"]]
                tgt.append(dict(k=k, pid=e["pid"], split=t.split, start=int(t.start), lo=int(t.lo), hi=int(t.hi),
                                slo=int(t.sym_lo), shi=int(t.sym_hi), truth=int(t.truth), kind=t.kind,
                                pt=vocab.get(t.pts[0] if len(t.pts) else "", 0), fatal=float(t.fatal), drug=d))
        seqs.append(dict(drug=d, X=X, C=C, P=P, tgt=tgt, anc=anc[d]))
    return seqs, vocab, nodes


def tfeat(t):
    s = t["start"]
    f = [(t["slo"] - s) / Y, (t["shi"] - s) / Y, (t["shi"] - t["slo"]) / Y, (t["lo"] - s) / Y, (t["hi"] - s) / Y, t["fatal"]]
    f += [1.0 if t["kind"] == k else 0.0 for k in KINDS]
    q = t.get("eq", (0.0, 365.0)); f += [q[0] / Y, q[1] / Y]      # empirical latency prior (training split only)
    w = max(t["shi"] - t["slo"], 1)                                 # same prior as positions inside R_sym (0..1)
    f += [float(np.clip((s + q[0] - t["slo"]) / w, -1, 2)), float(np.clip((s + q[1] - t["slo"]) / w, -1, 2)),
          float(np.clip((s - t["slo"]) / w, -1, 2))]
    return f


# ---------------------------------------------------------------- models
class Encoder(nn.Module):
    def __init__(self, kind, n_nodes, V, N, H):
        super().__init__(); self.kind = kind; self.N = N
        self.pt = nn.Embedding(V + 1, 16); self.inp = nn.Linear(14 + 16, H)
        if kind in ("ssm", "gated"):
            self.A_log = nn.Parameter(torch.log(torch.linspace(0.02, 3.0, N)))
            self.B = nn.Parameter(torch.randn(N, H) * 0.05); self.w_delta = nn.Linear(H, 1)
            if kind == "gated":
                cls_nodes = sorted({c for v in CLASS_ANC.values() for c in v})
                self.cls_ix = {c: i for i, c in enumerate(cls_nodes)}
                self.B_cls = nn.Parameter(torch.zeros(len(cls_nodes), N, H))
                self.atc_bias = nn.Embedding(n_nodes, H); nn.init.zeros_(self.atc_bias.weight)
                self.gamma = nn.Parameter(torch.tensor(1.0))
                M = torch.zeros(len(CLASSES), len(cls_nodes))
                for i, c in enumerate(CLASSES):
                    for a in CLASS_ANC[c]:
                        M[i, self.cls_ix[a]] = 1
                self.register_buffer("cls_mask", M)
        elif kind == "gru":
            self.cell = nn.GRUCell(H, N)

    def step(self, h, x, c, p, anc_bias):
        u = torch.tanh(self.inp(torch.cat([x, self.pt(p)], -1)) + anc_bias)
        if self.kind == "gru":
            return self.cell(u, h)
        A = -torch.exp(self.A_log)
        delta = nn.functional.softplus(self.w_delta(u)).squeeze(-1)
        if self.kind == "gated":
            end = torch.tensor([CLASSES[i] in END for i in c.tolist()], device=x.device, dtype=x.dtype)
            delta = delta + nn.functional.softplus(self.gamma) * end
            Bc = self.B + torch.einsum("bk,knh->bnh", self.cls_mask[c], self.B_cls)
            Bu = torch.einsum("bnh,bh->bn", Bc, u)
        else:
            Bu = u @ self.B.T
        return torch.exp(delta[:, None] * A) * h + delta[:, None] * Bu


class Narrower(nn.Module):
    def __init__(self, kind, n_nodes, V, N=64, H=48):
        super().__init__(); self.kind = kind; self.N = N
        self.enc = None if kind == "nostate" else Encoder(kind, n_nodes, V, N, H)
        self.node = nn.Embedding(n_nodes, 16)      # drug identity; gated sums the ATC ancestors
        self.tpt = nn.Embedding(V + 1, 16)
        self.head = nn.Sequential(nn.Linear(N + 15 + 32, 96), nn.GELU(), nn.Linear(96, 2))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def drug_vec(self, anc):
        ids = torch.tensor(anc if self.kind == "gated" else anc[-1:], device=DEV)
        return self.node(ids).sum(0)

    def anc_bias(self, anc):
        if self.kind != "gated":
            return 0.0
        return self.enc.atc_bias(torch.tensor(anc, device=DEV)).sum(0)

    def predict(self, h, t_feats, t_pt, dvec):
        """Residual on the empirical-latency prior: the head starts exactly at the prior interval
        (last layer zero-initialized) and learns corrections from the state, so any gain over the
        'empirical latency' baseline is attributable to the state / ontology."""
        z = self.head(torch.cat([h, t_feats, self.tpt(t_pt), dvec.expand(len(t_feats), -1)], -1))
        f0, f1 = t_feats[:, 12].clamp(0, 1), t_feats[:, 13].clamp(0, 1)
        cf = ((f0 + f1) / 2 + 0.5 * torch.tanh(z[:, 0])).clamp(0, 1)
        rf = ((f1 - f0).clamp(0.02, 1) * torch.exp(z[:, 1].clamp(-4, 4))).clamp(0.01, 1)
        return cf, rf


def interval(cf, rf, lo, hi):
    w = hi - lo; c = lo + w * cf; r = 0.5 * w * rf
    return c, r, torch.maximum(lo, c - r), torch.minimum(hi, c + r)


def iscore(l, u, y, a):
    return (u - l) + (2 / a) * torch.relu(l - y) + (2 / a) * torch.relu(y - u)


def run_seq(model, s, train, opt=None):
    """Scan one drug stream; returns predictions (c, r) for every target. TBPTT for training."""
    X = torch.tensor(s["X"], device=DEV); C = torch.tensor(s["C"], device=DEV); P = torch.tensor(s["P"], device=DEV)
    by_k = defaultdict(list)
    for t in s["tgt"]:
        by_k[t["k"]].append(t)
    h = torch.zeros(1, model.N, device=DEV); out = {}; chunk = CFG["model"]["chunk"]
    losses = []; dvec = model.drug_vec(s["anc"]); ab = model.anc_bias(s["anc"]) if model.enc else 0.0
    a = CFG["alpha"]
    for k in range(len(X)):
        if k in by_k:   # predict BEFORE this report is folded into the state
            ts = by_k[k]
            tf = torch.tensor([tfeat(t) for t in ts], device=DEV, dtype=torch.float)
            tp = torch.tensor([t["pt"] for t in ts], device=DEV)
            cf, rf = model.predict(h.expand(len(ts), -1), tf, tp, dvec)
            lo = torch.tensor([t["slo"] for t in ts], device=DEV, dtype=torch.float)
            hi = torch.tensor([t["shi"] for t in ts], device=DEV, dtype=torch.float)
            c, r, l, u = interval(cf, rf, lo, hi)
            for i, t in enumerate(ts):
                out[t["pid"]] = (float(c[i].detach()), float(r[i].detach()))
            if train:
                m = torch.tensor([t["split"] == "train" for t in ts], device=DEV)
                if m.any():
                    y = torch.tensor([t["truth"] for t in ts], device=DEV, dtype=torch.float)
                    losses.append((iscore(l, u, y, a) / (hi - lo).clamp(min=1))[m])
        if model.enc is not None:
            h = model.enc.step(h, X[k:k + 1], C[k:k + 1], P[k:k + 1], ab)
        if train and (k + 1) % chunk == 0 and losses:
            loss = torch.cat(losses).mean(); opt.zero_grad(); loss.backward(); opt.step()
            losses = []; h = h.detach(); dvec = model.drug_vec(s["anc"]); ab = model.anc_bias(s["anc"]) if model.enc else 0.0
    if train and losses:
        loss = torch.cat(losses).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return out


def fit(kind, seqs, n_nodes, V, seed):
    torch.manual_seed(seed); random.seed(seed)
    m = Narrower(kind, n_nodes, V, CFG["model"]["state_dim"], CFG["model"]["hidden"]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=CFG["model"]["lr"])
    for ep in range(CFG["model"]["epochs"]):
        order = list(range(len(seqs))); random.shuffle(order); t0 = time.time()
        m.train()
        for i in order:
            if any(t["split"] == "train" for t in seqs[i]["tgt"]):
                run_seq(m, seqs[i], True, opt)
        log(f"  {kind} seed {seed} epoch {ep + 1}/{CFG['model']['epochs']} ({time.time() - t0:.0f}s)")
    m.eval(); preds = {}
    with torch.no_grad():
        for s in seqs:
            preds.update(run_seq(m, s, False))
    return preds


# ---------------------------------------------------------------- baselines, calibration, metrics
def empirical(T):
    tr = T[T.split == "train"]; lat = tr.truth - tr.start
    by_pair = defaultdict(list); by_drug = defaultdict(list)
    for (_, x), l in zip(tr.iterrows(), lat):
        by_pair[(x.drug, x.pts[0] if len(x.pts) else "")].append(l); by_drug[x.drug].append(l)
    g = np.quantile(lat, [0.05, 0.95]) if len(lat) else np.array([0, 365])
    out = {}; qs = {}
    for _, x in T.iterrows():
        v = by_pair.get((x.drug, x.pts[0] if len(x.pts) else ""), [])
        q = np.quantile(v, [0.05, 0.95]) if len(v) >= 20 else (np.quantile(by_drug[x.drug], [0.05, 0.95]) if len(by_drug[x.drug]) >= 20 else g)
        lo, hi = max(x.sym_lo, x.start + q[0]), min(x.sym_hi, x.start + q[1])
        if hi < lo:
            lo, hi = x.sym_lo, x.sym_hi
        out[x.primaryid] = ((lo + hi) / 2, (hi - lo) / 2); qs[x.primaryid] = (float(q[0]), float(q[1]))
    return out, qs


def conformal(preds, T, a):
    """Normalized split conformal: score = |y - c| / r on the calibration split."""
    cal = T[T.split == "calib"]
    sc = np.array([abs(y - preds[p][0]) / max(preds[p][1], 1.0) for p, y in zip(cal.primaryid, cal.truth) if p in preds])
    if len(sc) == 0:
        return 1.0
    n = len(sc); q = np.quantile(sc, min(1.0, math.ceil((n + 1) * (1 - a)) / n))
    return float(q)


def evaluate(name, preds, T, a, q=1.0, rare=set()):
    te = T[T.split == "test"]; rows = []
    for _, x in te.iterrows():
        if x.primaryid not in preds:
            continue
        c, r = preds[x.primaryid]
        if name == "recorded range":
            l, u = x.lo, x.hi
        else:
            l, u = max(x.sym_lo, c - q * r), min(x.sym_hi, c + q * r)
        w0 = max(x.hi - x.lo, 1)
        rows.append(dict(hit=l <= x.truth <= u, wr=(u - l) / w0, wd=u - l,
                         isc=((u - l) + (2 / a) * max(l - x.truth, 0) + (2 / a) * max(x.truth - u, 0)) / w0,
                         rare=x.drug in rare, kind=x.kind, l=l, u=u, pid=x.primaryid))
    D = pd.DataFrame(rows)
    def agg(d):
        return dict(n=int(len(d)), coverage=round(float(d.hit.mean()), 3), width_ratio=round(float(d.wr.mean()), 3),
                    mean_width_days=round(float(d.wd.mean()), 1), interval_score=round(float(d.isc.mean()), 3))
    res = dict(all=agg(D), rare_drugs=agg(D[D.rare]) if D.rare.any() else None, common_drugs=agg(D[~D.rare]),
               by_kind={k: agg(g) for k, g in D.groupby("kind")}, conformal_q=round(q, 3))
    return res, D


if __name__ == "__main__":
    B = pd.read_pickle(PROC / "benchmark.pkl"); T = B["targets"]; a = CFG["alpha"]
    # Fix 1 (real-data run): 'onset <= report date' was violated in ~1% of FAERS reports, so only the
    # FDA-receipt axiom is kept. Report the violation rate as a data-quality finding.
    viol = float((T.truth > T.sym_hi).mean())
    T["sym_lo"], T["sym_hi"] = T.lo, np.minimum(T.hi, T.init)
    # Fix 2: every method is scored on the SAME targets — those inside the subsampled drug streams.
    in_streams = {e["pid"] for ev in B["streams"].values() for e in ev if e["pid"]}
    n_all = len(T); T = T[T.primaryid.isin(in_streams)].copy(); B["targets"] = T
    seqs, vocab, nodes = prepare(B)
    ntr = T[T.split == "train"].drug.value_counts()
    # Fix 3: 'rare' = bottom 20% of drugs by training targets (the fixed threshold matched only 3 drugs)
    cut = ntr.quantile(0.2) if len(ntr) else 0
    rare = {d for d in T.drug.unique() if ntr.get(d, 0) <= cut}
    log(f"device {DEV}; {len(seqs)} drug streams; {len(T)} targets; {len(rare)} rare drugs")
    R = {"setup": dict(targets=T.split.value_counts().to_dict(), targets_before_stream_filter=n_all, drugs=len(seqs),
                       rare_drugs=len(rare), rare_cut_train_targets=float(cut), report_date_axiom_violation_rate=round(viol, 4),
                       alpha=a, device=str(DEV))}
    pd.to_pickle(T.primaryid.tolist(), PROC / "eval_targets.pkl")
    all_preds = {}
    base = {"recorded range": {p: ((lo + hi) / 2, (hi - lo) / 2) for p, lo, hi in zip(T.primaryid, T.lo, T.hi)},
            "symbolic (axioms)": {p: ((lo + hi) / 2, (hi - lo) / 2) for p, lo, hi in zip(T.primaryid, T.sym_lo, T.sym_hi)},
            }
    emp, emp_q = empirical(T); base["empirical latency"] = emp
    for s in seqs:                      # hybrid: learned models also see the empirical latency prior
        for t in s["tgt"]:
            t["eq"] = emp_q.get(t["pid"], (0.0, 365.0))
    for n, p in base.items():
        q = 1.0 if n in ("recorded range", "symbolic (axioms)") else conformal(p, T, a)
        R[n], _ = evaluate(n, p, T, a, q, rare); all_preds[n] = (p, q)
    # fixed shrink: one global fraction of the symbolic range, conformal-calibrated
    fs = {p: ((lo + hi) / 2, (hi - lo) / 4) for p, lo, hi in zip(T.primaryid, T.sym_lo, T.sym_hi)}
    q = conformal(fs, T, a); R["fixed shrink"], _ = evaluate("fixed", fs, T, a, q, rare); all_preds["fixed shrink"] = (fs, q)
    for kind, label in [("nostate", "no-state MLP"), ("gru", "GRU state"), ("ssm", "SSM state"), ("gated", "SSM + ontology gating")]:
        runs = []
        for seed in CFG["model"]["seeds"]:
            p = fit(kind, seqs, len(nodes), len(vocab), seed); q = conformal(p, T, a)
            r, D = evaluate(label, p, T, a, q, rare); runs.append(r)
            if seed == CFG["model"]["seeds"][0]:
                all_preds[label] = (p, q)
        def ms(key, part="all"):
            v = [r[part][key] for r in runs if r[part]]
            return [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)] if v else None
        R[label] = dict(all={k: ms(k) for k in ("coverage", "width_ratio", "mean_width_days", "interval_score")},
                        rare_drugs={k: ms(k, "rare_drugs") for k in ("coverage", "width_ratio", "interval_score")},
                        common_drugs={k: ms(k, "common_drugs") for k in ("coverage", "width_ratio", "interval_score")},
                        seeds=len(runs), note="mean, std over seeds")
        json.dump(R, open(RES / "narrowing.json", "w"), indent=1)
    pd.to_pickle(all_preds, PROC / "narrowing_preds.pkl")
    json.dump(R, open(RES / "narrowing.json", "w"), indent=1)
    log("narrowing results written to results/narrowing.json")
