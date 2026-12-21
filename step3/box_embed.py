"""Stage S3 (Phase 2 preview): box embeddings vs point embeddings for onset-date narrowing.

The question: can a learned temporal embedding live INSIDE the lattice, so that combining it with the
recorded range is just the lattice join (intersection)? A point embedding predicts one latency and needs an
arbitrary +/- band; a box embedding predicts an interval directly, so intersection with the lattice range is
its native operation and an empty intersection is a conflict, exactly as in the lattice.

Methods (all scored on the step-2 test split, interval score normalised by the recorded width, lower is better):
  lattice range alone          [lo, min(hi, FDA receipt)]
  practitioner rule            step 2's rule (rule_ranges.pkl), if present
  point embedding + band       drug and reaction embeddings -> MLP -> one latency; band set on calibration; join
  box embedding                same inputs -> a box [c - w, c + w]; trained with the interval score; join
  lattice-aware box            box that also sees the lattice range and is trained THROUGH the join
Boxes and the band are conformally calibrated on the 2022 split for 90% coverage. Writes results/box_embed.json.
"""
import json
import numpy as np, pandas as pd, torch, torch.nn as nn
from common3 import CFG, PROC, RES, log, save_json

C = CFG["box"]; A = C["alpha"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
S = 365.0                                              # days per unit in the network


def load():
    B = pd.read_pickle(PROC / "benchmark.pkl"); T = B["targets"].copy()
    T["pt"] = [str(p[0]) if len(p) else "" for p in T.pts]
    T["L0"] = T.lo.astype(float); T["U0"] = np.minimum(T.hi, T.init).astype(float)
    T = T[T.U0 >= T.L0].copy()
    try:
        keep = set(pd.read_pickle(PROC / "eval_targets.pkl"))
        T = T[(T.split != "test") | T.primaryid.isin(keep)].copy()
    except FileNotFoundError:
        pass
    return T


def tensors(T, dmap, pmap, kmap):
    f = lambda a: torch.tensor(np.asarray(a, float), dtype=torch.float32, device=dev)
    return dict(d=torch.tensor([dmap.get(x, 0) for x in T.drug], device=dev), p=torch.tensor([pmap.get(x, 0) for x in T.pt], device=dev),
                k=torch.tensor([kmap[x] for x in T.kind], device=dev), start=f(T.start), lo=f(T.L0), hi=f(T.U0),
                y=f(T.truth), w0=f(np.maximum(T.hi - T.lo, 1)))


class Net(nn.Module):
    def __init__(self, nd, np_, mode, dim):
        super().__init__(); self.mode = mode
        self.ed, self.ep, self.ek = nn.Embedding(nd, dim), nn.Embedding(np_, dim), nn.Embedding(4, 8)
        extra = 2 if mode == "aware" else 0
        self.f = nn.Sequential(nn.Linear(2 * dim + 8 + extra, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                               nn.Linear(64, 1 if mode == "point" else 2))

    def forward(self, b):
        x = [self.ed(b["d"]), self.ep(b["p"]), self.ek(b["k"])]
        if self.mode == "aware":
            x += [((b["lo"] - b["start"]) / S).unsqueeze(1), ((b["hi"] - b["start"]) / S).unsqueeze(1)]
        o = self.f(torch.cat(x, 1))
        if self.mode == "point":
            return o[:, 0] * S, None
        return o[:, 0] * S, nn.functional.softplus(o[:, 1]) * S          # centre latency, half-width


def iscore_t(l, u, y, w0):
    return ((u - l) + (2 / A) * torch.relu(l - y) + (2 / A) * torch.relu(y - u)) / w0


def interval(model, b, q=1.0, band=None):
    c, w = model(b); c = b["start"] + c
    w = (band if model.mode == "point" else w * q) if w is not None or band is not None else 0
    a, z = c - w, c + w
    l, u = torch.maximum(a, b["lo"]), torch.minimum(z, b["hi"])         # the lattice join
    empty = l > u
    return torch.where(empty, b["lo"], l), torch.where(empty, b["hi"], u), empty, c, w


def fit(mode, tr, nd, np_, seed):
    torch.manual_seed(seed); m = Net(nd, np_, mode, C["dim"]).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=C["lr"]); n = len(tr["y"]); bs = 4096
    for ep in range(C["epochs"]):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; b = {k: v[idx] for k, v in tr.items()}
            c, w = m(b); c = b["start"] + c
            if mode == "point":
                loss = (torch.abs(c - b["y"]) / b["w0"]).mean()
            elif mode == "box":
                loss = iscore_t(c - w, c + w, b["y"], b["w0"]).mean()
            else:                                      # trained through the join (soft: penalise empty joins)
                l, u = torch.maximum(c - w, b["lo"]), torch.minimum(c + w, b["hi"])
                loss = (iscore_t(torch.minimum(l, u), torch.maximum(l, u), b["y"], b["w0"]) + torch.relu(l - u) / b["w0"]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def calibrate(m, ca):
    """Point: half-width band in days for 90% coverage. Box: multiplier q on the half-width (normalised conformal)."""
    with torch.no_grad():
        c, w = m(ca); r = torch.abs(ca["start"] + c - ca["y"])
        s = r if m.mode == "point" else r / w.clamp(min=1.0)
        k = int(np.ceil((len(s) + 1) * (1 - A))) - 1
        return float(torch.sort(s).values[min(k, len(s) - 1)])


def evaluate(l, u, b, rare_mask):
    y, w0 = b["y"], b["w0"]
    isc = ((u - l) + (2 / A) * torch.relu(l - y) + (2 / A) * torch.relu(y - u)) / w0
    hit = (l <= y) & (y <= u)
    agg = lambda msk: dict(n=int(msk.sum()), coverage=round(float(hit[msk].float().mean()), 4),
                           width_ratio=round(float(((u - l) / w0)[msk].mean()), 4), interval_score=round(float(isc[msk].mean()), 4))
    allm = torch.ones_like(hit)
    return dict(all=agg(allm), rare_drugs=agg(rare_mask), common_drugs=agg(~rare_mask))


if __name__ == "__main__":
    T = load(); log(f"targets: {len(T)} on {dev}")
    tr_df = T[T.split == "train"]
    dmap = {d: i + 1 for i, d in enumerate(sorted(tr_df.drug.unique()))}; pmap = {p: i + 1 for i, p in enumerate(sorted(tr_df.pt.unique()))}
    kmap = {"month": 0, "quarter": 1, "year": 2, "relative": 3}
    tr, ca, te = (tensors(T[T.split == s], dmap, pmap, kmap) for s in ("train", "calib", "test"))
    Tt = T[T.split == "test"]
    ntr = tr_df.drug.value_counts(); cut = ntr.quantile(0.2)
    rare = torch.tensor([ntr.get(d, 0) <= cut for d in Tt.drug], device=dev)
    res = {"setup": dict(train=int(len(tr["y"])), calib=int(len(ca["y"])), test=int(len(te["y"])), device=dev, alpha=A,
                         epochs=C["epochs"], dim=C["dim"], seeds=C["seeds"])}
    res["lattice range alone"] = evaluate(te["lo"], te["hi"], te, rare)
    try:
        RR = pd.read_pickle(PROC / "rule_ranges.pkl"); M = dict(zip(RR["pid"], zip(RR["lo"], RR["hi"])))
        lr = torch.tensor([M.get(p, (a, z))[0] for p, a, z in zip(Tt.primaryid, Tt.L0, Tt.U0)], dtype=torch.float32, device=dev)
        ur = torch.tensor([M.get(p, (a, z))[1] for p, a, z in zip(Tt.primaryid, Tt.L0, Tt.U0)], dtype=torch.float32, device=dev)
        res["practitioner rule (step 2)"] = evaluate(lr, ur, te, rare)
    except FileNotFoundError:
        log("rule_ranges.pkl not found; skipping the practitioner-rule row")
    for mode, label in (("point", "point embedding + calibrated band, joined with lattice"),
                        ("box", "box embedding, joined with lattice"),
                        ("aware", "lattice-aware box (trained through the join)")):
        runs = []
        for seed in C["seeds"]:
            m = fit(mode, tr, len(dmap) + 1, len(pmap) + 1, seed); q = calibrate(m, ca)
            with torch.no_grad():
                l, u, empty, _, _ = interval(m, te, q=q, band=q)
            r = evaluate(l, u, te, rare); r["empty_joins (conflicts flagged)"] = round(float(empty.float().mean()), 4); runs.append(r)
            log(label, seed, r["all"])
        ms = lambda f: [round(float(np.mean([f(r) for r in runs])), 4), round(float(np.std([f(r) for r in runs])), 4)]
        res[label] = dict(all={k: ms(lambda r, k=k: r["all"][k]) for k in ("coverage", "width_ratio", "interval_score")},
                          rare_drugs={k: ms(lambda r, k=k: r["rare_drugs"][k]) for k in ("coverage", "interval_score")},
                          common_drugs={k: ms(lambda r, k=k: r["common_drugs"][k]) for k in ("coverage", "interval_score")},
                          empty_joins=ms(lambda r: r["empty_joins (conflicts flagged)"]))
    res["note"] = "mean and std over seeds as [mean, std]. Interval score: (width + 20 x miss) / recorded width; lower is better."
    save_json(res, "box_embed.json"); log(json.dumps({k: v.get("all") if isinstance(v, dict) else v for k, v in res.items()}, indent=1))
