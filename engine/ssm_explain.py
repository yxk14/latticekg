"""Explains the state embedding with numbers.

Part A, hand-sized toy: a 3-channel state with interpretable, hand-set parameters, stepped
through one patient's events so every multiplication can be checked by hand.
Part B, trained model: trains the ontology-gated SSM from ssm_medical_demo.py, then
  (1) records the full 64-channel state after every event of the traced patient (heatmap data),
  (2) probes the final state with linear regression: can facts about the timeline be read back out?
  (3) compares states of different patients (cosine similarity) to show what 'similar state' means.
Writes results/ssm_explain.json.
"""
import json, math, random
from pathlib import Path
import numpy as np
import torch
import ssm_medical_demo as demo

OUT = Path(__file__).resolve().parent.parent / "results"


# ---------------- Part A: hand-sized toy ----------------
def toy():
    # channels: 0 = "recent glucose activity" (fast), 1 = "kidney concern" (slow), 2 = "on SGLT2 inhibitor" (very slow)
    a = np.array([-1.0, -0.05, -0.01])                      # A = diag(a); half-lives ln2/|a| = 0.69, 13.9, 69 units of Δ
    # each class writes a fixed pattern into the channels (B_c u collapsed to one vector per class here)
    write = {"Diagnosis": [0.5, 0.0, 0.0], "MetforminStart": [0.3, 0.0, 0.0], "HbA1cLab": [1.0, 0.0, 0.0],
             "EGFRDecline": [0.0, 1.0, 0.0], "DoseReduction": [0.0, 0.6, 0.0], "SGLT2Start": [0.0, 0.2, 1.0],
             "GenitalInfection": [0.2, 0.0, 0.3]}
    events = [("Diagnosis", 0.4), ("MetforminStart", 0.4), ("HbA1cLab", 0.1), ("HbA1cLab", 0.1),
              ("EGFRDecline", 2.0), ("DoseReduction", 1.2), ("HbA1cLab", 0.1), ("SGLT2Start", 0.5), ("GenitalInfection", 0.5)]
    h = np.zeros(3); rows = []
    for cls, delta in events:
        decay = np.exp(delta * a)
        inp = delta * np.array(write[cls])
        h = decay * h + inp
        rows.append(dict(event=cls, delta=delta, decay=[round(float(x), 3) for x in decay],
                         write=[round(float(x), 3) for x in inp], h=[round(float(x), 3) for x in h]))
    return dict(channels=["recent glucose activity (fast)", "kidney concern (slow)", "on SGLT2 inhibitor (very slow)"],
                a=a.tolist(), half_life_in_delta_units=[round(math.log(2) / abs(x), 2) for x in a], rows=rows)


# ---------------- Part B: trained model ----------------
def states_all(enc, X, C, M):
    with torch.no_grad():
        H, _ = enc(X, C, M)
    last = M.sum(1).long() - 1
    return H, H[torch.arange(len(H)), last]


def r2(Xtr, ytr, Xte, yte):
    Xtr1 = np.c_[Xtr, np.ones(len(Xtr))]; Xte1 = np.c_[Xte, np.ones(len(Xte))]
    w = np.linalg.lstsq(Xtr1, ytr, rcond=None)[0]; pred = Xte1 @ w
    return float(1 - ((yte - pred) ** 2).sum() / ((yte - yte.mean()) ** 2).sum())


def labels(P):
    out = []
    for p in P:
        t0 = p[0]["rec"]; T = p[-1]["rec"]
        g = lambda c: next((e for e in p if e["cls"] == c), None)
        dr, s, inf, eg = g("DoseReduction"), g("SGLT2Start"), g("GenitalInfection"), g("EGFRDecline")
        out.append(dict(
            years_since_dose_reduction=(T - dr["lo"]) / 365,
            years_since_sglt2_start=(T - s["lo"]) / 365,
            true_egfr_drop_years_from_first=(eg["true"] - t0) / 365,
            had_infection=1.0 if inf else 0.0,
            lag_egfr_to_dose_days=float(dr["lo"] - eg["true"]),
            egfr_range_midpoint_years=((eg["lo"] + eg["hi"]) / 2 - t0) / 365,
            n_hba1c=sum(e["cls"] == "HbA1cLab" for e in p),
            followup_years=(T - t0) / 365))
    return out


if __name__ == "__main__":
    torch.manual_seed(0); random.seed(0)
    train_d = demo.build(4000, 1); test_d = demo.build(1000, 2)
    model = demo.Refiner(demo.SSM(True)); demo.train(model, train_d)
    enc = model.enc
    Htr_all, Htr = states_all(enc, *train_d[1:4]); Hte_all, Hte = states_all(enc, *test_d[1:4])
    Ltr, Lte = labels(train_d[0]), labels(test_d[0])
    probes = {}
    for key in Ltr[0]:
        if key == "egfr_range_midpoint_years": continue
        ytr = np.array([l[key] for l in Ltr]); yte = np.array([l[key] for l in Lte])
        probes[key] = round(r2(Htr.numpy(), ytr, Hte.numpy(), yte), 3)
    # error in days for the hidden eGFR date: linear probe vs the recorded range's midpoint
    def fit_pred(key):
        ytr = np.array([l[key] for l in Ltr]); X1 = np.c_[Htr.numpy(), np.ones(len(Htr))]
        w = np.linalg.lstsq(X1, ytr, rcond=None)[0]; return np.c_[Hte.numpy(), np.ones(len(Hte))] @ w
    yt = np.array([l["true_egfr_drop_years_from_first"] for l in Lte]); mid = np.array([l["egfr_range_midpoint_years"] for l in Lte])
    lag = np.array([l["lag_egfr_to_dose_days"] for l in Lte])
    probes["eGFR_date_MAE_days_probe"] = round(float(np.abs(fit_pred("true_egfr_drop_years_from_first") - yt).mean() * 365), 1)
    probes["eGFR_date_MAE_days_range_midpoint"] = round(float(np.abs(mid - yt).mean() * 365), 1)
    probes["lag_MAE_days_probe"] = round(float(np.abs(fit_pred("lag_egfr_to_dose_days") - lag).mean()), 1)
    probes["lag_MAE_days_predict_mean"] = round(float(np.abs(np.array([l["lag_egfr_to_dose_days"] for l in Ltr]).mean() - lag).mean()), 1)
    # trace patient: full state matrix after each event
    P = test_d[0]
    cand = [i for i, p in enumerate(P) if any(e["cls"] == "GenitalInfection" for e in p) and
            any(e["cls"] == "EGFRDecline" and e["lvl"] == "G" and e["hi"] - e["lo"] > 80 for e in p) and len(p) <= 12]
    pi = cand[0]; n = len(P[pi])
    S = Hte_all[pi, :n].numpy()
    # which channels changed most at the two decisive events
    k_dr = next(k for k, e in enumerate(P[pi]) if e["cls"] == "DoseReduction")
    k_eg = next(k for k, e in enumerate(P[pi]) if e["cls"] == "EGFRDecline")
    jump_dr = np.abs(S[k_dr] - S[k_dr - 1]).argsort()[::-1][:5].tolist()
    jump_eg = np.abs(S[k_eg] - S[k_eg - 1]).argsort()[::-1][:5].tolist()
    A = (-torch.exp(enc.A_log)).detach().numpy()
    # cosine similarity between final states: same-shape patients vs different
    Hn = Hte.numpy() / np.linalg.norm(Hte.numpy(), axis=1, keepdims=True)
    inf = np.array([l["had_infection"] for l in Lte]); sims = Hn @ Hn.T
    same = sims[np.ix_(inf == 1, inf == 1)].mean(); diff = sims[np.ix_(inf == 1, inf == 0)].mean()
    nearest = sims[pi].argsort()[::-1][1:4].tolist()
    res = dict(toy=toy(), probes_R2_on_test=probes, trace_patient=pi,
               trace_events=[e["cls"] for e in P[pi]], state_matrix=S.round(3).tolist(),
               state_shape=[n, S.shape[1]], channel_a=A.round(3).tolist(),
               top_channels_changed_at_dose_reduction=jump_dr, top_channels_changed_at_egfr=jump_eg,
               mean_cosine_infection_vs_infection=round(float(same), 3),
               mean_cosine_infection_vs_none=round(float(diff), 3),
               nearest_patients_to_trace=[dict(idx=j, cos=round(float(sims[pi, j]), 3),
                                               classes=[e["cls"] for e in P[j] if e["cls"] != "HbA1cLab"]) for j in nearest])
    (OUT / "ssm_explain.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("state_matrix",)}, indent=1))
