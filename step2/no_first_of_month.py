"""Onset questions and narrowing scores WITHOUT first-of-month gold dates (engine stages only, no retraining).

Reports whose exact onset date falls on the 1st of a month (probable placeholders) are dropped BEFORE the exact onset
is coarsened and hidden. Seed, coarsening mix (month 40 / quarter 30 / year 15 / after-start 15) and the
2021 / 2022 / 2023+ receipt-date split are those of build_benchmark.py. The engine stages are then rerun on the
remaining targets (restricted, as before, to the stage-5 evaluation subset eval_targets.pkl):
  - QA-B "onset within 30 days": date-stamp KG vs the lattice (uniform p, onset-delay statistics p) and the soft
    axioms of the practitioner rule (qa_eval.qa_window).
  - narrowing: recorded range, hard / soft axioms, statistics everywhere, practitioner rule (rules_eval.py).
The learned models are not retrained, so the 'refined interval' QA-B row is omitted.
Main condition: the exclusion applied to benchmark.pkl's own targets (every kept report keeps the hidden range the paper used).
Robustness condition: build_benchmark.targets rerun with seed 0 and the exclusion before coarsening (ranges redrawn).
Nothing under data/ is modified.  Usage: LKG_RESULTS=../results/step2 python3 no_first_of_month.py
Outputs: <LKG_RESULTS>/qa_b_no_first_of_month.csv, narrowing_no_first_of_month.csv, no_first_of_month.json
"""
import json, csv, random, datetime as dt, time
import numpy as np, pandas as pd
from common import CFG, PROC, RES, DAY0, iso_day, log
import build_benchmark as bb
import qa_eval as qe
import rules_eval as rl

N_BOOT, SEED = 1000, 0
W = CFG["qa"]["onset_window_days"]


# ---------------------------------------------------------------- targets, with an optional exclusion
def day_of_month(n):
    return (DAY0 + dt.timedelta(days=int(n))).day


def targets(r, drop_first_of_month):
    """build_benchmark.targets with (a) a fresh rng (same seed 0) and (b) the exclusion applied before coarsening."""
    bb.rng = random.Random(0)
    latest = r.sort_values("version").groupby("caseid").tail(1)
    ok = latest[latest.onset.map(lambda x: isinstance(x, tuple) and x[2] == "E") &
                latest.start.map(lambda x: isinstance(x, tuple) and x[2] == "E")].copy()
    ok["onset_day"] = ok.onset.map(lambda x: x[0]); ok["start_day"] = ok.start.map(lambda x: x[0])
    n_exact = len(ok)
    ok = ok[(ok.onset_day <= ok.init) & (ok.onset_day - ok.start_day).between(-30, 3650)]
    fom = ok.onset_day.map(day_of_month).eq(1)
    counts = dict(latest_reports_with_exact_onset_and_start=int(n_exact), candidate_reports=int(len(ok)),
                  candidates_with_onset_on_1st=int(fom.sum()), share_on_1st=round(float(fom.mean()), 4))
    if drop_first_of_month:
        ok = ok[~fom]
    out = []
    for _, x in ok.iterrows():
        lo, hi, kind, lvl = bb.coarsen(x.onset_day, x.start_day, x.init)
        if hi <= lo:
            continue
        s_hi = min(hi, x.init)
        if pd.notna(x.rept) and x.rept >= lo:
            s_hi = min(s_hi, int(x.rept))
        out.append(dict(primaryid=x.primaryid, caseid=x.caseid, drug=x.drug, pts=x.pts, fatal=x.fatal,
                        start=x.start_day, init=x.init, truth=x.onset_day, lo=lo, hi=hi, kind=kind, level=lvl,
                        sym_lo=lo, sym_hi=s_hi))
    T = pd.DataFrame(out)
    tr, ca = iso_day(CFG["split"]["train_until"]), iso_day(CFG["split"]["calib_until"])
    T["split"] = np.where(T.init <= tr, "train", np.where(T.init <= ca, "calib", "test"))
    return T, counts


# ---------------------------------------------------------------- bootstrap
def boot(cols, rng, n=N_BOOT):
    """cols: dict name -> per-item array. Paired bootstrap over items; returns {name: (mean, lo, hi)}."""
    M = {k: np.asarray(v, float) for k, v in cols.items()}; L = len(next(iter(M.values())))
    if L == 0:
        return {k: (None, None, None) for k in M}
    idx = rng.integers(0, L, size=(n, L))
    out = {}
    for k, v in M.items():
        b = v[idx].mean(axis=1)
        out[k] = (round(float(v.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4))
    return out


def flat(stats, prefix=""):
    d = {}
    for k, (m, lo, hi) in stats.items():
        d[prefix + k] = m; d[prefix + k + "_ci_lo"] = lo; d[prefix + k + "_ci_hi"] = hi
    return d


# ---------------------------------------------------------------- narrowing (rules_eval.py main, as a function)
def narrowing(T, condition):
    """Replicates rules_eval.py's main block on T; returns (per-item frames by method, findings)."""
    tabs = rl.latency_tables(T)
    slack = float(np.quantile(tabs[2], 0.01)) if len(tabs[2]) else -30.0
    slack = min(0.0, max(slack, -30.0))
    ca = T[T.split == "calib"]; dc = (ca.truth - ca.start).to_numpy()
    slack_cal = min(0.0, max(float(np.quantile(dc, 0.01)), -60.0)) if len(dc) else slack
    ntr = T[T.split == "train"].drug.value_counts(); cut = ntr.quantile(0.2)
    rare = {d for d in T.drug.unique() if ntr.get(d, 0) <= cut}
    gran = T.kind.isin(["month", "quarter", "year"]).to_numpy(); cal = (T.split == "calib").to_numpy()

    def variant(sl):
        lo_s, hi_s = rl.axioms(T, sl)
        st = [rl.stats_interval(x, l, u, tabs) for x, l, u in zip(T.itertuples(), lo_s, hi_s)]
        st_lo, st_hi = np.array([a for a, _ in st]), np.array([b for _, b in st])
        width = hi_s - lo_s; sweep = {}
        for th in (0, 30, 60, 90, 120, 180, 270, 365, 10**9):
            use = (width >= th) & gran
            L = np.where(use, st_lo, lo_s); U = np.where(use, st_hi, hi_s)
            sc = [rl.iscore(l, u, y, w) for l, u, y, w, c in zip(L, U, T.truth, T.hi - T.lo, cal) if c]
            sweep[str(th) if th < 10**9 else "never"] = round(float(np.mean(sc)), 4)
        best = min(sweep, key=sweep.get); th = 10**9 if best == "never" else int(best)
        use = (width >= th) & gran
        return dict(lo_s=lo_s, hi_s=hi_s, st_lo=st_lo, st_hi=st_hi, sweep=sweep, best=best, th=th,
                    lo=np.where(use, st_lo, lo_s), hi=np.where(use, st_hi, hi_s))

    V1, V2 = variant(slack), variant(slack_cal)
    pick = V2 if min(V2["sweep"].values()) < min(V1["sweep"].values()) else V1
    lo_h, hi_h = rl.axioms(T, 0.0)
    te = (T.split == "test").to_numpy(); Tt = T[te]
    methods = {"recorded range": (T.lo.to_numpy(float), T.hi.to_numpy(float)),
               "axioms, hard 'after start' (+ report-date axiom)": (lo_h, hi_h),
               "axioms, soft 'after start' (+ report-date axiom)": (V1["lo_s"], V1["hi_s"]),
               "statistics everywhere (soft axioms)": (V1["st_lo"], V1["st_hi"]),
               "PRACTITIONER RULE: statistics only for wide granular ranges": (V1["lo"], V1["hi"]),
               "axioms, soft 'after start', slack from calibration split": (V2["lo_s"], V2["hi_s"]),
               "PRACTITIONER RULE, slack from calibration split": (V2["lo"], V2["hi"]),
               "PRACTITIONER RULE (final pick, as rule_ranges.pkl)": (pick["lo"], pick["hi"])}
    per = {}
    for name, (L, U) in methods.items():
        L, U = L[te], U[te]
        per[name] = pd.DataFrame(dict(hit=(L <= Tt.truth.to_numpy()) & (Tt.truth.to_numpy() <= U),
                                      wr=(U - L) / np.maximum(Tt.hi - Tt.lo, 1), wd=U - L,
                                      isc=[rl.iscore(l, u, y, w) for l, u, y, w in zip(L, U, Tt.truth, Tt.hi - Tt.lo)],
                                      kind=Tt.kind.to_numpy(), rare=Tt.drug.isin(rare).to_numpy()))
    findings = dict(condition=condition, targets=int(len(T)), test_targets=int(te.sum()), rare_drugs=len(rare),
                    rare_cut_train_targets=float(cut), soft_bound_slack_days_train=round(slack, 1),
                    soft_bound_slack_days_calibration=round(slack_cal, 1),
                    slack_used_by_final_rule="calibration" if pick is V2 else "train",
                    chosen_threshold_days_train_slack=V1["best"], chosen_threshold_days_calibration_slack=V2["best"],
                    threshold_sweep_train_slack=V1["sweep"], threshold_sweep_calibration_slack=V2["sweep"],
                    report_date_axiom_violation_rate=round(float(((T.rept.notna()) & (T.truth > T.rept)).mean()), 4))
    soft = dict(zip(T.primaryid, zip(pick["lo_s"], pick["hi_s"])))
    return per, findings, soft


# ---------------------------------------------------------------- QA-B (qa_eval.qa_window without the pickle write)
def qa_window_items(T, soft):
    te = T[T.split == "test"]; rows = []; tables = qe.latency_table(T)
    for x in te.itertuples():
        cut = x.start + W; gold = x.truth <= cut
        lo, hi = x.sym_lo, x.sym_hi
        v = "yes" if hi <= cut else ("no" if lo > cut else "possible")
        pu = 1.0 if v == "yes" else 0.0 if v == "no" else (cut - lo + 1) / (hi - lo + 1)
        pe = 1.0 if v == "yes" else 0.0 if v == "no" else qe.p_prior(x, cut, tables)
        row = dict(primaryid=x.primaryid, kind=x.kind, gold=gold, v=v, pu=pu, pe=pe, ds=x.lo <= cut)
        slo, shi = soft[x.primaryid]
        vs = "yes" if shi <= cut else ("no" if slo > cut else "possible")
        row["vs"] = vs
        row["ps"] = 1.0 if vs == "yes" else 0.0 if vs == "no" else qe.p_prior(x._replace(sym_lo=slo, sym_hi=shi), cut, tables)
        rows.append(row)
    return pd.DataFrame(rows)


def qa_rows(D, condition):
    rows = []
    g = D.gold.to_numpy(bool)
    methods = {"date-stamp KG (forced first day)": (D.ds.astype(float).to_numpy(), None),
               "LatticeKG + uniform p": (D.pu.to_numpy(float), D.v.to_numpy()),
               "LatticeKG + onset-delay statistics p": (D.pe.to_numpy(float), D.v.to_numpy()),
               "soft axioms (practitioner rule) + onset-delay statistics p": (D.ps.to_numpy(float), D.vs.to_numpy())}
    for name, (p, v) in methods.items():
        definite = np.ones(len(D), bool) if v is None else (v != "possible")
        ans_yes = (p >= 0.5)
        cols = dict(accuracy=(ans_yes == g), brier=(p - g) ** 2, confidently_wrong=definite & (ans_yes != g),
                    share_definite=definite)
        for subset in ("all", "month", "quarter", "year", "relative"):
            sel = np.ones(len(D), bool) if subset == "all" else (D.kind.to_numpy() == subset)
            rng = np.random.default_rng(SEED)
            st = boot({k: c[sel] for k, c in cols.items()}, rng)
            da = (ans_yes == g)[sel & definite]
            rows.append(dict(condition=condition, method=name, subset=subset, n=int(sel.sum()), **flat(st),
                             definite_accuracy=round(float(da.mean()), 4) if len(da) else None, n_definite=int((sel & definite).sum())))
    return rows


def narrowing_rows(per, condition):
    rows = []
    for name, D in per.items():
        for subset in ("all", "rare drugs", "common drugs", "month", "quarter", "year", "relative"):
            sel = {"all": np.ones(len(D), bool), "rare drugs": D.rare.to_numpy(), "common drugs": ~D.rare.to_numpy()}.get(
                subset, D.kind.to_numpy() == subset)
            rng = np.random.default_rng(SEED)
            st = boot(dict(coverage=D.hit.to_numpy(float)[sel], width_ratio=D.wr.to_numpy(float)[sel],
                           interval_score=D.isc.to_numpy(float)[sel]), rng)
            rows.append(dict(condition=condition, method=name, subset=subset, n=int(sel.sum()), **flat(st),
                             mean_width_days=round(float(D.wd.to_numpy()[sel].mean()), 1) if sel.any() else None))
    return rows


def write_csv(rows, name):
    with open(RES / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    log("wrote", RES / name)


if __name__ == "__main__":
    t0 = time.time()
    B = pd.read_pickle(PROC / "benchmark.pkl"); r = B["reports"]; T0 = B["targets"]
    log(f"benchmark loaded in {time.time() - t0:.0f}s: {len(r):,} report versions, {len(T0):,} original targets")
    keep = set(pd.read_pickle(PROC / "eval_targets.pkl"))
    rept = r.drop_duplicates("primaryid").set_index("primaryid").rept
    summary = {"exclusion_rule": "the latest report version's exact onset date (event_dt) is day 1 of a month",
               "conditions": {
                   "all targets (original benchmark)": "benchmark.pkl targets as used by the paper's engine stages",
                   "no first-of-month onsets": "the same targets minus the excluded reports; every kept report keeps the hidden "
                                              "range the paper used (paired comparison; the exclusion commutes with the per-row coarsening draw)",
                   "no first-of-month onsets, coarsening redrawn": "build_benchmark.targets rerun with seed 0 and the exclusion applied "
                                              "before coarsening (robustness check: the random coarsening is redrawn)"}}
    qa_all, nr_all = [], []
    T_re, counts_re = targets(r, False)                 # rebuild without exclusion: does it reproduce benchmark.pkl?
    same = len(T_re) == len(T0) and set(T_re.primaryid) == set(T0.primaryid) and \
        bool((T_re.set_index("primaryid").kind == T0.set_index("primaryid").kind.reindex(T_re.primaryid).values).all())
    log("unfiltered rebuild reproduces benchmark.pkl targets:", same)
    summary["unfiltered_rebuild_matches_original_targets"] = same
    T_ex, counts_ex = targets(r, True)
    fom0 = T0.truth.map(day_of_month).eq(1)
    conds = [("all targets (original benchmark)", T0.copy(), dict(counts_re, note="targets from benchmark.pkl")),
             ("no first-of-month onsets", T0[~fom0].copy(), dict(counts_re, note="benchmark.pkl targets minus the exclusion")),
             ("no first-of-month onsets, coarsening redrawn", T_ex, counts_ex)]
    for condition, T, counts in conds:
        counts = dict(counts)
        T["sym_lo"], T["sym_hi"] = T.lo, np.minimum(T.hi, T.init)          # same axiom set as qa_eval.py (stage 6)
        counts["targets_after_coarsening"] = int(len(T))
        T = T[T.primaryid.isin(keep)].copy(); T["rept"] = T.primaryid.map(rept)
        counts["targets_in_stage5_eval_subset"] = int(len(T))
        counts["test_targets"] = int((T.split == "test").sum())
        counts["split"] = T.split.value_counts().to_dict()
        counts["kind_mix_test"] = T[T.split == "test"].kind.value_counts(normalize=True).round(4).to_dict()
        counts["share_onset_on_1st_in_test_targets"] = round(float(T[T.split == "test"].truth.map(day_of_month).eq(1).mean()), 4)
        per, findings, soft = narrowing(T, condition)
        D = qa_window_items(T, soft)
        qa_all += qa_rows(D, condition); nr_all += narrowing_rows(per, condition)
        summary[condition] = dict(counts=counts, narrowing=findings)
        log(condition, json.dumps(counts))
    base, excl = summary["all targets (original benchmark)"]["counts"], summary["no first-of-month onsets"]["counts"]
    summary["reports_excluded"] = dict(candidate_reports_with_onset_on_1st=counts_re["candidates_with_onset_on_1st"],
                                       share_of_candidates=counts_re["share_on_1st"],
                                       targets_removed=base["targets_after_coarsening"] - excl["targets_after_coarsening"],
                                       eval_subset_targets_removed=base["targets_in_stage5_eval_subset"] - excl["targets_in_stage5_eval_subset"],
                                       test_targets_removed=base["test_targets"] - excl["test_targets"],
                                       share_of_test_targets=base["share_onset_on_1st_in_test_targets"])
    write_csv(qa_all, "qa_b_no_first_of_month.csv"); write_csv(nr_all, "narrowing_no_first_of_month.csv")
    json.dump(summary, open(RES / "no_first_of_month.json", "w"), indent=1, default=str)
    log(json.dumps(summary["reports_excluded"]), f"total {(time.time() - t0) / 60:.1f} min")
