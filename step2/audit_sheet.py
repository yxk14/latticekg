"""Stage 6d: an audit sheet for checking the automatically generated answers by hand.

Samples 150 questions (50 QA-A, 50 QA-B, 50 QA-C; QA-A includes 20 leakage traps) and, for each, shows:
  * the question as the systems saw it and the benchmark's answer,
  * the raw FAERS fields the answer rests on (dates as they appear in the FAERS files, quarter, primaryid),
  * an INDEPENDENT recomputation from the raw parsed tables (data/processed/demo|drug|reac|ther|outc.pkl),
    written separately from the benchmark code, and whether it agrees.
A reviewer fills the 'reviewer_verdict' column (agree / disagree / unclear) and runs audit_score.py.
Outputs: results/audit_sheet.xlsx, results/audit_auto.json
"""
import json, random, re, datetime as dt
import pandas as pd
from common import PROC, RES, to_date, log

N = 50
rng = random.Random(11)


def raw_day(s):
    """FAERS date string -> (date, precision) without the benchmark's parser."""
    s = re.sub(r"\D", "", str(s or ""))
    try:
        if len(s) == 8:
            return dt.date(int(s[:4]), int(s[4:6]), int(s[6:])), "day"
        if len(s) == 6:
            return dt.date(int(s[:4]), int(s[4:6]), 1), "month"
        if len(s) == 4:
            return dt.date(int(s), 1, 1), "year"
    except ValueError:
        pass
    return None, None


def norm(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


if __name__ == "__main__":
    demo = pd.read_pickle(PROC / "demo.pkl").drop_duplicates()
    drug = pd.read_pickle(PROC / "drug.pkl").drop_duplicates()
    reac = pd.read_pickle(PROC / "reac.pkl").drop_duplicates()
    ther = pd.read_pickle(PROC / "ther.pkl").drop_duplicates()
    outc = pd.read_pickle(PROC / "outc.pkl").drop_duplicates()
    try:
        dele = set(json.load(open(PROC / "deleted_cases.json"))["deleted_caseids"])
    except FileNotFoundError:
        dele = set()
    demo["cid"] = demo.caseid.astype(str).str.strip().str.lstrip("0")
    demo = demo[~demo.cid.isin(dele)]
    D = demo.set_index("primaryid")
    sheets, auto = {}, {}

    # ---------------- QA-A
    A = pd.read_pickle(PROC / "qa_items_A.pkl"); A = A[A.set == "natural"]
    pick = pd.concat([A[A.trap].sample(min(20, A.trap.sum()), random_state=1),
                      A[~A.trap].sample(N - min(20, A.trap.sum()), random_state=1)])
    ps = drug[drug.role_cod.astype(str).str.upper().eq("PS")].copy(); ps["d"] = ps.prod_ai.map(norm)
    reac["p"] = reac.pt.map(norm)
    rows = []
    for x in pick.itertuples():
        pids = set(ps.primaryid[ps.d == x.drug]) & set(reac.primaryid[reac.p == x.pt]) & set(D.index)
        recs = []
        for pid in pids:
            r = D.loc[pid]; d_, _ = raw_day(r.fda_dt if str(r.fda_dt) not in ("", "nan", "None") else r.init_fda_dt)
            if d_:
                recs.append((d_, pid, r.caseid, r.caseversion, r.fda_dt, r.init_fda_dt))
        recs.sort()
        t = dt.date.fromisoformat(to_date(x.t))
        indep = bool(recs) and recs[0][0] <= t
        e = recs[0] if recs else (None,) * 6
        rows.append(dict(item=f"A{len(rows) + 1}", question=f"As of {t}, had the FDA received any report of '{x.pt}' with {x.drug} as primary suspect (2016-2025 files)?",
                         leakage_trap=bool(x.trap), benchmark_answer="yes" if x.gold else "no",
                         independent_recheck="yes" if indep else "no", auto_agree=(indep == bool(x.gold)),
                         earliest_report_primaryid=e[1], caseid=e[2], case_version=e[3], fda_dt_raw=e[4], init_fda_dt_raw=e[5],
                         reports_found=len(recs), onset_day_a_datestamp_KG_would_use=to_date(x.first_on),
                         reviewer_verdict="", reviewer_note=""))
    sheets["QA-A known as of t"] = pd.DataFrame(rows)

    # ---------------- QA-B
    B = pd.read_pickle(PROC / "qa_items_B.pkl").sample(N, random_state=2)
    rows = []
    for x in B.itertuples():
        r = D.loc[x.primaryid] if x.primaryid in D.index else None
        dseq = ps[ps.primaryid == x.primaryid].drug_seq.astype(str).tolist()
        th = ther[(ther.primaryid == x.primaryid) & ther.dsg_drug_seq.astype(str).isin(dseq)]
        ev_raw = r.event_dt if r is not None else None; st_raw = th.start_dt.iloc[0] if len(th) else None
        ev, evp = raw_day(ev_raw); st, stp = raw_day(st_raw)
        indep = (ev - st).days <= 30 if (ev and st and evp == "day" and stp == "day") else None
        shown = {"month": "the month", "quarter": "the quarter", "year": "the year", "relative": "only 'after therapy start'"}[x.kind]
        rows.append(dict(item=f"B{len(rows) + 1}", question=f"Did the reaction start within 30 days of therapy start ({to_date(x.start)})?",
                         what_systems_saw=f"onset hidden; shown as {shown}: [{to_date(x.lo)} .. {to_date(x.hi)}]",
                         benchmark_answer="yes" if x.gold else "no",
                         independent_recheck=None if indep is None else ("yes" if indep else "no"),
                         auto_agree=None if indep is None else (indep == bool(x.gold)),
                         primaryid=x.primaryid, caseid=x.caseid, event_dt_raw=ev_raw, therapy_start_dt_raw=st_raw,
                         lattice_answer=x.v, reviewer_verdict="", reviewer_note=""))
    sheets["QA-B onset within 30 days"] = pd.DataFrame(rows)

    # ---------------- QA-C
    C = pd.read_pickle(PROC / "qa_items_C.pkl").sample(N, random_state=3)
    rows = []
    for x in C.itertuples():
        v = demo[demo.caseid.astype(str) == str(x.caseid)].copy()
        v["recv"] = v.fda_dt.map(lambda s: raw_day(s)[0])
        v["fatal"] = v.primaryid.isin(set(outc.primaryid[outc.outc_cod.astype(str).str.upper().eq("DE")]))
        v = v.sort_values(["recv", "caseversion"])
        t = dt.date.fromisoformat(to_date(x.t))
        known = v[v.recv.notna() & (v.recv <= t)]
        indep = bool(known.fatal.iloc[-1]) if len(known) else False
        hist = "; ".join(f"v{a} received {b} {'FATAL' if f else 'not fatal'}" for a, b, f in zip(v.caseversion, v.fda_dt, v.fatal))
        rows.append(dict(item=f"C{len(rows) + 1}", question=f"As of {t}, was case {x.caseid} known to be fatal?",
                         benchmark_answer="yes" if x.gold else "no", independent_recheck="yes" if indep else "no",
                         auto_agree=(indep == bool(x.gold)), versions_raw=hist,
                         latest_version_KG_answer="yes" if x.latest else "no", reviewer_verdict="", reviewer_note=""))
    sheets["QA-C fatal as of t"] = pd.DataFrame(rows)

    for k, df in sheets.items():
        a = df.auto_agree.dropna()
        auto[k] = dict(items=int(len(df)), recheck_possible=int(len(a)), auto_agreement=round(float(a.mean()), 4) if len(a) else None,
                       disagreements=df[df.auto_agree == False].item.tolist())
    instr = pd.DataFrame({"How to review": [
        "Each row is one benchmark question with the answer the benchmark used as truth.",
        "The raw FAERS fields it rests on are in the same row (dates exactly as written in the FAERS files).",
        "'independent_recheck' recomputes the answer from the raw tables with separate code; 'auto_agree' compares the two.",
        "Please read the raw fields and write agree / disagree / unclear in 'reviewer_verdict' (add a note if not 'agree').",
        "QA-A: the answer is 'yes' if the earliest listed report was received on or before the date in the question.",
        "QA-B: compare the raw onset (event_dt) with the raw therapy start; 'yes' if the onset is at most 30 days after it.",
        "QA-C: walk the versions received on or before the date; 'yes' if the latest of them is marked FATAL.",
        "To check a record at the source, search the quarter's FAERS ASCII file for the primaryid.",
        "When done, save the file and run: python3 audit_score.py"]})
    with pd.ExcelWriter(RES / "audit_sheet.xlsx") as w:
        instr.to_excel(w, sheet_name="Instructions", index=False)
        for k, df in sheets.items():
            df.to_excel(w, sheet_name=k[:31], index=False)
    json.dump(auto, open(RES / "audit_auto.json", "w"), indent=1)
    log("audit sheet written: results/audit_sheet.xlsx; automatic re-check: " + json.dumps(auto))
