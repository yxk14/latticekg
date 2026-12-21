"""Generates small synthetic FAERS-format zips (same file layout and '$' format as the real ones)
so the whole pipeline can be tested without network access. Not real data."""
import io, random, zipfile, datetime as dt, json
from common import RAW, PROC, log

rng = random.Random(42)
DRUGS = [f"drug{i:02d}" for i in range(30)]
PTS = ["nausea", "rash", "headache", "hepatotoxicity", "injection site reaction", "fatigue", "dizziness", "diarrhoea"]
LAT = {(d, p): rng.choice([1, 3, 7, 14, 30, 60, 120]) * rng.uniform(0.7, 1.4) for d in DRUGS for p in PTS}


def fmt(d, gran):
    return "" if gran == "none" else d.strftime({"day": "%Y%m%d", "month": "%Y%m", "year": "%Y"}[gran])


def main():
    cases = []; pid = 100000
    for q in range(20):                       # 2019Q1 .. 2023Q4
        y, qq = 2019 + q // 4, q % 4 + 1
        qstart = dt.date(y, 3 * qq - 2, 1)
        for _ in range(900):
            drug = rng.choices(DRUGS, weights=[1 / (i + 1) for i in range(len(DRUGS))])[0]
            pt = rng.choice(PTS)
            start = qstart - dt.timedelta(days=rng.randint(30, 400))
            onset = start + dt.timedelta(days=max(0, int(rng.lognormvariate(0, 0.5) * LAT[(drug, pt)])))
            init = max(onset, qstart) + dt.timedelta(days=rng.randint(0, 80))
            sg = rng.choices(["day", "month", "none"], [0.7, 0.2, 0.1])[0]
            og = rng.choices(["day", "month", "year", "none"], [0.5, 0.25, 0.1, 0.15])[0]
            cid = pid; pid += 1
            cases.append(dict(q=(y, qq), caseid=cid, v=1, drug=drug, pt=pt, start=fmt(start, sg), onset=fmt(onset, og),
                              init=init, fda=init, fatal=False))
            if rng.random() < 0.2:            # follow-up next quarter, sometimes adding a fatal outcome
                fq = (y + (qq == 4), qq % 4 + 1); fda = init + dt.timedelta(days=rng.randint(30, 120))
                cases.append(dict(q=fq, caseid=cid, v=2, drug=drug, pt=pt, start=fmt(start, sg), onset=fmt(onset, og),
                                  init=init, fda=fda, fatal=rng.random() < 0.25))
    by_q = {}
    for c in cases:
        by_q.setdefault(c["q"], []).append(c)
    for (y, qq), cs in by_q.items():
        if y > 2023:
            continue
        tag = f"{str(y)[2:]}Q{qq}"
        demo = ["primaryid$caseid$caseversion$i_f_code$event_dt$mfr_dt$init_fda_dt$fda_dt$rept_cod$age$age_cod$sex$rept_dt$occr_country"]
        drug = ["primaryid$caseid$drug_seq$role_cod$drugname$prod_ai"]
        reac = ["primaryid$caseid$pt$drug_rec_act"]; ther = ["primaryid$caseid$dsg_drug_seq$start_dt$end_dt$dur$dur_cod"]
        outc = ["primaryid$caseid$outc_cod"]
        for c in cs:
            p = f"{c['caseid']}{c['v']}"
            demo.append(f"{p}${c['caseid']}${c['v']}$I${c['onset']}$${c['init']:%Y%m%d}${c['fda']:%Y%m%d}$EXP$55$YR$F${c['init']:%Y%m%d}$US")
            drug.append(f"{p}${c['caseid']}$1$PS${c['drug'].upper()}${c['drug'].upper()}")
            reac.append(f"{p}${c['caseid']}${c['pt']}$"); ther.append(f"{p}${c['caseid']}$1${c['start']}$$$")
            if c["fatal"]:
                outc.append(f"{p}${c['caseid']}$DE")
        buf = RAW / f"faers_ascii_{y}Q{qq}.zip"
        with zipfile.ZipFile(buf, "w") as z:
            for name, lines in [("DEMO", demo), ("DRUG", drug), ("REAC", reac), ("THER", ther), ("OUTC", outc)]:
                z.writestr(f"ASCII/{name}{tag}.txt", "\n".join(lines) + "\n")
    json.dump({"atc": {d: ("A10BA" if i % 3 == 0 else "L04AB" if i % 3 == 1 else None) for i, d in enumerate(DRUGS)},
               "labels": {d: ["2020-06-01", "2022-03-15"] for d in DRUGS[:10]}}, open(PROC / "enrichment.json", "w"))
    log(f"synthetic FAERS-format zips written: {len(by_q)} quarters, {len(cases)} report versions")


if __name__ == "__main__":
    main()
