"""Stage 2: parse FAERS ASCII zips into compact tables for the top-K primary-suspect drugs.
Pass 1 counts primary-suspect (PS) active ingredients across all quarters; pass 2 keeps only
reports whose PS drug is in the top K. All case versions are kept (needed for as-of questions)."""
import io, re, zipfile, collections, json
import pandas as pd
from common import CFG, RAW, PROC, log

ALIAS = {"i_f_cod": "i_f_code", "outc_code": "outc_cod"}
KEEP = {
    "demo": ["primaryid", "caseid", "caseversion", "event_dt", "init_fda_dt", "fda_dt", "rept_dt", "age", "age_cod", "sex", "occr_country"],
    "drug": ["primaryid", "caseid", "drug_seq", "role_cod", "prod_ai", "drugname"],
    "reac": ["primaryid", "pt"],
    "ther": ["primaryid", "dsg_drug_seq", "start_dt", "end_dt"],
    "outc": ["primaryid", "outc_cod"],
}


def member(z, kind):
    for n in z.namelist():
        b = n.split("/")[-1].lower()
        if re.fullmatch(kind + r"\d{2}q[1-4]\.txt", b):
            return n
    return None


def read(z, kind):
    n = member(z, kind)
    if n is None:
        return pd.DataFrame(columns=KEEP[kind])
    raw = z.read(n).decode("latin-1")
    df = pd.read_csv(io.StringIO(raw), sep="$", dtype=str, quoting=3, on_bad_lines="skip", engine="c", index_col=False)
    df.columns = [ALIAS.get(c.strip().lower(), c.strip().lower()) for c in df.columns]
    for c in KEEP[kind]:
        if c not in df.columns:
            df[c] = None
    return df[KEEP[kind]]


def norm_drug(s):
    s = str(s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s if s and s not in ("nan", "none", "unknown") else None


def zips():
    return sorted(RAW.glob("faers_ascii_*.zip"))


if __name__ == "__main__":
    counts = collections.Counter()
    for p in zips():
        with zipfile.ZipFile(p) as z:
            d = read(z, "drug")
        ps = d[d.role_cod.str.upper().eq("PS")]
        counts.update(ps.prod_ai.map(norm_drug).dropna())
        log(f"pass 1 {p.name}: {len(ps)} PS rows")
    top = [d for d, _ in counts.most_common(CFG["top_k_drugs"])]
    json.dump({"top_drugs": top, "counts": {d: counts[d] for d in top}}, open(PROC / "top_drugs.json", "w"), indent=1)
    topset = set(top); parts = collections.defaultdict(list)
    for p in zips():
        q = re.search(r"(\d{4}[qQ][1-4])", p.name).group(1).upper()
        with zipfile.ZipFile(p) as z:
            t = {k: read(z, k) for k in KEEP}
        d = t["drug"]; d["prod_ai_n"] = d.prod_ai.map(norm_drug)
        ps = d[d.role_cod.str.upper().eq("PS") & d.prod_ai_n.isin(topset)]
        ids = set(ps.primaryid)
        for k, df in t.items():
            df = df[df.primaryid.isin(ids)].copy(); df["quarter"] = q; parts[k].append(df)
        log(f"pass 2 {q}: kept {len(ids)} reports")
    for k, lst in parts.items():
        pd.concat(lst, ignore_index=True).to_pickle(PROC / f"{k}.pkl")
    log("parsed tables written to data/processed/")
