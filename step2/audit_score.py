"""Scores a reviewed audit sheet: share of items the reviewer agreed with, per question set, with a 95% Wilson
interval. Run after filling the 'reviewer_verdict' column of results/audit_sheet.xlsx. Writes results/audit_result.json."""
import json, math
import pandas as pd
from common import RES, log


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 3), round((c + h) / d, 3)]


if __name__ == "__main__":
    xl = pd.read_excel(RES / "audit_sheet.xlsx", sheet_name=None)
    out = {}
    for name, df in xl.items():
        if "reviewer_verdict" not in df:
            continue
        v = df.reviewer_verdict.fillna("").astype(str).str.strip().str.lower()
        rev = v[v.isin(["agree", "disagree", "unclear"])]
        k, n = int((rev == "agree").sum()), int(rev.isin(["agree", "disagree"]).sum())
        out[name] = dict(reviewed=int(len(rev)), agree=k, disagree=int((rev == "disagree").sum()), unclear=int((rev == "unclear").sum()),
                         agreement=round(k / n, 4) if n else None, ci95=wilson(k, n),
                         disagreements=df.item[v == "disagree"].tolist())
    json.dump(out, open(RES / "audit_result.json", "w"), indent=1)
    log(json.dumps(out, indent=1))
