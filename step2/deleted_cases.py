"""Stage 4a: collect the FDA's lists of deleted FAERS cases.

From 2019Q1 the quarterly ASCII zips include a file listing case IDs the FDA has deleted (for example
duplicates or reports withdrawn by the submitter). This script reads every zip already in data/raw (no
download), finds members whose name contains 'delete', and writes data/processed/deleted_cases.json.
build_benchmark.py then drops every version of those cases before anything else is computed.
"""
import json, re, zipfile
from common import RAW, PROC, log

ids, files = set(), []
for p in sorted(RAW.glob("faers_ascii_*.zip")):
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            if "delet" in n.lower() and n.lower().endswith(".txt"):
                files.append(f"{p.name}:{n}")
                for line in z.read(n).decode("latin-1").splitlines():
                    m = re.search(r"\d{5,}", line)          # first long number on the line is the case id
                    if m:
                        ids.add(m.group(0).lstrip("0") or "0")
json.dump({"files": files, "deleted_caseids": sorted(ids)}, open(PROC / "deleted_cases.json", "w"))
log(f"deleted-case lists: {len(files)} files, {len(ids):,} case ids")
