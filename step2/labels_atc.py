"""Stage 3 (optional enrichment): ATC drug classes (RxNav RxClass) for the ontology hierarchy,
and DailyMed label-version dates (label revisions become ontology 'end' events in each drug's stream).
Failures are tolerated: a drug without ATC gets a flat hierarchy, one without labels gets no revisions."""
import json, time, datetime as dt
import requests
from common import CFG, PROC, log

UA = {"User-Agent": "LatticeKG-research/0.1"}


def get(url, params):
    for i in range(3):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=30)
            if r.ok:
                return r.json()
        except Exception:
            pass
        time.sleep(1 + i)
    return None


def atc(drug):
    j = get("https://rxnav.nlm.nih.gov/REST/rxclass/class/byDrugName.json", {"drugName": drug, "relaSource": "ATC"})
    items = ((j or {}).get("rxclassDrugInfoList") or {}).get("rxclassDrugInfo") or []
    exact = [i for i in items if i["minConcept"].get("tty") == "IN" and i["minConcept"]["name"].lower() == drug.split(" ")[0]]
    pick = (exact or [i for i in items if i["minConcept"].get("tty") == "IN"] or items or [None])[0]
    return pick["rxclassMinConceptItem"]["classId"] if pick else None


def label_dates(drug):
    j = get("https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json", {"drug_name": drug, "pagesize": 100})
    rows = (j or {}).get("data") or []
    name = drug.split(" ")[0].upper()
    rows = [r for r in rows if name in r.get("title", "").upper()]
    if not rows:
        return []
    best = max(rows, key=lambda r: r.get("spl_version", 0))       # the setid with the longest history
    h = get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{best['setid']}/history.json", {})
    hist = ((h or {}).get("data") or {}).get("history") or []
    out = []
    for v in hist:
        try:
            out.append(dt.datetime.strptime(v["published_date"], "%b %d, %Y").date().isoformat())
        except Exception:
            pass
    return sorted(out)


if __name__ == "__main__":
    top = json.load(open(PROC / "top_drugs.json"))["top_drugs"]
    res = {"atc": {}, "labels": {}}
    for i, d in enumerate(top):
        if CFG["download"]["rxclass"]:
            res["atc"][d] = atc(d)
        if CFG["download"]["dailymed"]:
            res["labels"][d] = label_dates(d)
        if i % 10 == 0:
            log(f"enrichment {i + 1}/{len(top)}")
    json.dump(res, open(PROC / "enrichment.json", "w"), indent=1)
    log(f"ATC found for {sum(v is not None for v in res['atc'].values())}/{len(top)} drugs; "
        f"label histories for {sum(bool(v) for v in res['labels'].values())}/{len(top)}")
