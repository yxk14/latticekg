"""Stage 8: export the FAERS graph as a Biolink/KGX graph with LatticeKG time, and measure it.

Outputs (data/export/):
  kgx_nodes.tsv.gz   drugs (RxNorm ids where RxNav resolves them, ATC class), reactions (MedDRA preferred terms),
                     cases, and the 'death' outcome node
  kgx_edges.tsv.gz   one edge per (case, drug, reaction): drug --biolink:has_adverse_event--> reaction, plus
                     case --biolink:has_phenotype--> death for fatal outcomes. Every edge carries
                     knowledge_level, agent_type, primary_knowledge_source and the LatticeKG time columns:
                       temporal_interval_qualifier  EDTF (ISO 8601-2) string of the valid time, e.g. '2023-03/'
                       lkg_recorded_at              first FDA receipt of a report version that states the fact
                       lkg_lattice_position         start level x end level (EU, GU, RU)
  sample.ttl         full LatticeKG RDF for a random sample of cases (report versions, bounds, facts)
results/kg_metrics.json
  graph size and composition at full scale, interlinking (share of drugs with RxNorm / ATC ids), the
  lattice-position mix of the exported facts, EDTF validity, and on the RDF sample: HermiT consistency,
  SHACL conformance and the OntoQA-style metrics (the Phase 2 list).
Needs network only for RxNav (RxNorm ids, cached in data/processed/rxcui.json); works without it.
"""
import csv, gzip, json, os, random, re, subprocess, sys, tempfile, time
import datetime as dt
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd
from common import CFG, PROC, RES, DATA, to_date, log

ROOT = Path(__file__).resolve().parent
ONTO = ROOT.parent / "ontology"
sys.path.insert(0, str(ROOT.parent / "engine")); sys.path.insert(0, str(ONTO))
EXP = DATA / "export"; EXP.mkdir(parents=True, exist_ok=True)
XC = CFG.get("export", {})
SAMPLE_CASES = int(XC.get("sample_cases", 1000))
MAX_CASES = XC.get("max_cases")                      # None = all cases
SLACK = int(XC.get("soft_slack_days", 22))           # onset may precede recorded therapy start by this much


def lit(s):
    """Turtle string literal body: escape backslashes and quotes (FAERS names contain both)."""
    return str(s).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")[:80] or "unknown"


# ---------- EDTF (same encoding as engine/edtf.py; step2 counts days from 2000-01-01) ----------
def edtf_endpoint(lo, hi, level, gran):
    if level == "U" or (lo is None and hi is None):
        return ""
    if level == "E":
        return to_date(lo)
    if level == "G" and gran == "month":
        return to_date(lo)[:7]
    if level == "G" and gran == "year":
        return to_date(lo)[:4]
    a = to_date(lo) if lo is not None and lo > -10**8 else ""
    b = to_date(hi) if hi is not None and hi < 10**8 else ""
    return f"[{a}..{b}]"


# ---------- RxNorm ids (RxNav, cached) ----------
def rxnorm_ids(drugs):
    cache_f = PROC / "rxcui.json"
    cache = json.load(open(cache_f)) if cache_f.exists() else {}
    todo = [d for d in drugs if d not in cache]
    if todo:
        try:
            import requests
            for i, d in enumerate(todo):
                cache[d] = None
                for attempt in range(3):
                    try:
                        r = requests.get("https://rxnav.nlm.nih.gov/REST/rxcui.json", params={"name": d, "search": 2}, timeout=20)
                        if r.ok:
                            ids = (r.json().get("idGroup") or {}).get("rxnormId") or []
                            cache[d] = ids[0] if ids else None
                            break
                    except Exception:
                        time.sleep(1 + attempt)
                if i % 25 == 0:
                    log(f"RxNav {i + 1}/{len(todo)}")
        except ImportError:
            pass
        json.dump(cache, open(cache_f, "w"), indent=1)
    return {d: cache.get(d) for d in drugs}


# ---------- facts from report versions ----------
def onset_bound(x):
    """Lattice bound for the reaction onset in a report version: the recorded date if any; otherwise a
    relative bound from the other dates (after therapy start minus slack, before FDA receipt and report date)."""
    if isinstance(x.onset, tuple):
        lo, hi, lvl, gran = x.onset
        return lo, hi, lvl, gran
    hi = min(int(x.init), int(x.rept)) if pd.notna(x.rept) else int(x.init)
    lo = (x.start[0] - SLACK) if isinstance(x.start, tuple) else None
    return lo, hi, "R", "relative"


def case_table(r):
    """Latest version per case with its onset bound and EDTF string (vectorised enough for 8.5M cases)."""
    r = r.sort_values(["caseid", "version"])
    L = r.drop_duplicates("caseid", keep="last").set_index("caseid")
    ob = [onset_bound(x) for x in L.itertuples()]
    L["o_lo"] = [o[0] for o in ob]; L["o_hi"] = [o[1] for o in ob]; L["o_lvl"] = [o[2] for o in ob]
    L["edtf"] = [edtf_endpoint(*o) + "/" for o in ob]
    L.loc[L.edtf == "/", "edtf"] = ""
    return r, L


def edge_table(r):
    """(case, drug, reaction) -> first FDA receipt of a version that lists it; fatal -> first fatal version."""
    e = r[["caseid", "drug", "fda", "pts"]].explode("pts").dropna(subset=["pts"])
    e["pts"] = e.pts.astype("category"); e["drug"] = e.drug.astype("category")
    E = e.groupby(["caseid", "drug", "pts"], observed=True, sort=False).fda.min().reset_index()
    F = r[r.fatal].groupby("caseid").fda.min()
    return E, F


def write_kgx(r, drug_info, atc):
    from edtf import PATTERN
    r, L = case_table(r); E, F = edge_table(r)
    cached = EXP / "kgx_stats.json"
    if cached.exists() and (EXP / "kgx_edges.tsv.gz").exists() and (EXP / "kgx_nodes.tsv.gz").exists() \
            and cached.stat().st_mtime > (PROC / "benchmark.pkl").stat().st_mtime:
        c = json.load(open(cached)); log("KGX files already written: reusing them (delete data/export/kgx_stats.json to rewrite)")
        return Counter(c["stats"]), c["pos"], r, L, E, F, c["late"], c["rx_edges"]
    stats = Counter()
    drug_node = {d: (f"RXNORM:{rx}" if rx else f"lkg:drug/{slug(d)}") for d, rx in drug_info.items()}
    pts = E.pts.astype(str).unique()
    N = pd.concat([
        pd.DataFrame(dict(id=[drug_node[d] for d in drug_info], category="biolink:Drug", name=list(drug_info),
                          xref=[f"ATC:{atc[d]}" if atc.get(d) else "" for d in drug_info])),
        pd.DataFrame(dict(id=["lkg:pt/" + slug(p) for p in pts], category="biolink:PhenotypicFeature", name=pts, xref="")),
        pd.DataFrame(dict(id="lkg:case/" + L.index.astype(str), category="biolink:Case", name="", xref="")),
        pd.DataFrame(dict(id=["lkg:outcome/death"], category="biolink:PhenotypicFeature", name=["death"], xref=""))])
    N["provided_by"] = "infores:faers"
    N.to_csv(EXP / "kgx_nodes.tsv.gz", sep="\t", index=False, compression="gzip")
    stats.update({"nodes:drug": len(drug_info), "nodes:reaction": len(pts), "nodes:case": len(L), "nodes:outcome": 1})

    ae = pd.DataFrame(dict(
        subject=E.drug.astype(str).map(drug_node), predicate="biolink:has_adverse_event",
        object="lkg:pt/" + pd.Series([slug(p) for p in E.pts.astype(str)], index=E.index),
        category="biolink:ChemicalOrDrugOrTreatmentAdverseEventAssociation",
        temporal_interval_qualifier=E.caseid.map(L.edtf).fillna(""),
        lkg_recorded_at=E.fda.map(to_date), lkg_lattice_position=E.caseid.map(L.o_lvl).astype(str) + "U", lkg_case_id=E.caseid))
    fl = L.loc[F.index]
    fq = [edtf_endpoint(lo, rec, "R", "relative") + "/" for lo, rec in zip(fl.o_lo, F.values)]
    fat = pd.DataFrame(dict(subject="lkg:case/" + F.index.astype(str), predicate="biolink:has_phenotype", object="lkg:outcome/death",
                            category="biolink:CaseToPhenotypicFeatureAssociation", temporal_interval_qualifier=fq,
                            lkg_recorded_at=[to_date(v) for v in F.values], lkg_lattice_position="RU", lkg_case_id=F.index))
    D = pd.concat([ae, fat], ignore_index=True)
    D.insert(0, "id", "lkg:e/" + pd.Series(range(1, len(D) + 1)).astype(str))
    D["knowledge_level"] = "observation"; D["agent_type"] = "manual_agent"; D["primary_knowledge_source"] = "infores:faers"
    D = D[["id", "subject", "predicate", "object", "category", "knowledge_level", "agent_type", "primary_knowledge_source",
           "temporal_interval_qualifier", "lkg_recorded_at", "lkg_lattice_position", "lkg_case_id"]]
    D.to_csv(EXP / "kgx_edges.tsv.gz", sep="\t", index=False, compression="gzip")
    q = D.temporal_interval_qualifier
    stats.update({"edges:has_adverse_event": len(ae), "edges:fatal_outcome": len(fat),
                  "edges_with_edtf": int((q != "").sum()),
                  "edtf_invalid": int((~q[q != ""].str.match(PATTERN.pattern)).sum())})
    pos = D.lkg_lattice_position.value_counts().to_dict()
    late = int((E.fda.values > E.caseid.map(L.init).values).sum() + (F.values > L.loc[F.index].init.values).sum())
    rx_edges = int(E.drug.astype(str).map(lambda d: drug_info.get(d) is not None).sum())
    json.dump(dict(stats=dict(stats), pos={k: int(v) for k, v in pos.items()}, late=late, rx_edges=rx_edges), open(EXP / "kgx_stats.json", "w"))
    return stats, pos, r, L, E, F, late, rx_edges


# ---------- RDF sample ----------
PFX = """@prefix lkg: <https://w3id.org/latticekg#> . @prefix biolink: <https://w3id.org/biolink/vocab/> .
@prefix kl: <https://w3id.org/biolink/vocab/KnowledgeLevelEnum#> . @prefix at: <https://w3id.org/biolink/vocab/AgentTypeEnum#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> . @prefix time: <http://www.w3.org/2006/time#> .
@prefix RXNORM: <http://purl.bioontology.org/ontology/RXNORM/> . @prefix ATC: <http://purl.bioontology.org/ontology/ATC/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""
LV = {"E": "Exact", "G": "Granular", "R": "Relative", "U": "Unknown"}
GR = {"month": "time:unitMonth", "year": "time:unitYear", "day": "time:unitDay"}


def dtm(n):
    return f'"{to_date(n)}T00:00:00"^^xsd:dateTime'


def bound_ttl(name, lo, hi, lvl, gran, anchor=None):
    s = f"lkg:{name} a lkg:EndpointBound ; lkg:hasLevel lkg:{LV[lvl]}"
    if lo is not None and lo > -10**8:
        s += f" ; lkg:earliest {dtm(lo)}"
    if hi is not None and hi < 10**8 and lvl != "U":
        s += f" ; lkg:latest {dtm(hi)}"
    if lvl == "G":
        s += f" ; lkg:hasGranularity {GR.get(gran, 'time:unitMonth')}"
    if lvl == "R":
        s += f" ; lkg:anchoredBefore lkg:{anchor}" if anchor else ""
    return s + " .\n"


def fact_ttl(fid, cls, sb, eb, rec, extra, q):
    qual = f' ; biolink:temporal_interval_qualifier "{q}"' if q else ""
    return (f"lkg:{fid} a lkg:{cls} ; lkg:hasValidTime lkg:{fid}_vt ; lkg:recordedAt {dtm(rec)} ; "
            f'lkg:confidence "1.0"^^xsd:decimal ; biolink:knowledge_level kl:observation ; biolink:agent_type at:manual_agent{qual}{extra} .\n'
            f"lkg:{fid}_vt a lkg:UncertainInterval ; lkg:hasStartBound lkg:{sb} ; lkg:hasEndBound lkg:{eb} .\n")


def write_sample(r, drug_info, atc, L, E, F):
    """Full LatticeKG RDF for a random sample of cases. Returns (header, per-case blocks) so the reasoner
    can check the sample in small chunks: cases are independent, and HermiT's time grows much faster than
    linearly with the number of individuals (1,000 cases in one piece did not finish in 3 hours)."""
    rng = random.Random(0)
    pick = sorted(rng.sample(list(L.index), min(SAMPLE_CASES, len(L))))
    pset = set(pick)
    first = {(c, d, p): v for c, d, p, v in E[E.caseid.isin(pset)].itertuples(index=False)}
    head = [PFX]
    for d, rx in drug_info.items():
        extra = (f" ; lkg:rxnormConcept RXNORM:{rx}" if rx else "") + (f" ; lkg:atcClass ATC:{atc[d]}" if atc.get(d) else "")
        head.append(f'lkg:drug_{slug(d)} a biolink:Drug ; rdfs:label "{lit(d)}"{extra} .\n')
    reps = defaultdict(list)
    for x in r[r.caseid.isin(pset)].itertuples(index=False):
        reps[x.caseid].append(f'lkg:rep_{x.primaryid} a lkg:SafetyReport ; lkg:caseId "{lit(x.caseid)}" ; lkg:reportVersion {int(x.version)} ; lkg:fdaReceived {dtm(x.fda)} .\n')
    blocks = []
    for cid in pick:
        out = list(reps[cid])
        x = L.loc[cid]; c = f"case_{cid}"; rid = f"rep_{x.primaryid}"
        out.append(f"lkg:{c} a biolink:Case .\n")
        lo, hi, lvl, gran = onset_bound(x)
        ob = f"{c}_on"; out.append(bound_ttl(ob, lo, hi, lvl, gran)); out.append(f"lkg:{c}_open a lkg:EndpointBound ; lkg:hasLevel lkg:Unknown .\n")
        q = x.edtf
        if isinstance(x.start, tuple):
            sb = f"{c}_st"; out.append(bound_ttl(sb, x.start[0], x.start[1], x.start[2], x.start[3]))
            out.append(fact_ttl(f"{c}_ther", "TreatmentEpisode", sb, f"{c}_open", x.init,
                                f" ; lkg:subjectEntity lkg:{c} ; lkg:objectEntity lkg:drug_{slug(x.drug)} ; lkg:reportedIn lkg:{rid}", ""))
        for k, pt in enumerate(x.pts):
            ptn = f"pt_{slug(pt)}"
            out.append(f'lkg:{ptn} a biolink:PhenotypicFeature ; rdfs:label "{lit(pt)}" ; lkg:meddraPreferredTerm "{lit(pt)}" .\n')
            rec = first.get((cid, x.drug, pt), x.fda)
            out.append(fact_ttl(f"{c}_ae{k}", "AdverseEventOccurrence", ob, f"{c}_open", rec,
                                f" ; lkg:subjectEntity lkg:drug_{slug(x.drug)} ; lkg:objectEntity lkg:{ptn} ; lkg:inCase lkg:{c} ; lkg:reportedIn lkg:{rid}", q))
        if cid in F.index:
            fb = f"{c}_fat"; out.append(bound_ttl(fb, lo, int(F[cid]), "R", "relative"))
            out.append(fact_ttl(f"{c}_fatal", "FatalOutcome", fb, f"{c}_open", int(F[cid]), f" ; lkg:subjectEntity lkg:{c}", ""))
        blocks.append("".join(out))
    (EXP / "sample.ttl").write_text("".join(head) + "".join(blocks))
    return "".join(head), blocks


def check_sample(head, blocks):
    """HermiT consistency + lattice classification and SHACL, in chunks of CHUNK cases, within a time budget."""
    import rdflib
    from rdflib.namespace import OWL
    from owlready2 import World, sync_reasoner, OwlReadyInconsistentOntologyError
    from pyshacl import validate
    from metrics import ontology_metrics
    chunk = int(XC.get("check_chunk_cases", 50)); budget = 60 * float(XC.get("check_minutes", 30))
    onto = rdflib.Graph(); onto.parse(ONTO / "latticekg.ttl", format="turtle"); onto.remove((None, OWL.imports, None))
    shapes = rdflib.Graph(); shapes.parse(ONTO / "shapes.ttl", format="turtle")
    LKG = "https://w3id.org/latticekg#"
    res = dict(cases_checked=0, chunks=0, hermit_consistent=True, unsatisfiable_classes=0, shacl_conforms=True, shacl_violations=0)
    positions = Counter(); t0 = time.time(); hermit_t = 0.0
    for i in range(0, len(blocks), chunk):
        if time.time() - t0 > budget:
            res["stopped_early"] = f"time budget of {budget / 60:.0f} min reached"; break
        g = rdflib.Graph(); g += onto; g.parse(data=head + "".join(blocks[i:i + chunk]), format="turtle")
        tmp = tempfile.NamedTemporaryFile(suffix=".owl", delete=False); g.serialize(tmp.name, format="xml")
        w = World(); w.get_ontology("file://" + tmp.name).load(); t1 = time.time()
        try:
            with w:
                sync_reasoner(w, infer_property_values=False, debug=0)
            res["unsatisfiable_classes"] = max(res["unsatisfiable_classes"], len(list(w.inconsistent_classes())))
            for ind in w.search(type=w.search_one(iri=LKG + "TemporalFact")):
                p = [c.name for c in ind.INDIRECT_is_a if hasattr(c, "name") and c.name.startswith("Pos_")]
                positions[p[0] if p else "unclassified"] += 1
        except OwlReadyInconsistentOntologyError:
            res["hermit_consistent"] = False
        except Exception as e:
            res["hermit_consistent"] = "not run: " + str(e).splitlines()[-1][:200]; os.unlink(tmp.name); break
        hermit_t += time.time() - t1; os.unlink(tmp.name)
        conforms, _, text = validate(g, shacl_graph=shapes, inference="rdfs", advanced=True)
        res["shacl_conforms"] &= conforms; res["shacl_violations"] += text.count("Constraint Violation")
        if not conforms:
            res.setdefault("shacl_messages", []).extend(
                l.strip() for l in text.splitlines() if l.strip().startswith(("Message:", "Focus Node:", "Value Node:")))
        res["cases_checked"] += len(blocks[i:i + chunk]); res["chunks"] += 1
        log(f"checked {res['cases_checked']}/{len(blocks)} sample cases ({time.time() - t0:.0f} s)")
    res["reasoner_lattice_positions"] = dict(positions)
    res["hermit_seconds"] = round(hermit_t, 1); res["check_seconds"] = round(time.time() - t0, 1)
    full = rdflib.Graph(); full += onto; full.parse(data=head + "".join(blocks), format="turtle")
    res["sample_triples"] = len(full)
    res["ontology_metrics_on_sample"] = ontology_metrics(full)
    return res


def follow_up_strict(r, L, E, F):
    """Share of facts first stated in a follow-up version, counting only cases whose initial report version is
    in the 2016-2025 files (otherwise an earlier version, outside the data, may have stated it already)."""
    first = r.groupby("caseid").fda.min()
    ok = (first == L.init.reindex(first.index)).reindex(L.index).fillna(False)
    e_ok = E.caseid.map(ok).fillna(False).values
    late_e = (E.fda.values > E.caseid.map(L.init).values) & e_ok
    f_ok = ok.reindex(F.index).fillna(False).values
    late_f = (F.values > L.loc[F.index].init.values) & f_ok
    n = int(e_ok.sum() + f_ok.sum())
    return dict(share=round(float((late_e.sum() + late_f.sum()) / max(n, 1)), 4), facts_considered=n,
                cases_with_initial_version_in_data=round(float(ok.mean()), 4))


def date_conflicts(L, F):
    """Cases whose recorded dates contradict each other (the lattice join of their bounds is empty): what the
    guard and the SHACL order check flag at full scale, in the source data itself, before any injected errors."""
    init = L.init.astype(float); rept = pd.to_numeric(L.rept, errors="coerce")
    lo = pd.to_numeric(L.o_lo, errors="coerce"); hi = pd.to_numeric(L.o_hi, errors="coerce")
    dated = L.o_lvl.isin(["E", "G"])
    last_fda = L.fda.astype(float)
    c = {"onset_after_FDA_receipt": dated & (lo > init),
         "onset_after_receipt_of_the_version_stating_it (certain contradiction)": dated & (lo > last_fda),
         "onset_after_report_date": dated & rept.notna() & (lo > rept),
         "therapy_start_too_late_for_receipt (relative bound empty)": L.o_lvl.eq("R") & lo.notna() & (lo > hi)}
    fat = pd.Series(False, index=L.index); fat.loc[F.index] = lo.loc[F.index].values > F.values
    c["death_reported_before_earliest_onset"] = fat
    anyc = c[list(c)[1]] | c["onset_after_report_date"] | c[list(c)[3]] | fat
    out_note = ("onset_after_FDA_receipt compares with the case's INITIAL receipt, so it also counts events added by a "
                "follow-up; cases_with_any_conflict uses only certain contradictions")
    out = {k: int(v.sum()) for k, v in c.items()}
    out["cases_with_any_conflict"] = int(anyc.sum()); out["share_of_cases"] = round(float(anyc.mean()), 5); out["note"] = out_note
    return out


if __name__ == "__main__":
    B = pd.read_pickle(PROC / "benchmark.pkl"); r = B["reports"]
    if MAX_CASES:
        keep = set(pd.Series(r.caseid.unique()).sample(n=min(int(MAX_CASES), r.caseid.nunique()), random_state=0))
        r = r[r.caseid.isin(keep)]
    enrich = B.get("enrich") or {}; atc = enrich.get("atc") or {}
    drugs = sorted(r.drug.unique())
    log(f"export: {r.caseid.nunique():,} cases, {len(r):,} report versions, {len(drugs)} drugs")
    drug_info = rxnorm_ids(drugs)
    stats, pos, r, L, E, F, late, rx_edges = write_kgx(r, drug_info, atc)
    log("KGX written:", dict(stats))
    head, blocks = write_sample(r, drug_info, atc, L, E, F)
    log(f"RDF sample written ({len(blocks)} cases); validating in chunks (HermiT + SHACL)")
    chk = check_sample(head, blocks)
    tot_edges = stats["edges:has_adverse_event"] + stats["edges:fatal_outcome"]
    tot_nodes = sum(v for k, v in stats.items() if k.startswith("nodes:"))
    M = {"scale": {"cases": int(len(L)), "report_versions": int(len(r)), "nodes": tot_nodes, "edges": tot_edges,
                   **{k: v for k, v in stats.items() if k.startswith(("nodes:", "edges:"))}},
         "time": {"edges_with_EDTF_qualifier": round(stats["edges_with_edtf"] / max(tot_edges, 1), 4), "EDTF_invalid": stats["edtf_invalid"],
                  "lattice_position_share": {k: round(v / tot_edges, 4) for k, v in sorted(pos.items(), key=lambda kv: -kv[1])},
                  "facts_recorded_in_a_follow_up_version": round(late / max(tot_edges, 1), 4)},
         "interlinking": {"drugs_with_RxNorm_id": round(float(np.mean([v is not None for v in drug_info.values()])), 3),
                          "drugs_with_ATC_class": round(float(np.mean([bool(atc.get(d)) for d in drugs])), 3),
                          "adverse_event_edges_with_RxNorm_subject": round(rx_edges / max(len(E), 1), 4),
                          "reactions_with_MedDRA_code": "0 (MedDRA codes need a licence; preferred-term names are kept)"},
         "sample_check": chk}
    M["time"]["facts_recorded_in_a_follow_up_version (cases whose initial version is in the data)"] = follow_up_strict(r, L, E, F)
    M["date_conflicts_at_scale"] = date_conflicts(L, F)
    json.dump(M, open(RES / "kg_metrics.json", "w"), indent=1, default=str)
    log(json.dumps(M, indent=1, default=str))
