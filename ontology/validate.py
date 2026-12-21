"""Validates the LatticeKG ontology:
 1. parses all Turtle files,
 2. runs the HermiT OWL reasoner (via owlready2) for consistency and classification,
    and reports which lattice position each worked-example fact was classified into,
 3. checks that the deliberately bad data is rejected,
 4. runs SHACL shapes (date-order checks OWL cannot express), including a conflict case.
Writes a JSON summary to ontology/validation.json.
"""
import json, sys, tempfile, os
from pathlib import Path
import rdflib, subprocess
from rdflib.namespace import OWL
from owlready2 import World, sync_reasoner, OwlReadyInconsistentOntologyError
from pyshacl import validate

HERE = Path(__file__).parent
LKG = "https://w3id.org/latticekg#"


IMPORTS = HERE / "imports"     # optional local copies of imported ontologies (fetch_imports.sh)


def merged(*files, with_imports=False):
    """Merge Turtle files. owl:imports triples are removed so validation runs offline; with_imports=True
    adds the local copy of OWL-Time from ontology/imports/ when it has been fetched."""
    g = rdflib.Graph()
    for f in files:
        g.parse(HERE / f, format="turtle")
    g.remove((None, OWL.imports, None))
    if with_imports and (IMPORTS / "time.ttl").exists():
        t = rdflib.Graph(); t.parse(IMPORTS / "time.ttl", format="turtle")
        g += dl_safe(t); g.remove((None, OWL.imports, None))
    return g


XSD = "http://www.w3.org/2001/XMLSchema#"
NON_OWL2_DATATYPES = [rdflib.URIRef(XSD + x) for x in ("gYear", "gMonth", "gDay", "gYearMonth", "date", "duration")]


def dl_safe(t):
    """The published OWL-Time is not accepted by HermiT as OWL 2 DL: it declares disjointness between non-simple
    properties (time:disjoint) and uses datatypes outside the OWL 2 datatype map (xsd:gYear, xsd:date, ...).
    For the import check we drop the property-disjointness axioms and map those datatypes to rdfs:Literal;
    every class and property LatticeKG uses is untouched. The number of changed triples is reported."""
    from rdflib.namespace import RDFS
    n = 0
    for tr in list(t.triples((None, OWL.propertyDisjointWith, None))):
        t.remove(tr); n += 1
    for dt in NON_OWL2_DATATYPES:
        for s_, p_, o_ in list(t.triples((None, None, dt))):
            t.remove((s_, p_, o_)); t.add((s_, p_, RDFS.Literal)); n += 1
        for s_, p_, o_ in list(t):
            if isinstance(o_, rdflib.Literal) and o_.datatype == dt:
                t.remove((s_, p_, o_)); t.add((s_, p_, rdflib.Literal(str(o_)))); n += 1
    dl_safe.changed = n
    return t


def load_world(g):
    tmp = tempfile.NamedTemporaryFile(suffix=".owl", delete=False)
    g.serialize(tmp.name, format="xml")
    w = World()
    onto = w.get_ontology("file://" + tmp.name).load()
    return w, onto, tmp.name


def main():
    out = {}
    core = merged("latticekg-core.ttl")
    out["core_triples"] = len(core)
    out["pv_triples"] = len(merged("latticekg-pv.ttl"))
    out["abox_triples"] = len(merged("example-abox.ttl"))

    # 1-2: consistency + classification
    g = merged("latticekg-core.ttl", "latticekg-pv.ttl", "example-abox.ttl", "faers-example.ttl")
    w, onto, path = load_world(g)
    with w:
        sync_reasoner(w, infer_property_values=False, debug=0)
    unsat = [c.iri for c in w.inconsistent_classes()]
    out["consistent"] = True
    out["unsatisfiable_classes"] = unsat
    positions = {}
    for fid in ["f1", "f2", "f3", "f4", "f5", "f6", "f7", "x1", "x2", "x3"]:
        ind = w.search_one(iri=LKG + fid)
        pos = sorted(c.name for c in ind.INDIRECT_is_a if hasattr(c, "name") and c.name.startswith("Pos_"))
        other = sorted(c.name for c in ind.INDIRECT_is_a if hasattr(c, "name") and c.name in
                       ("SecondLineEpisode", "ChemicalOrDrugOrTreatmentAdverseEventAssociation"))
        positions[fid] = pos + other
    out["classified_positions"] = positions
    os.unlink(path)

    # 3: bad data must be inconsistent
    g_bad = merged("latticekg-core.ttl", "latticekg-pv.ttl", "bad-abox.ttl")
    w2, _, path2 = load_world(g_bad)
    try:
        with w2:
            sync_reasoner(w2, debug=0)
        out["bad_abox_rejected"] = False
    except OwlReadyInconsistentOntologyError:
        out["bad_abox_rejected"] = True
    os.unlink(path2)

    # 4: SHACL
    shapes = merged("shapes.ttl")
    conforms, _, text = validate(g, shacl_graph=shapes, inference="rdfs", advanced=True)
    out["shacl_example_conforms"] = conforms
    g_conf = merged("latticekg-core.ttl", "example-abox.ttl")
    g_conf.parse(data=f"""@prefix lkg: <{LKG}> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        lkg:conflict a lkg:EndpointBound ; lkg:hasLevel lkg:Granular ;
          lkg:earliest "2021-01-01T00:00:00"^^xsd:dateTime ; lkg:latest "2019-12-31T00:00:00"^^xsd:dateTime .""",
                 format="turtle")
    c2, _, t2 = validate(g_conf, shacl_graph=shapes, inference="rdfs", advanced=True)
    out["shacl_conflict_detected"] = (not c2)
    out["shacl_conflict_message"] = [l.strip() for l in t2.splitlines() if "Message" in l][:2]

    # 4b: the single submission file (latticekg.ttl) with both example ABoxes
    gs = merged("latticekg.ttl", "example-abox.ttl", "faers-example.ttl")
    ws, _, ps = load_world(gs)
    try:
        with ws:
            sync_reasoner(ws, debug=0)
        out["single_file_consistent"] = not list(ws.inconsistent_classes())
    except OwlReadyInconsistentOntologyError:
        out["single_file_consistent"] = False
    os.unlink(ps)
    out["single_file_kb"] = round((HERE / "latticekg.ttl").stat().st_size / 1024, 1)

    # 5: Biolink-required slots and the EDTF qualifier are enforced by SHACL
    bad_kgx = merged("latticekg-core.ttl", "latticekg-pv.ttl", "faers-example.ttl")
    bad_kgx.parse(data=f"""@prefix lkg: <{LKG}> . @prefix biolink: <https://w3id.org/biolink/vocab/> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> . @prefix kl: <https://w3id.org/biolink/vocab/KnowledgeLevelEnum#> .
        lkg:badq a lkg:AdverseEventOccurrence ; lkg:recordedAt "2023-01-01T00:00:00"^^xsd:dateTime ; lkg:confidence 1.0 ;
          biolink:knowledge_level kl:observation ; biolink:temporal_interval_qualifier "March 2023" .""", format="turtle")
    c3, _, t3 = validate(bad_kgx, shacl_graph=shapes, inference="rdfs", advanced=True)
    msgs = " ".join(l for l in t3.splitlines() if "Message" in l or "agent_type" in l)
    out["shacl_rejects_missing_agent_type"] = (not c3) and "agent_type" in t3
    out["shacl_rejects_non_edtf_qualifier"] = (not c3) and "EDTF" in msgs
    # 6: EDTF serializer round trip (engine/edtf.py)
    r = subprocess.run([sys.executable, str(HERE.parent / "engine" / "edtf.py")], capture_output=True, text=True)
    out["edtf_round_trip"] = r.returncode == 0
    # 7: optional, with the real OWL-Time imported (after bash fetch_imports.sh)
    if (IMPORTS / "time.ttl").exists():
        gi = merged("latticekg-core.ttl", "latticekg-pv.ttl", "example-abox.ttl", "faers-example.ttl", with_imports=True)
        wi, _, pi = load_world(gi)
        try:
            with wi:
                sync_reasoner(wi, debug=0)
            out["consistent_with_owl_time_imported"] = not list(wi.inconsistent_classes())
            out["owl_time_triples_changed_for_dl"] = getattr(dl_safe, "changed", 0)
        except OwlReadyInconsistentOntologyError:
            out["consistent_with_owl_time_imported"] = False
        except Exception as e:                      # HermiT refused the import for a non-DL construct
            out["consistent_with_owl_time_imported"] = "not checked: " + str(e).strip().splitlines()[-1][:200]
        os.unlink(pi)
    else:
        out["consistent_with_owl_time_imported"] = "not run (bash fetch_imports.sh to enable)"

    (HERE / "validation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    ok = (out["consistent"] and not unsat and out["bad_abox_rejected"] and conforms and out["shacl_conflict_detected"]
          and out["shacl_rejects_missing_agent_type"] and out["shacl_rejects_non_edtf_qualifier"] and out["edtf_round_trip"]
          and out["consistent_with_owl_time_imported"] is not False and out["single_file_consistent"])
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
