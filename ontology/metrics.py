"""Ontology metrics (OntoQA-style, Tartir et al.) for the LatticeKG ontology file plus the two example ABoxes.
The challenge has not published exact formulas yet; these follow the Phase 2 list (inconsistencies, triples,
relationship and attribute richness, instantiation ratios, interlinking). Writes ontology/metrics.json.
FAERS-scale metrics on the exported graph come from step2/export_kg.py (results/kg_metrics.json)."""
import json
from collections import Counter
from pathlib import Path
import rdflib
from rdflib.namespace import RDF, RDFS, OWL

HERE = Path(__file__).parent
LKG = "https://w3id.org/latticekg"
EXTERNAL = {"biolink": "https://w3id.org/biolink/vocab/", "OWL-Time": "http://www.w3.org/2006/time#",
            "RxNorm": "http://purl.bioontology.org/ontology/RXNORM/", "ATC": "http://purl.bioontology.org/ontology/ATC/",
            "MedDRA": "http://identifiers.org/meddra/", "SKOS": "http://www.w3.org/2004/02/skos/core#",
            "Dublin Core": "http://purl.org/dc/terms/"}


def ontology_metrics(g):
    classes = {c for c in g.subjects(RDF.type, OWL.Class) if isinstance(c, rdflib.URIRef)}
    own = {c for c in classes if str(c).startswith(LKG)}
    obj_props = set(g.subjects(RDF.type, OWL.ObjectProperty)); data_props = set(g.subjects(RDF.type, OWL.DatatypeProperty))
    subclass = [(a, b) for a, b in g.subject_objects(RDFS.subClassOf) if isinstance(a, rdflib.URIRef) and isinstance(b, rdflib.URIRef)]
    individuals = {s for s, o in g.subject_objects(RDF.type) if o in classes and isinstance(s, rdflib.URIRef)}
    used_classes = {o for s, o in g.subject_objects(RDF.type) if o in classes}
    used_props = {p for p in g.predicates() if p in obj_props | data_props}
    axioms = sum(1 for _ in g.subject_objects(OWL.equivalentClass)) + sum(1 for _ in g.subject_objects(OWL.disjointWith)) \
        + sum(1 for _ in g.subjects(RDF.type, OWL.AllDisjointClasses)) + sum(1 for _ in g.subjects(RDF.type, OWL.Restriction))
    terms = {t for tr in g for t in tr if isinstance(t, rdflib.URIRef)}
    ext = Counter(name for t in terms for name, ns in EXTERNAL.items() if str(t).startswith(ns))
    own_to_ext = sum(1 for s, p, o in g if isinstance(s, rdflib.URIRef) and str(s).startswith(LKG) and isinstance(o, rdflib.URIRef)
                     and any(str(o).startswith(ns) for ns in EXTERNAL.values()) and p != RDF.type)
    return {
        "triples": len(g), "classes": len(classes), "own_classes": len(own),
        "object_properties": len(obj_props), "datatype_properties": len(data_props),
        "relationship_richness": round(len(obj_props) / (len(obj_props) + len(subclass)), 3),
        "attribute_richness": round(len(data_props) / len(classes), 3),
        "inheritance_richness": round(len(subclass) / len(classes), 3),
        "class_instantiation_ratio": round(len(used_classes) / len(classes), 3),
        "property_instantiation_ratio": round(len(used_props) / (len(obj_props) + len(data_props)), 3),
        "individuals": len(individuals),
        "axioms_beyond_hierarchy (equivalences, disjointness, restrictions)": axioms,
        "interlinking: external vocabularies referenced": dict(sorted(ext.items())),
        "interlinking: links from LatticeKG terms to external terms": own_to_ext,
    }


if __name__ == "__main__":
    g = rdflib.Graph()
    for f in ("latticekg.ttl", "example-abox.ttl", "faers-example.ttl"):
        g.parse(HERE / f, format="turtle")
    m = ontology_metrics(g)
    v = json.loads((HERE / "validation.json").read_text()) if (HERE / "validation.json").exists() else {}
    m["inconsistencies (HermiT)"] = 0 if v.get("single_file_consistent") else "see validation.json"
    m["unsatisfiable_classes"] = len(v.get("unsatisfiable_classes", []))
    m["file_size_kb (latticekg.ttl)"] = v.get("single_file_kb")
    (HERE / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
