"""Builds the LatticeKG ontology files (Turtle) from one source of truth.

Outputs (same directory):
  latticekg-core.ttl     temporal core: uncertain intervals, endpoint bounds, certainty
                         levels, the 16 lattice-position classes, bi-temporal fact model
  latticekg-pv.ttl       pharmacovigilance domain module (example domain)
  example-abox.ttl       the worked example (facts 1-7) as individuals
  shapes.ttl             SHACL shapes for checks OWL cannot express (date ordering)
  bad-abox.ttl           deliberately inconsistent data, used to test the reasoner
  faers-example.ttl      one real-shaped FAERS case (two report versions) with RxNorm/ATC links

Version 0.2 (ontology hardening):
  * Biolink 4.4.6 alignment with the correct IRIs: knowledge_level / agent_type values are the Biolink enum
    IRIs (KnowledgeLevelEnum#..., AgentTypeEnum#...), both required on every fact as Biolink requires;
    lkg:subjectEntity / lkg:objectEntity specialise biolink:subject / biolink:object; adverse-event facts are
    biolink:ChemicalOrDrugOrTreatmentAdverseEventAssociation with predicate biolink:has_adverse_event.
  * Every fact may carry biolink:temporal_interval_qualifier as an EDTF string (engine/edtf.py), so KGX
    exports keep the lattice bounds that Biolink's plain-string qualifier cannot otherwise express.
  * owl:imports OWL-Time. Biolink is referenced MIREOT-style (declared terms only), because the Biolink OWL
    rendering is not OWL 2 DL (punned properties, xsd:date) and HermiT rejects it; Biolink conformance is
    checked at the KGX level instead (dcterms:conformsTo).
  * External identifiers: RxNorm (RXNORM:), ATC, MedDRA preferred terms (names; codes need a MedDRA licence).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engine"))
from lattice import Bound, Level, d as day, POS_INF   # noqa: E402
from edtf import interval as edtf_interval, PATTERN   # noqa: E402
EDTF_PATTERN = PATTERN.pattern.replace("\\", "\\\\")

HERE = Path(__file__).parent
BASE = "https://w3id.org/latticekg#"   # placeholder IRI; register before publishing

PREFIXES = f"""@prefix lkg:     <{BASE}> .
@prefix time:    <http://www.w3.org/2006/time#> .
@prefix biolink: <https://w3id.org/biolink/vocab/> .
@prefix owl:     <http://www.w3.org/2002/07/owl#> .
@prefix rdf:     <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs:    <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:     <http://www.w3.org/2001/XMLSchema#> .
@prefix sh:      <http://www.w3.org/ns/shacl#> .
@prefix skos:    <http://www.w3.org/2004/02/skos/core#> .
@prefix dcterms: <http://purl.org/dc/terms/> .
@prefix kl:      <https://w3id.org/biolink/vocab/KnowledgeLevelEnum#> .
@prefix at:      <https://w3id.org/biolink/vocab/AgentTypeEnum#> .
@prefix RXNORM:  <http://purl.bioontology.org/ontology/RXNORM/> .
@prefix ATC:     <http://purl.bioontology.org/ontology/ATC/> .
@prefix MEDDRA:  <http://identifiers.org/meddra/> .
"""
KL = ["knowledge_assertion", "logical_entailment", "prediction", "statistical_association",
      "text_co_occurrence", "observation", "not_provided"]
AT = ["manual_agent", "automated_agent", "data_analysis_pipeline", "computational_model",
      "text_mining_agent", "image_processing_agent", "manual_validation_of_automated_agent", "not_provided"]

LEVELS = [("U", "Unknown"), ("R", "Relative"), ("G", "Granular"), ("E", "Exact")]


def enums():
    t = ["biolink:KnowledgeLevelEnum a owl:Class ;\n    owl:equivalentClass [ a owl:Class ; owl:oneOf ( " + " ".join("kl:" + v for v in KL) + " ) ] .\n",
         "[ a owl:AllDifferent ; owl:distinctMembers ( " + " ".join("kl:" + v for v in KL) + " ) ] .\n",
         "biolink:AgentTypeEnum a owl:Class ;\n    owl:equivalentClass [ a owl:Class ; owl:oneOf ( " + " ".join("at:" + v for v in AT) + " ) ] .\n",
         "[ a owl:AllDifferent ; owl:distinctMembers ( " + " ".join("at:" + v for v in AT) + " ) ] .\n"]
    t += [f"kl:{v} a biolink:KnowledgeLevelEnum , owl:NamedIndividual .\n" for v in KL]
    t += [f"at:{v} a biolink:AgentTypeEnum , owl:NamedIndividual .\n" for v in AT]
    return "".join(t)


def core():
    t = [PREFIXES, f"""
<https://w3id.org/latticekg> a owl:Ontology ;
    owl:versionIRI <https://w3id.org/latticekg/0.2> ;
    owl:imports <http://www.w3.org/2006/time> ;
    rdfs:label "LatticeKG temporal core" ;
    rdfs:comment "Time-certainty lattice for biomedical knowledge graphs: uncertain validity intervals, bi-temporal facts and the 16 lattice positions. Biolink terms are referenced MIREOT-style (the Biolink OWL rendering is not OWL 2 DL); KGX exports conform to Biolink 4.4.6 and carry the lattice as an EDTF temporal_interval_qualifier." ;
    dcterms:conformsTo <https://w3id.org/biolink/biolink-model> ;
    dcterms:license <https://creativecommons.org/licenses/by/4.0/> ;
    dcterms:creator "Yoohwan Kim (University of Nevada, Las Vegas)" ;
    owl:versionInfo "0.2 (2026-10-12)" .

# ---------- referenced external terms (MIREOT: declared here so the file validates offline) ----------
time:Interval a owl:Class .
time:Instant  a owl:Class .
time:TemporalUnit a owl:Class .
time:unitDay a time:TemporalUnit .  time:unitMonth a time:TemporalUnit .
time:unitYear a time:TemporalUnit .  lkg:unitQuarter a time:TemporalUnit .
time:hasBeginning a owl:ObjectProperty .
time:hasEnd a owl:ObjectProperty .
time:intervalBefore a owl:ObjectProperty .
biolink:NamedThing a owl:Class .
biolink:Association a owl:Class ; rdfs:isDefinedBy <https://w3id.org/biolink/biolink-model> .
biolink:subject a owl:ObjectProperty ; rdfs:domain biolink:Association ; rdfs:range biolink:NamedThing .
biolink:object  a owl:ObjectProperty ; rdfs:domain biolink:Association ; rdfs:range biolink:NamedThing .
biolink:knowledge_level a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain biolink:Association ; rdfs:range biolink:KnowledgeLevelEnum .
biolink:agent_type a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain biolink:Association ; rdfs:range biolink:AgentTypeEnum .
biolink:temporal_interval_qualifier a owl:DatatypeProperty ; rdfs:domain biolink:Association ; rdfs:range xsd:string ;
    rdfs:comment "Biolink: 'a constraint of a time interval placed upon the truth value of an association' (range: time type, a string). LatticeKG writes the fact's uncertain valid time here as an EDTF (ISO 8601-2) string, e.g. '2019-08/' or '[2019-08-03..2019-10-15]/'." .

""" + enums() + """
# ---------- certainty levels: the chain U < R < G < E ----------
lkg:CertaintyLevel a owl:Class ;
    owl:equivalentClass [ a owl:Class ; owl:oneOf ( lkg:Unknown lkg:Relative lkg:Granular lkg:Exact ) ] .
lkg:Unknown a lkg:CertaintyLevel . lkg:Relative a lkg:CertaintyLevel .
lkg:Granular a lkg:CertaintyLevel . lkg:Exact a lkg:CertaintyLevel .
[ a owl:AllDifferent ; owl:distinctMembers ( lkg:Unknown lkg:Relative lkg:Granular lkg:Exact ) ] .
lkg:moreCertainThan a owl:ObjectProperty, owl:TransitiveProperty ;
    rdfs:domain lkg:CertaintyLevel ; rdfs:range lkg:CertaintyLevel .
lkg:Exact lkg:moreCertainThan lkg:Granular . lkg:Granular lkg:moreCertainThan lkg:Relative .
lkg:Relative lkg:moreCertainThan lkg:Unknown .

# ---------- endpoint bounds ----------
lkg:EndpointBound a owl:Class ;
    rdfs:comment "One endpoint of a validity interval, known to some certainty level, with optional earliest/latest bounds." ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty lkg:hasLevel ; owl:cardinality "1"^^xsd:nonNegativeInteger ] .
lkg:hasLevel a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain lkg:EndpointBound ; rdfs:range lkg:CertaintyLevel .
lkg:earliest a owl:DatatypeProperty, owl:FunctionalProperty ; rdfs:domain lkg:EndpointBound ; rdfs:range xsd:dateTime .
lkg:latest   a owl:DatatypeProperty, owl:FunctionalProperty ; rdfs:domain lkg:EndpointBound ; rdfs:range xsd:dateTime .
lkg:hasGranularity a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain lkg:EndpointBound ; rdfs:range time:TemporalUnit .
lkg:anchoredAfter  a owl:ObjectProperty ; rdfs:domain lkg:EndpointBound ; rdfs:range lkg:TemporalFact ;
    rdfs:comment "Relative bound: this endpoint is after the start of the anchor fact." .
lkg:anchoredBefore a owl:ObjectProperty ; rdfs:domain lkg:EndpointBound ; rdfs:range lkg:TemporalFact .

lkg:ExactBound a owl:Class ; owl:equivalentClass [ a owl:Class ; owl:intersectionOf ( lkg:EndpointBound [ a owl:Restriction ; owl:onProperty lkg:hasLevel ; owl:hasValue lkg:Exact ] ) ] .
lkg:GranularBound a owl:Class ; owl:equivalentClass [ a owl:Class ; owl:intersectionOf ( lkg:EndpointBound [ a owl:Restriction ; owl:onProperty lkg:hasLevel ; owl:hasValue lkg:Granular ] ) ] .
lkg:RelativeBound a owl:Class ; owl:equivalentClass [ a owl:Class ; owl:intersectionOf ( lkg:EndpointBound [ a owl:Restriction ; owl:onProperty lkg:hasLevel ; owl:hasValue lkg:Relative ] ) ] .
lkg:UnknownBound a owl:Class ; owl:equivalentClass [ a owl:Class ; owl:intersectionOf ( lkg:EndpointBound [ a owl:Restriction ; owl:onProperty lkg:hasLevel ; owl:hasValue lkg:Unknown ] ) ] .
[ a owl:AllDisjointClasses ; owl:members ( lkg:ExactBound lkg:GranularBound lkg:RelativeBound lkg:UnknownBound ) ] .

# Axioms beyond the hierarchy: what each level must carry
lkg:ExactBound    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty lkg:earliest ; owl:cardinality "1"^^xsd:nonNegativeInteger ] ,
                                  [ a owl:Restriction ; owl:onProperty lkg:latest ; owl:cardinality "1"^^xsd:nonNegativeInteger ] .
lkg:GranularBound rdfs:subClassOf [ a owl:Restriction ; owl:onProperty lkg:hasGranularity ; owl:someValuesFrom time:TemporalUnit ] .
lkg:RelativeBound rdfs:subClassOf [ a owl:Class ; owl:unionOf (
        [ a owl:Restriction ; owl:onProperty lkg:anchoredAfter ; owl:someValuesFrom lkg:TemporalFact ]
        [ a owl:Restriction ; owl:onProperty lkg:anchoredBefore ; owl:someValuesFrom lkg:TemporalFact ] ) ] .

# ---------- uncertain interval ----------
lkg:UncertainInterval a owl:Class ; rdfs:subClassOf time:Interval ,
    [ a owl:Restriction ; owl:onProperty lkg:hasStartBound ; owl:cardinality "1"^^xsd:nonNegativeInteger ] ,
    [ a owl:Restriction ; owl:onProperty lkg:hasEndBound ; owl:cardinality "1"^^xsd:nonNegativeInteger ] .
lkg:hasStartBound a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain lkg:UncertainInterval ; rdfs:range lkg:EndpointBound .
lkg:hasEndBound   a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain lkg:UncertainInterval ; rdfs:range lkg:EndpointBound .
lkg:openEnded a owl:DatatypeProperty, owl:FunctionalProperty ; rdfs:domain lkg:UncertainInterval ; rdfs:range xsd:boolean ;
    rdfs:comment "true = still in force when last checked; the end is then bounded by the query time." .

# ---------- bi-temporal fact (reified Biolink association) ----------
lkg:TemporalFact a owl:Class ; rdfs:subClassOf biolink:Association ,
    [ a owl:Restriction ; owl:onProperty biolink:knowledge_level ; owl:cardinality "1"^^xsd:nonNegativeInteger ] ,
    [ a owl:Restriction ; owl:onProperty biolink:agent_type ; owl:cardinality "1"^^xsd:nonNegativeInteger ] ,
    [ a owl:Restriction ; owl:onProperty lkg:hasValidTime ; owl:cardinality "1"^^xsd:nonNegativeInteger ] ,
    [ a owl:Restriction ; owl:onProperty lkg:recordedAt ; owl:cardinality "1"^^xsd:nonNegativeInteger ] ,
    [ a owl:Restriction ; owl:onProperty lkg:confidence ; owl:cardinality "1"^^xsd:nonNegativeInteger ] .
lkg:hasValidTime a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain lkg:TemporalFact ; rdfs:range lkg:UncertainInterval .
lkg:recordedAt a owl:DatatypeProperty, owl:FunctionalProperty ; rdfs:domain lkg:TemporalFact ; rdfs:range xsd:dateTime ;
    rdfs:comment "Transaction time: when the fact entered the graph. Always exact. Used by the as-of cut." .
lkg:confidence a owl:DatatypeProperty, owl:FunctionalProperty ; rdfs:domain lkg:TemporalFact ;
    rdfs:range [ a rdfs:Datatype ; owl:onDatatype xsd:decimal ;
                 owl:withRestrictions ( [ xsd:minInclusive "0.0"^^xsd:decimal ] [ xsd:maxInclusive "1.0"^^xsd:decimal ] ) ] .
lkg:subjectEntity a owl:ObjectProperty ; rdfs:subPropertyOf biolink:subject ; rdfs:domain lkg:TemporalFact .
lkg:objectEntity  a owl:ObjectProperty ; rdfs:subPropertyOf biolink:object ; rdfs:domain lkg:TemporalFact .
lkg:provenance a owl:DatatypeProperty ; rdfs:domain lkg:TemporalFact ; rdfs:range xsd:string .
lkg:refutes a owl:ObjectProperty ; rdfs:domain lkg:TemporalFact ; rdfs:range lkg:TemporalFact .
lkg:supersedes a owl:ObjectProperty ; rdfs:domain lkg:TemporalFact ; rdfs:range lkg:TemporalFact ;
    rdfs:comment "An end event: the superseded fact's validity ends where this one starts. Drives forgetting in the state model." .
"""]
    # 16 lattice-position classes
    t.append("\n# ---------- the 16 lattice positions (start level x end level), classified by the reasoner ----------\n")
    t.append("lkg:LatticePosition a owl:Class ; rdfs:subClassOf lkg:TemporalFact .\n")
    names = []
    for s, sn in LEVELS:
        for e, en in LEVELS:
            n = f"Pos_{s}{e}"
            names.append("lkg:" + n)
            t.append(f"""lkg:{n} a owl:Class ; rdfs:label "({s},{e}) start {sn}, end {en}" ; rdfs:subClassOf lkg:LatticePosition ;
    owl:equivalentClass [ a owl:Class ; owl:intersectionOf ( lkg:TemporalFact
        [ a owl:Restriction ; owl:onProperty lkg:hasValidTime ; owl:someValuesFrom [ a owl:Class ; owl:intersectionOf (
            [ a owl:Restriction ; owl:onProperty lkg:hasStartBound ; owl:someValuesFrom lkg:{sn}Bound ]
            [ a owl:Restriction ; owl:onProperty lkg:hasEndBound ; owl:someValuesFrom lkg:{en}Bound ] ) ] ] ) ] .
""")
    t.append(f"[ a owl:AllDisjointClasses ; owl:members ( {' '.join(names)} ) ] .\n")
    return "".join(t)


def pv():
    return PREFIXES + """
<https://w3id.org/latticekg/pv> a owl:Ontology ;
    owl:versionIRI <https://w3id.org/latticekg/pv/0.2> ;
    owl:imports <https://w3id.org/latticekg> ;
    rdfs:label "LatticeKG pharmacovigilance module" ;
    rdfs:comment "Domain module for drug safety (FAERS, DailyMed labels, guidelines). Entity classes are Biolink categories; drugs link to RxNorm and ATC, reactions to MedDRA preferred terms." ;
    dcterms:license <https://creativecommons.org/licenses/by/4.0/> ;
    owl:versionInfo "0.2 (2026-10-12)" .

# ---------- Biolink categories used here (MIREOT) ----------
biolink:ChemicalOrDrugOrTreatment a owl:Class ; rdfs:subClassOf biolink:NamedThing .
biolink:Drug a owl:Class ; rdfs:subClassOf biolink:ChemicalOrDrugOrTreatment .
biolink:DiseaseOrPhenotypicFeature a owl:Class ; rdfs:subClassOf biolink:NamedThing .
biolink:Disease a owl:Class ; rdfs:subClassOf biolink:DiseaseOrPhenotypicFeature .
biolink:PhenotypicFeature a owl:Class ; rdfs:subClassOf biolink:DiseaseOrPhenotypicFeature .
biolink:Case a owl:Class ; rdfs:subClassOf biolink:NamedThing ; skos:altLabel "patient" .
biolink:DrugExposure a owl:Class .
biolink:InformationContentEntity a owl:Class ; rdfs:subClassOf biolink:NamedThing .
biolink:ChemicalOrDrugOrTreatmentAdverseEventAssociation a owl:Class ; rdfs:subClassOf biolink:Association .
biolink:CaseToPhenotypicFeatureAssociation a owl:Class ; rdfs:subClassOf biolink:Association .
biolink:has_adverse_event a owl:ObjectProperty ; rdfs:domain biolink:ChemicalOrDrugOrTreatment ; rdfs:range biolink:DiseaseOrPhenotypicFeature .
[ a owl:AllDisjointClasses ; owl:members ( biolink:ChemicalOrDrugOrTreatment biolink:DiseaseOrPhenotypicFeature biolink:Case biolink:InformationContentEntity ) ] .

# ---------- external identifiers ----------
lkg:rxnormConcept a owl:ObjectProperty ; rdfs:subPropertyOf skos:exactMatch ; rdfs:domain biolink:Drug ;
    rdfs:comment "RxNorm ingredient concept (RXNORM:<rxcui>)." .
lkg:atcClass a owl:ObjectProperty ; rdfs:domain biolink:Drug ;
    rdfs:comment "WHO ATC class (ATC:<code>); the class hierarchy drives ontology gating and rare-drug borrowing." .
lkg:meddraPreferredTerm a owl:DatatypeProperty ; rdfs:domain biolink:DiseaseOrPhenotypicFeature ; rdfs:range xsd:string ;
    rdfs:comment "MedDRA preferred term as reported in FAERS. MedDRA codes (MEDDRA:<code>) need a MedDRA licence and are added with skos:exactMatch when available." .
skos:exactMatch a owl:ObjectProperty .

# ---------- report provenance: FAERS case versions ----------
lkg:SafetyReport a owl:Class ; rdfs:subClassOf biolink:InformationContentEntity ;
    rdfs:comment "One version of an individual case safety report (FAERS primaryid). Versions of one case share lkg:caseId." .
lkg:caseId a owl:DatatypeProperty, owl:FunctionalProperty ; rdfs:domain lkg:SafetyReport ; rdfs:range xsd:string .
lkg:reportVersion a owl:DatatypeProperty, owl:FunctionalProperty ; rdfs:domain lkg:SafetyReport ; rdfs:range xsd:integer .
lkg:fdaReceived a owl:DatatypeProperty, owl:FunctionalProperty ; rdfs:domain lkg:SafetyReport ; rdfs:range xsd:dateTime ;
    rdfs:comment "FDA receipt date of this version. Facts stated in the report are recorded (lkg:recordedAt) at this time." .
lkg:reportedIn a owl:ObjectProperty ; rdfs:domain lkg:TemporalFact ; rdfs:range lkg:SafetyReport .
lkg:followUpOf a owl:ObjectProperty ; rdfs:domain lkg:SafetyReport ; rdfs:range lkg:SafetyReport .

# ---------- temporal facts in pharmacovigilance ----------
lkg:AdverseEventOccurrence a owl:Class ; rdfs:subClassOf lkg:TemporalFact , biolink:ChemicalOrDrugOrTreatmentAdverseEventAssociation ,
    [ a owl:Restriction ; owl:onProperty lkg:subjectEntity ; owl:someValuesFrom biolink:ChemicalOrDrugOrTreatment ] ,
    [ a owl:Restriction ; owl:onProperty lkg:objectEntity ; owl:someValuesFrom biolink:DiseaseOrPhenotypicFeature ] ;
    rdfs:comment "Drug D has adverse event R in a case; valid time starts at the reaction onset. Biolink predicate: biolink:has_adverse_event." ;
    skos:note "KGX export: subject, predicate biolink:has_adverse_event, object, knowledge_level observation, agent_type manual_agent, temporal_interval_qualifier = EDTF of the valid time." .
lkg:inCase a owl:ObjectProperty ; rdfs:range biolink:Case .
lkg:TreatmentEpisode a owl:Class ; rdfs:subClassOf lkg:TemporalFact ,
    [ a owl:Restriction ; owl:onProperty lkg:subjectEntity ; owl:someValuesFrom biolink:Case ] ,
    [ a owl:Restriction ; owl:onProperty lkg:objectEntity ; owl:someValuesFrom biolink:Drug ] ;
    skos:closeMatch biolink:DrugExposure .
lkg:FatalOutcome a owl:Class ; rdfs:subClassOf lkg:TemporalFact ;
    rdfs:comment "The case died. Often known only from a follow-up version: valid time early, recorded time late." .
lkg:LabelRevision a owl:Class ; rdfs:subClassOf lkg:TemporalFact ;
    rdfs:comment "A DailyMed label version; supersedes the previous version (an end event)." .

lkg:GuidelineRecommendation a owl:Class ; rdfs:subClassOf lkg:TemporalFact .
lkg:FirstLineRecommendation  a owl:Class ; rdfs:subClassOf lkg:GuidelineRecommendation .
lkg:SecondLineRecommendation a owl:Class ; rdfs:subClassOf lkg:GuidelineRecommendation ,
    [ a owl:Restriction ; owl:onProperty lkg:requiresPriorFailure ; owl:hasValue true ] .
lkg:FirstLineRecommendation owl:disjointWith lkg:SecondLineRecommendation .
lkg:requiresPriorFailure a owl:DatatypeProperty, owl:FunctionalProperty ; rdfs:range xsd:boolean .
lkg:TreatmentFailure a owl:Class ; rdfs:subClassOf lkg:TemporalFact .
lkg:SecondLineEpisode a owl:Class ; owl:equivalentClass [ a owl:Class ; owl:intersectionOf ( lkg:TreatmentEpisode
    [ a owl:Restriction ; owl:onProperty lkg:precededByFailure ; owl:someValuesFrom lkg:TreatmentFailure ] ) ] .
lkg:precededByFailure a owl:ObjectProperty ; rdfs:domain lkg:TreatmentEpisode ; rdfs:range lkg:TreatmentFailure .
lkg:EvidenceClaim a owl:Class ; rdfs:subClassOf lkg:TemporalFact .
lkg:AdverseEventSignal a owl:Class ; rdfs:subClassOf lkg:EvidenceClaim .
lkg:EvidenceRefutation a owl:Class ; rdfs:subClassOf lkg:TemporalFact ,
    [ a owl:Restriction ; owl:onProperty lkg:refutes ; owl:someValuesFrom lkg:EvidenceClaim ] .
lkg:LabObservation a owl:Class ; rdfs:subClassOf lkg:TemporalFact .
"""


BOUNDS = {}   # bound name -> lattice.Bound, used to write the EDTF qualifier


def bound(name, level, earliest=None, latest=None, gran=None, after=None):
    lv = {"Exact": Level.E, "Granular": Level.G, "Relative": Level.R, "Unknown": Level.U}[level]
    lo = day(earliest) if earliest else -10**9
    hi = day(latest) if latest else 10**9
    BOUNDS[name] = Bound(lv, lo, hi) if lv != Level.U else Bound(Level.U)
    s = f"lkg:{name} a lkg:EndpointBound ; lkg:hasLevel lkg:{level}"
    if earliest:
        s += f' ; lkg:earliest "{earliest}T00:00:00"^^xsd:dateTime'
    if latest:
        s += f' ; lkg:latest "{latest}T00:00:00"^^xsd:dateTime'
    if gran:
        s += f" ; lkg:hasGranularity {gran}"
    if after:
        s += f" ; lkg:anchoredAfter lkg:{after}"
    return s + " .\n"


def fact(fid, cls, start, end, recorded, conf, kl, prov, extra="", open_end=False, agent="manual_agent"):
    q = edtf_interval(BOUNDS[start], BOUNDS[end], open_end)
    qual = f' ; biolink:temporal_interval_qualifier "{q}"' if q else ""
    return (f"lkg:{fid} a lkg:{cls} ; lkg:hasValidTime lkg:{fid}_vt ; "
            f'lkg:recordedAt "{recorded}T00:00:00"^^xsd:dateTime ; lkg:confidence "{conf}"^^xsd:decimal ; '
            f'biolink:knowledge_level kl:{kl} ; biolink:agent_type at:{agent} ; lkg:provenance "{prov}"{qual}{extra} .\n'
            f"lkg:{fid}_vt a lkg:UncertainInterval ; lkg:hasStartBound lkg:{start} ; lkg:hasEndBound lkg:{end}"
            + (' ; lkg:openEnded true' if open_end else "") + " .\n")


def abox():
    BOUNDS.clear()
    a = [PREFIXES, "\n# Worked example from the design notes (facts 1-7). Fact 4 is recorded in 2023.\n",
         "lkg:patient1 a biolink:Case . lkg:drugD a biolink:Drug . lkg:drugA a biolink:Drug . lkg:diseaseX a biolink:Disease .\n"]
    a += [bound("f1_s", "Exact", "2015-03-01", "2015-03-01"), bound("f1_e", "Exact", "2021-06-01", "2021-06-01"),
          fact("f1", "FirstLineRecommendation", "f1_s", "f1_e", "2015-03-01", "1.0", "knowledge_assertion", "guideline v1", ' ; lkg:objectEntity lkg:drugD')]
    a += [bound("f2_s", "Exact", "2021-06-01", "2021-06-01"), bound("f2_e", "Unknown"),
          fact("f2", "SecondLineRecommendation", "f2_s", "f2_e", "2021-06-01", "1.0", "knowledge_assertion", "guideline v2",
               ' ; lkg:objectEntity lkg:drugD ; lkg:supersedes lkg:f1', open_end=True)]
    a += [bound("f3_s", "Granular", "2019-08-01", "2019-08-31", "time:unitMonth"), bound("f3_e", "Unknown"),
          fact("f3", "AdverseEventSignal", "f3_s", "f3_e", "2019-08-15", "0.6", "statistical_association", "observational study", ' ; lkg:objectEntity lkg:drugD', open_end=True, agent="data_analysis_pipeline")]
    # The refutation is retroactive: it says the claim was never true (valid from 2019-08),
    # but it was only learned in 2023 (recorded). Valid-time-only systems leak it into 2022.
    a += [bound("f4_s", "Granular", "2019-08-01", "2019-08-31", "time:unitMonth"), bound("f4_e", "Unknown"),
          fact("f4", "EvidenceRefutation", "f4_s", "f4_e", "2023-03-01", "0.9", "statistical_association", "meta-analysis", ' ; lkg:refutes lkg:f3', open_end=True, agent="data_analysis_pipeline")]
    a += [bound("f5_s", "Granular", "2019-10-01", "2019-12-31", "lkg:unitQuarter"), bound("f5_e", "Granular", "2019-10-01", "2019-12-31", "lkg:unitQuarter"),
          fact("f5", "TreatmentFailure", "f5_s", "f5_e", "2020-01-20", "0.9", "observation", "text-mined clinical note", ' ; lkg:subjectEntity lkg:patient1 ; lkg:objectEntity lkg:drugA', agent="text_mining_agent")]
    a += [bound("f6_s", "Exact", "2020-02-10", "2020-02-10"), bound("f6_e", "Unknown"),
          fact("f6", "TreatmentEpisode", "f6_s", "f6_e", "2020-02-11", "1.0", "observation", "pharmacy record",
               ' ; lkg:subjectEntity lkg:patient1 ; lkg:objectEntity lkg:drugD ; lkg:precededByFailure lkg:f5', open_end=True)]
    a += [bound("f7_s", "Relative", after="f6"), bound("f7_e", "Unknown"),
          fact("f7", "LabObservation", "f7_s", "f7_e", "2022-06-30", "1.0", "observation", "lab flag (date missing)", ' ; lkg:subjectEntity lkg:patient1')]
    return "".join(a)


def faers_example():
    """One real-shaped FAERS case: adalimumab (RxNorm 327361, ATC L04AB, both checked on RxNav), injection-site
    reaction with onset known to the month, therapy start exact, and a fatal outcome that arrives only in the
    follow-up version. Identifiers are real; the case itself is illustrative."""
    BOUNDS.clear()
    a = [PREFIXES, "\n# Illustrative FAERS case with real drug identifiers (see build_ontology.faers_example).\n",
         "lkg:adalimumab a biolink:Drug ; rdfs:label \"adalimumab\" ; lkg:rxnormConcept RXNORM:327361 ; lkg:atcClass ATC:L04AB .\n",
         "lkg:pt_injection_site_pain a biolink:PhenotypicFeature ; rdfs:label \"injection site pain\" ; lkg:meddraPreferredTerm \"Injection site pain\" .\n",
         "lkg:case_demo a biolink:Case .\n",
         'lkg:rep_v1 a lkg:SafetyReport ; lkg:caseId "DEMO-1" ; lkg:reportVersion 1 ; lkg:fdaReceived "2023-05-02T00:00:00"^^xsd:dateTime .\n',
         'lkg:rep_v2 a lkg:SafetyReport ; lkg:caseId "DEMO-1" ; lkg:reportVersion 2 ; lkg:fdaReceived "2023-07-18T00:00:00"^^xsd:dateTime ; lkg:followUpOf lkg:rep_v1 .\n']
    a += [bound("x1_s", "Exact", "2023-02-14", "2023-02-14"), bound("x1_e", "Unknown"),
          fact("x1", "TreatmentEpisode", "x1_s", "x1_e", "2023-05-02", "1.0", "observation", "FAERS THER start_dt",
               " ; lkg:subjectEntity lkg:case_demo ; lkg:objectEntity lkg:adalimumab ; lkg:reportedIn lkg:rep_v1", open_end=True)]
    a += [bound("x2_s", "Granular", "2023-03-01", "2023-03-31", "time:unitMonth"), bound("x2_e", "Unknown"),
          fact("x2", "AdverseEventOccurrence", "x2_s", "x2_e", "2023-05-02", "1.0", "observation", "FAERS DEMO event_dt (month)",
               " ; lkg:subjectEntity lkg:adalimumab ; lkg:objectEntity lkg:pt_injection_site_pain ; lkg:inCase lkg:case_demo ; lkg:reportedIn lkg:rep_v1")]
    a += [bound("x3_s", "Relative", "2023-03-01", "2023-07-18", after="x2"), bound("x3_e", "Unknown"),
          fact("x3", "FatalOutcome", "x3_s", "x3_e", "2023-07-18", "1.0", "observation", "FAERS OUTC DE (follow-up only)",
               " ; lkg:subjectEntity lkg:case_demo ; lkg:reportedIn lkg:rep_v2")]
    return "".join(a)


def bad_abox():
    return PREFIXES + """
# Deliberately inconsistent: one recommendation that is both first- and second-line,
# and a bound that claims two certainty levels. The reasoner must reject this file.
lkg:bad1 a lkg:FirstLineRecommendation, lkg:SecondLineRecommendation .
lkg:badB a lkg:EndpointBound ; lkg:hasLevel lkg:Exact , lkg:Granular .
"""


def shapes():
    return PREFIXES + """
# OWL cannot compare two date values, so ordering checks live in SHACL.
lkg:BoundOrderShape a sh:NodeShape ; sh:targetClass lkg:EndpointBound ;
    sh:property [ sh:path lkg:earliest ; sh:lessThanOrEquals lkg:latest ;
                  sh:message "earliest must be <= latest (empty range = conflict between sources)" ] .

lkg:IntervalOrderShape a sh:NodeShape ; sh:targetClass lkg:UncertainInterval ;
    sh:sparql [ sh:message "start cannot be certainly after end" ;
      sh:select \"\"\"PREFIX lkg: <https://w3id.org/latticekg#>
        SELECT $this WHERE { $this lkg:hasStartBound ?s ; lkg:hasEndBound ?e .
                             ?s lkg:earliest ?se . ?e lkg:latest ?el . FILTER(?se > ?el) }\"\"\" ] .

lkg:ExactShape a sh:NodeShape ; sh:targetClass lkg:EndpointBound ;
    sh:sparql [ sh:message "an Exact bound must have earliest = latest" ;
      sh:select \"\"\"PREFIX lkg: <https://w3id.org/latticekg#>
        SELECT $this WHERE { $this lkg:hasLevel lkg:Exact ; lkg:earliest ?a ; lkg:latest ?b . FILTER(?a != ?b) }\"\"\" ] .

lkg:FactShape a sh:NodeShape ; sh:targetClass lkg:TemporalFact ;
    sh:property [ sh:path lkg:recordedAt ; sh:minCount 1 ; sh:maxCount 1 ; sh:datatype xsd:dateTime ] ;
    sh:property [ sh:path biolink:knowledge_level ; sh:minCount 1 ; sh:maxCount 1 ;
                  sh:in ( """ + " ".join("kl:" + v for v in KL) + """ ) ] ;
    sh:property [ sh:path biolink:agent_type ; sh:minCount 1 ; sh:maxCount 1 ;
                  sh:in ( """ + " ".join("at:" + v for v in AT) + """ ) ] ;
    sh:property [ sh:path biolink:temporal_interval_qualifier ; sh:maxCount 1 ; sh:datatype xsd:string ;
                  sh:pattern '""" + EDTF_PATTERN + """' ;
                  sh:message "temporal_interval_qualifier must be a LatticeKG EDTF interval (ISO 8601-2)" ] ;
    sh:property [ sh:path lkg:confidence ; sh:minCount 1 ; sh:minInclusive 0 ; sh:maxInclusive 1 ] .
"""


def write_single_file():
    """latticekg.ttl: core + PV module in one file, the ontology file for the Phase 1 submission (<= 3 MB).
    Keeps owl:imports of OWL-Time; drops the PV module's import of the core (they are merged)."""
    import rdflib
    from rdflib.namespace import OWL, RDF
    g = rdflib.Graph()
    for f in ("latticekg-core.ttl", "latticekg-pv.ttl"):
        g.parse(HERE / f, format="turtle")
    pv_iri = rdflib.URIRef("https://w3id.org/latticekg/pv"); core_iri = rdflib.URIRef("https://w3id.org/latticekg")
    for t in list(g.triples((pv_iri, None, None))):
        g.remove(t)
    g.set((core_iri, rdflib.RDFS.label, rdflib.Literal("LatticeKG: temporal core and pharmacovigilance module")))
    for pfx, ns in (("lkg", "https://w3id.org/latticekg#"), ("biolink", "https://w3id.org/biolink/vocab/"),
                    ("kl", "https://w3id.org/biolink/vocab/KnowledgeLevelEnum#"), ("at", "https://w3id.org/biolink/vocab/AgentTypeEnum#"),
                    ("time", "http://www.w3.org/2006/time#"), ("RXNORM", "http://purl.bioontology.org/ontology/RXNORM/"),
                    ("ATC", "http://purl.bioontology.org/ontology/ATC/"), ("skos", "http://www.w3.org/2004/02/skos/core#"),
                    ("dcterms", "http://purl.org/dc/terms/")):
        g.bind(pfx, ns, override=True)
    g.serialize(HERE / "latticekg.ttl", format="turtle")
    print(f"wrote latticekg.ttl ({len(g)} triples, {(HERE / 'latticekg.ttl').stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    for name, fn in [("latticekg-core.ttl", core), ("latticekg-pv.ttl", pv), ("example-abox.ttl", abox),
                     ("shapes.ttl", shapes), ("bad-abox.ttl", bad_abox), ("faers-example.ttl", faers_example)]:
        (HERE / name).write_text(fn())
        print("wrote", name)
    write_single_file()
