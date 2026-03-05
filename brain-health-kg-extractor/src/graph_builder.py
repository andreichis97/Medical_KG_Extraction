"""Graph builder: assembles an RDFLib graph from linked entities and relations.

Steps:
1. Initialize graph with ontology prefixes.
2. Assert rdf:type and rdfs:label for each entity.
3. Assert data properties from entity attributes.
4. Assert object property triples for each validated relation.
5. Optionally add provenance (rdfs:comment with source text snippet).
6. Serialize to Turtle.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from .models import ExtractedRelation, LinkedEntity

logger = logging.getLogger(__name__)

BRH = Namespace("http://example.org/brain-health#")
BIRNLEX = Namespace("http://uri.neuinfo.org/nif/nifstd/birnlex_")
NIFRID = Namespace("http://uri.neuinfo.org/nif/nifstd/readable/")
NLX = Namespace("http://uri.neuinfo.org/nif/nifstd/nlx_")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")

# Ontology class URI map: entity_type string → brh: class URIRef
_CLASS_MAP: dict[str, URIRef] = {
    "Patient": BRH.Patient,
    "BrainDisease": BRH.BrainDisease,
    "NeurodegenerativeDisease": BRH.NeurodegenerativeDisease,
    "BrainRegion": BRH.BrainRegion,
    "CognitiveTest": BRH.CognitiveTest,
    "ImagingStudy": BRH.ImagingStudy,
    "Symptom": BRH.Symptom,
    "Biomarker": BRH.Biomarker,
    "CognitiveDomain": BRH.CognitiveDomain,
    "Treatment": BRH.Treatment,
    "Pharmacotherapy": BRH.Pharmacotherapy,
    "Clinician": BRH.Clinician,
    "Neurologist": BRH.Neurologist,
    "ClinicalFinding": BRH.ClinicalFinding,
    "RiskLevel": BRH.RiskLevel,
    "DiagnosticAssessment": BRH.DiagnosticAssessment,
    "MRIScanner": BRH.MRIScanner,
}

# Predicate URI map: predicate string → brh: property URIRef
_PREDICATE_MAP: dict[str, URIRef] = {
    "hasBrainDisease": BRH.hasBrainDisease,
    "testResults": BRH.testResults,
    "assessesRegion": BRH.assessesRegion,
    "measuresDomain": BRH.measuresDomain,
    "hasBiomarker": BRH.hasBiomarker,
    "performedBy": BRH.performedBy,
    "hasSymptom": BRH.hasSymptom,
    "hasAffectedRegion": BRH.hasAffectedRegion,
    "usesEquipment": BRH.usesEquipment,
}


def _init_graph() -> Graph:
    g = Graph()
    g.bind("brh", BRH)
    g.bind("brh_birnlex", BIRNLEX)
    g.bind("nifrid", NIFRID)
    g.bind("nlx", NLX)
    g.bind("owl", OWL)
    g.bind("skos", SKOS)
    return g


def _safe_date(date_str: str | None) -> Literal | None:
    if not date_str:
        return None
    try:
        parsed = date.fromisoformat(date_str)
        return Literal(parsed.isoformat(), datatype=XSD.date)
    except (ValueError, TypeError):
        logger.warning("Could not parse date: %s", date_str)
        return None


class GraphBuilder:
    """Build an RDFLib graph from linked entities and extracted relations."""

    def __init__(self, include_provenance: bool = True) -> None:
        self.include_provenance = include_provenance

    def build(
        self,
        linked_entities: list[LinkedEntity],
        relations: list[ExtractedRelation],
    ) -> Graph:
        g = _init_graph()
        name_to_uri: dict[str, URIRef] = {}

        # --- Assert entity triples ---
        for le in linked_entities:
            entity = le.entity
            uri = le.uri
            name_to_uri[entity.normalized_name.lower()] = uri

            # rdf:type
            cls_uri = _CLASS_MAP.get(entity.entity_type)
            if cls_uri:
                g.add((uri, RDF.type, cls_uri))

            # rdfs:label
            g.add((uri, RDFS.label, Literal(entity.normalized_name, lang="en")))

            # Provenance: link method as rdfs:comment
            if self.include_provenance:
                prov = (
                    f"Extracted from text: '{entity.text_span}' "
                    f"(method={le.link_method}, confidence={le.link_confidence:.2f})"
                )
                g.add((uri, RDFS.comment, Literal(prov, lang="en")))

            # Data properties from attributes
            attrs = entity.attributes
            if entity.entity_type == "Patient" and attrs.age is not None:
                g.add((uri, BRH.patientAge, Literal(attrs.age, datatype=XSD.integer)))

            if entity.entity_type in {"CognitiveTest", "ImagingStudy"}:
                if attrs.score is not None:
                    g.add((uri, BRH.testScore, Literal(attrs.score, datatype=XSD.decimal)))
                if attrs.normal_range_min is not None:
                    g.add((uri, BRH.normalRangeMin, Literal(attrs.normal_range_min, datatype=XSD.decimal)))
                if attrs.normal_range_max is not None:
                    g.add((uri, BRH.normalRangeMax, Literal(attrs.normal_range_max, datatype=XSD.decimal)))
                if attrs.date:
                    lit = _safe_date(attrs.date)
                    if lit:
                        g.add((uri, BRH.assessmentDate, lit))

            if entity.entity_type == "ImagingStudy":
                if attrs.modality:
                    g.add((uri, BRH.imagingModality, Literal(attrs.modality, datatype=XSD.string)))
                for finding_text in attrs.findings:
                    if finding_text.strip():
                        g.add((uri, BRH.finding, Literal(finding_text.strip(), lang="en")))

            if entity.entity_type == "MRIScanner" and attrs.snr is not None:
                g.add((uri, BRH.signalToNoiseRatio, Literal(float(attrs.snr), datatype=XSD.float)))

        # --- Assert relation triples ---
        for rel in relations:
            subj_uri = name_to_uri.get(rel.subject_name.lower())
            obj_uri = name_to_uri.get(rel.object_name.lower())
            pred_uri = _PREDICATE_MAP.get(rel.predicate)

            if subj_uri is None:
                logger.warning("Relation subject '%s' has no URI; skipping", rel.subject_name)
                continue
            if obj_uri is None:
                logger.warning("Relation object '%s' has no URI; skipping", rel.object_name)
                continue
            if pred_uri is None:
                logger.warning("Unknown predicate '%s'; skipping", rel.predicate)
                continue

            g.add((subj_uri, pred_uri, obj_uri))

            if self.include_provenance and rel.evidence:
                reif = URIRef(str(subj_uri) + "_" + rel.predicate + "_" + str(obj_uri).split("#")[-1])
                g.add((reif, RDF.type, RDF.Statement))
                g.add((reif, RDF.subject, subj_uri))
                g.add((reif, RDF.predicate, pred_uri))
                g.add((reif, RDF.object, obj_uri))
                g.add((reif, RDFS.comment, Literal(rel.evidence, lang="en")))

        logger.info(
            "Graph built: %d triples from %d entities and %d relations",
            len(g),
            len(linked_entities),
            len(relations),
        )
        return g

    def serialize(self, g: Graph, output_path: Path) -> None:
        """Serialize the graph to Turtle format."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        g.serialize(destination=str(output_path), format="turtle")
        logger.info("Serialized graph to %s (%d triples)", output_path, len(g))
