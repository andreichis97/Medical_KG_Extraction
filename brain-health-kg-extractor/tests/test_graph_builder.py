"""Unit tests for graph_builder.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from rdflib import Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD

BRH = Namespace("http://example.org/brain-health#")
TBOX_PATH = Path(__file__).parent.parent / "ontology" / "brain_health_tbox.ttl"


def _make_linked(normalized_name, entity_type, uri_str, link_method="exact",
                 link_confidence=1.0, **attr_kwargs):
    from src.entity_linker import mint_uri
    from src.models import EntityAttributes, ExtractedEntity, LinkedEntity

    attrs = EntityAttributes(**attr_kwargs)
    entity = ExtractedEntity(
        text_span=normalized_name,
        entity_type=entity_type,
        normalized_name=normalized_name,
        attributes=attrs,
        confidence=0.9,
    )
    uri = URIRef(uri_str) if uri_str else mint_uri(entity_type, normalized_name)
    return LinkedEntity(entity=entity, uri=uri, link_method=link_method, link_confidence=link_confidence)


def _make_relation(subject, predicate, obj, confidence=0.9, evidence="test evidence"):
    from src.models import ExtractedRelation
    return ExtractedRelation(
        subject_name=subject,
        predicate=predicate,
        object_name=obj,
        confidence=confidence,
        evidence=evidence,
    )


@pytest.fixture
def builder():
    from src.graph_builder import GraphBuilder
    return GraphBuilder(include_provenance=False)


@pytest.fixture
def builder_with_prov():
    from src.graph_builder import GraphBuilder
    return GraphBuilder(include_provenance=True)


class TestGraphBuilder:
    def test_empty_inputs(self, builder):
        g = builder.build([], [])
        assert len(g) == 0

    def test_patient_type_asserted(self, builder):
        le = _make_linked("John Doe", "Patient", "http://example.org/brain-health#patient_john_doe")
        g = builder.build([le], [])
        assert (le.uri, RDF.type, BRH.Patient) in g

    def test_patient_label_asserted(self, builder):
        le = _make_linked("John Doe", "Patient", "http://example.org/brain-health#patient_john_doe")
        g = builder.build([le], [])
        labels = list(g.objects(le.uri, RDFS.label))
        assert any("John Doe" in str(l) for l in labels)

    def test_patient_age_asserted(self, builder):
        le = _make_linked(
            "John Doe", "Patient",
            "http://example.org/brain-health#patient_john_doe",
            age=72,
        )
        g = builder.build([le], [])
        ages = list(g.objects(le.uri, BRH.patientAge))
        assert len(ages) == 1
        assert int(ages[0]) == 72

    def test_cognitive_test_score(self, builder):
        le = _make_linked(
            "MoCA", "CognitiveTest",
            "http://example.org/brain-health#cogtest_moca",
            score=24.0,
            normal_range_min=26.0,
            normal_range_max=30.0,
            date="2024-03-15",
        )
        g = builder.build([le], [])
        scores = list(g.objects(le.uri, BRH.testScore))
        assert len(scores) == 1
        assert float(scores[0]) == 24.0

    def test_imaging_study_modality(self, builder):
        le = _make_linked(
            "Brain MRI", "ImagingStudy",
            "http://example.org/brain-health#imaging_brain_mri",
            modality="3T MRI",
        )
        g = builder.build([le], [])
        modalities = list(g.objects(le.uri, BRH.imagingModality))
        assert len(modalities) == 1
        assert str(modalities[0]) == "3T MRI"

    def test_imaging_finding_lang_string(self, builder):
        le = _make_linked(
            "Brain MRI", "ImagingStudy",
            "http://example.org/brain-health#imaging_brain_mri",
            findings=["Hippocampal atrophy noted."],
        )
        g = builder.build([le], [])
        findings = list(g.objects(le.uri, BRH.finding))
        assert len(findings) == 1
        assert findings[0].language == "en"

    def test_relation_triple_asserted(self, builder):
        patient_uri = "http://example.org/brain-health#patient_jane"
        disease_uri = "http://example.org/brain-health#disease_alzheimers"
        le_patient = _make_linked("Jane", "Patient", patient_uri)
        le_disease = _make_linked("Alzheimer's disease", "NeurodegenerativeDisease", disease_uri)
        rel = _make_relation("Jane", "hasBrainDisease", "Alzheimer's disease")

        g = builder.build([le_patient, le_disease], [rel])
        assert (URIRef(patient_uri), BRH.hasBrainDisease, URIRef(disease_uri)) in g

    def test_serialise_to_turtle(self, builder, tmp_path):
        le = _make_linked("Jane", "Patient", "http://example.org/brain-health#patient_jane")
        g = builder.build([le], [])
        out = tmp_path / "test.ttl"
        builder.serialize(g, out)
        assert out.exists()
        content = out.read_text()
        assert "brh" in content or "brain-health" in content

    def test_provenance_comment_added(self, builder_with_prov):
        le = _make_linked("Jane", "Patient", "http://example.org/brain-health#patient_jane")
        g = builder_with_prov.build([le], [])
        comments = list(g.objects(le.uri, RDFS.comment))
        assert len(comments) > 0
