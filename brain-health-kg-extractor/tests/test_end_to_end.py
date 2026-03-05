"""End-to-end integration tests (offline, mocked LLM).

These tests verify the complete pipeline without making real API calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

SAMPLE_NOTE_PATH = Path(__file__).parent / "sample_notes" / "patient_001.txt"
TBOX_PATH = Path(__file__).parent.parent / "ontology" / "brain_health_tbox.ttl"
SHACL_PATH = Path(__file__).parent.parent / "ontology" / "shacl_shapes.ttl"


def _make_mock_entity_response():
    """Return a mock Azure OpenAI response for entity extraction."""
    from src.models import EntityAttributes, EntityExtractionResult, ExtractedEntity

    result = EntityExtractionResult(entities=[
        ExtractedEntity(
            text_span="James Wilson",
            entity_type="Patient",
            normalized_name="James Wilson",
            attributes=EntityAttributes(age=74),
            confidence=0.99,
        ),
        ExtractedEntity(
            text_span="Alzheimer's disease",
            entity_type="NeurodegenerativeDisease",
            normalized_name="Alzheimer's disease",
            attributes=EntityAttributes(),
            confidence=0.98,
        ),
        ExtractedEntity(
            text_span="MoCA",
            entity_type="CognitiveTest",
            normalized_name="Montreal Cognitive Assessment",
            attributes=EntityAttributes(score=19.0, normal_range_min=26.0, normal_range_max=30.0, date="2024-03-15"),
            confidence=0.95,
        ),
        ExtractedEntity(
            text_span="memory decline",
            entity_type="Symptom",
            normalized_name="memory decline",
            attributes=EntityAttributes(),
            confidence=0.9,
        ),
        ExtractedEntity(
            text_span="hippocampus",
            entity_type="BrainRegion",
            normalized_name="hippocampus",
            attributes=EntityAttributes(),
            confidence=0.9,
        ),
        ExtractedEntity(
            text_span="Dr. Sarah Chen",
            entity_type="Clinician",
            normalized_name="Sarah Chen",
            attributes=EntityAttributes(),
            confidence=0.9,
        ),
        ExtractedEntity(
            text_span="donepezil",
            entity_type="Pharmacotherapy",
            normalized_name="donepezil",
            attributes=EntityAttributes(),
            confidence=0.99,
        ),
        ExtractedEntity(
            text_span="Brain MRI",
            entity_type="ImagingStudy",
            normalized_name="Brain MRI",
            attributes=EntityAttributes(
                modality="3T MRI",
                date="2024-03-10",
                findings=["moderate bilateral hippocampal atrophy"],
            ),
            confidence=0.95,
        ),
    ])

    mock_msg = MagicMock()
    mock_msg.parsed = result
    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    return mock_response


def _make_mock_relation_response():
    """Return a mock Azure OpenAI response for relation extraction."""
    from src.models import ExtractedRelation, RelationExtractionResult

    result = RelationExtractionResult(relations=[
        ExtractedRelation(
            subject_name="James Wilson",
            predicate="hasBrainDisease",
            object_name="Alzheimer's disease",
            confidence=0.98,
            evidence="patient meets criteria for probable Alzheimer's disease",
        ),
        ExtractedRelation(
            subject_name="James Wilson",
            predicate="testResults",
            object_name="Montreal Cognitive Assessment",
            confidence=0.95,
            evidence="MoCA was administered",
        ),
        ExtractedRelation(
            subject_name="James Wilson",
            predicate="hasSymptom",
            object_name="memory decline",
            confidence=0.92,
            evidence="progressive memory decline",
        ),
        ExtractedRelation(
            subject_name="Montreal Cognitive Assessment",
            predicate="performedBy",
            object_name="Sarah Chen",
            confidence=0.9,
            evidence="administered by Dr. Sarah Chen",
        ),
        ExtractedRelation(
            subject_name="Brain MRI",
            predicate="assessesRegion",
            object_name="hippocampus",
            confidence=0.88,
            evidence="moderate bilateral hippocampal atrophy",
        ),
    ])

    mock_msg = MagicMock()
    mock_msg.parsed = result
    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    return mock_response


@pytest.fixture(scope="module")
def mock_client():
    client = MagicMock()
    client.beta.chat.completions.parse.return_value = _make_mock_entity_response()
    return client


class TestEndToEnd:
    def test_preprocess_sample_note(self):
        from src.preprocessor import preprocess
        doc = preprocess(SAMPLE_NOTE_PATH)
        assert doc.filename == "patient_001.txt"
        assert len(doc.sections) >= 3

    def test_entity_extraction_with_mock(self, mock_client):
        from src.entity_extractor import EntityExtractor
        from src.preprocessor import preprocess

        extractor = EntityExtractor(
            client=mock_client,
            model="gpt-4o",
            confidence_threshold=0.3,
        )
        doc = preprocess(SAMPLE_NOTE_PATH)
        entities = extractor.extract(doc)
        assert len(entities) > 0
        entity_types = {e.entity_type for e in entities}
        assert "Patient" in entity_types

    def test_entity_linking_with_mock(self, mock_client):
        from src.entity_extractor import EntityExtractor
        from src.entity_linker import EntityLinker
        from src.ontology_parser import OntologyParser
        from src.preprocessor import preprocess

        onto = OntologyParser(TBOX_PATH)
        extractor = EntityExtractor(client=mock_client, model="gpt-4o", confidence_threshold=0.3)
        linker = EntityLinker(ontology_parser=onto)

        doc = preprocess(SAMPLE_NOTE_PATH)
        entities = extractor.extract(doc)
        linked, minted = linker.link(entities)

        assert len(linked) == len(entities)
        # Alzheimer's disease should be exactly linked
        ad = next((le for le in linked if le.entity.entity_type == "NeurodegenerativeDisease"), None)
        if ad:
            assert ad.link_method in ("exact", "fuzzy")

    def test_full_pipeline_produces_ttl(self, mock_client, tmp_path):
        from src.entity_extractor import EntityExtractor
        from src.entity_linker import EntityLinker
        from src.graph_builder import GraphBuilder
        from src.ontology_parser import OntologyParser
        from src.preprocessor import preprocess
        from src.relation_extractor import RelationExtractor

        onto = OntologyParser(TBOX_PATH)
        doc = preprocess(SAMPLE_NOTE_PATH)

        extractor = EntityExtractor(client=mock_client, model="gpt-4o", confidence_threshold=0.3)
        entities = extractor.extract(doc)

        # Mock relation extraction
        mock_client.beta.chat.completions.parse.return_value = _make_mock_relation_response()
        rel_extractor = RelationExtractor(client=mock_client, model="gpt-4o")
        relations, discarded = rel_extractor.extract(entities, doc)

        linker = EntityLinker(ontology_parser=onto)
        linked, minted = linker.link(entities)

        builder = GraphBuilder(include_provenance=True)
        graph = builder.build(linked, relations)

        out = tmp_path / "patient_001.ttl"
        builder.serialize(graph, out)
        assert out.exists()
        assert out.stat().st_size > 0

        content = out.read_text()
        assert "@prefix" in content

    def test_gap_logger_output(self, mock_client, tmp_path):
        from src.entity_extractor import EntityExtractor
        from src.entity_linker import EntityLinker
        from src.gap_logger import GapLogger
        from src.ontology_parser import OntologyParser
        from src.preprocessor import preprocess

        onto = OntologyParser(TBOX_PATH)
        doc = preprocess(SAMPLE_NOTE_PATH)
        extractor = EntityExtractor(client=mock_client, model="gpt-4o", confidence_threshold=0.3)
        entities = extractor.extract(doc)
        linker = EntityLinker(ontology_parser=onto)
        linked, minted = linker.link(entities)

        gap_logger = GapLogger()
        gap_logger.ingest_minted_uris(minted)

        gap_path = tmp_path / "patient_001_gaps.json"
        gap_logger.write(gap_path)

        assert gap_path.exists()
        data = json.loads(gap_path.read_text())
        assert "minted_uris" in data
        assert "discarded_relations" in data

    def test_shacl_validation_runs(self, mock_client, tmp_path):
        from rdflib import Graph

        from src.entity_extractor import EntityExtractor
        from src.entity_linker import EntityLinker
        from src.graph_builder import GraphBuilder
        from src.ontology_parser import OntologyParser
        from src.preprocessor import preprocess
        from src.validator import validate

        onto = OntologyParser(TBOX_PATH)
        doc = preprocess(SAMPLE_NOTE_PATH)
        extractor = EntityExtractor(client=mock_client, model="gpt-4o", confidence_threshold=0.3)
        entities = extractor.extract(doc)
        linker = EntityLinker(ontology_parser=onto)
        linked, _ = linker.link(entities)

        builder = GraphBuilder(include_provenance=False)
        graph = builder.build(linked, [])

        result = validate(graph, SHACL_PATH, TBOX_PATH)
        # Result should be a ValidationResult (may or may not conform)
        assert hasattr(result, "conforms")
        assert isinstance(result.violations, list)
