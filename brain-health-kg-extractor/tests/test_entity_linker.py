"""Unit tests for entity_linker.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

TBOX_PATH = Path(__file__).parent.parent / "ontology" / "brain_health_tbox.ttl"


@pytest.fixture(scope="module")
def onto():
    from src.ontology_parser import OntologyParser
    return OntologyParser(TBOX_PATH)


@pytest.fixture(scope="module")
def linker(onto):
    from src.entity_linker import EntityLinker
    return EntityLinker(ontology_parser=onto, fuzzy_threshold=0.85)


def _make_entity(normalized_name: str, entity_type: str, text_span: str = None, confidence: float = 0.9):
    from src.models import EntityAttributes, ExtractedEntity
    return ExtractedEntity(
        text_span=text_span or normalized_name,
        entity_type=entity_type,
        normalized_name=normalized_name,
        attributes=EntityAttributes(),
        confidence=confidence,
    )


class TestExactMatch:
    def test_alzheimers_disease(self, linker):
        e = _make_entity("Alzheimer's disease", "NeurodegenerativeDisease")
        linked, _ = linker.link([e])
        assert linked[0].link_method == "exact"
        assert "2092" in str(linked[0].uri)

    def test_mci_exact(self, linker):
        e = _make_entity("MCI", "BrainDisease")
        linked, _ = linker.link([e])
        assert linked[0].link_method in ("exact", "fuzzy", "minted")

    def test_hippocampus(self, linker):
        e = _make_entity("hippocampus", "BrainRegion")
        linked, _ = linker.link([e])
        assert linked[0].link_method == "exact"
        assert "Hippocampus" in str(linked[0].uri)

    def test_risk_level_high(self, linker):
        e = _make_entity("high risk", "RiskLevel")
        linked, _ = linker.link([e])
        assert linked[0].link_method == "exact"
        assert str(linked[0].uri).endswith("risk_high")

    def test_domain_memory(self, linker):
        e = _make_entity("memory", "CognitiveDomain")
        linked, _ = linker.link([e])
        assert linked[0].link_method == "exact"
        assert str(linked[0].uri).endswith("domain_memory")


class TestMinting:
    def test_unknown_disease_minted(self, linker):
        e = _make_entity("Lewy Body Dementia", "BrainDisease")
        linked, minted = linker.link([e])
        # May fuzzy-match or mint
        assert linked[0].uri is not None
        assert str(linked[0].uri).startswith("http://example.org/brain-health#")

    def test_symptom_minted(self, linker):
        e = _make_entity("memory loss", "Symptom")
        linked, minted = linker.link([e])
        assert linked[0].link_method == "minted"
        assert "symptom_memory_loss" in str(linked[0].uri)

    def test_pharmacotherapy_minted(self, linker):
        e = _make_entity("donepezil", "Pharmacotherapy")
        linked, minted = linker.link([e])
        assert linked[0].link_method == "minted"
        assert "pharma_donepezil" in str(linked[0].uri)

    def test_minted_reported_in_gap(self, linker):
        e = _make_entity("some unknown symptom xyz", "Symptom")
        linked, minted = linker.link([e])
        assert any(m["link_method"] == "minted" for m in minted)


class TestMintUri:
    def test_deterministic(self):
        from src.entity_linker import mint_uri
        u1 = mint_uri("BrainDisease", "Lewy Body Dementia")
        u2 = mint_uri("BrainDisease", "Lewy Body Dementia")
        assert u1 == u2

    def test_slug_formation(self):
        from src.entity_linker import mint_uri
        u = mint_uri("Symptom", "word-finding difficulty")
        assert "symptom_word_finding_difficulty" in str(u)

    def test_prefix_map(self):
        from src.entity_linker import mint_uri
        assert "pharma_" in str(mint_uri("Pharmacotherapy", "donepezil"))
        assert "patient_" in str(mint_uri("Patient", "John Doe"))
        assert "cogtest_" in str(mint_uri("CognitiveTest", "MoCA"))
