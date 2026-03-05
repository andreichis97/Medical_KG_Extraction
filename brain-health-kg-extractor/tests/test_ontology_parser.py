"""Unit tests for ontology_parser.py."""

from __future__ import annotations

from pathlib import Path

import pytest

TBOX_PATH = Path(__file__).parent.parent / "ontology" / "brain_health_tbox.ttl"


@pytest.fixture(scope="module")
def parser():
    from src.ontology_parser import OntologyParser
    return OntologyParser(TBOX_PATH)


class TestSynonymIndex:
    def test_index_not_empty(self, parser):
        assert len(parser.synonym_index) > 0

    def test_alzheimers_exact_label(self, parser):
        uri = parser.lookup_disease("alzheimers disease")
        assert uri is not None
        assert "2092" in str(uri)

    def test_alzheimers_synonym(self, parser):
        uri = parser.lookup_disease("alzheimer's disease")
        assert uri is not None

    def test_alzheimers_abbreviation(self, parser):
        uri = parser.lookup_disease("ad")
        assert uri is not None

    def test_parkinsons(self, parser):
        uri = parser.lookup_disease("parkinson's disease")
        assert uri is not None
        assert "2098" in str(uri)

    def test_parkinsons_abbrev(self, parser):
        uri = parser.lookup_disease("pd")
        assert uri is not None

    def test_mci(self, parser):
        uri = parser.lookup_disease("mci")
        assert uri is not None
        assert "2061" in str(uri)

    def test_stroke(self, parser):
        uri = parser.lookup_disease("stroke")
        assert uri is not None

    def test_tbi(self, parser):
        uri = parser.lookup_disease("tbi")
        assert uri is not None

    def test_unknown_returns_none(self, parser):
        uri = parser.lookup_disease("completely unknown disease xyz")
        assert uri is None

    def test_case_insensitive(self, parser):
        lower = parser.lookup_disease("alzheimer's disease")
        upper = parser.lookup_disease("ALZHEIMER'S DISEASE")
        assert lower is not None
        assert upper is not None
        assert lower == upper


class TestRegionIndex:
    def test_index_not_empty(self, parser):
        assert len(parser.region_index) > 0

    def test_hippocampus(self, parser):
        uri = parser.lookup_region("hippocampus")
        assert uri is not None
        assert "Hippocampus" in str(uri)

    def test_hippocampal(self, parser):
        uri = parser.lookup_region("hippocampal")
        assert uri is not None

    def test_temporal_lobe(self, parser):
        uri = parser.lookup_region("temporal lobe")
        assert uri is not None

    def test_unknown_region_returns_none(self, parser):
        uri = parser.lookup_region("unknown_xyz_region")
        assert uri is None


class TestDomainRangeIndex:
    def test_index_not_empty(self, parser):
        assert len(parser.domain_range_index) > 0

    def test_has_brain_disease_property(self, parser):
        dr = parser.get_domain_range("hasBrainDisease")
        assert len(dr["domain"]) > 0
        assert len(dr["range"]) > 0

    def test_has_symptom_property(self, parser):
        dr = parser.get_domain_range("hasSymptom")
        assert len(dr["domain"]) > 0

    def test_test_score_data_property(self, parser):
        dr = parser.get_domain_range("testScore")
        assert len(dr["range"]) > 0

    def test_unknown_property_returns_empty_sets(self, parser):
        dr = parser.get_domain_range("nonExistentProperty")
        assert dr["domain"] == set()
        assert dr["range"] == set()
