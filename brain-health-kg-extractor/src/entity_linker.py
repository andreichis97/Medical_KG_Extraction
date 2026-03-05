"""Entity linker: assigns URIs to extracted entities via three-tier strategy.

Tier 1 — Exact match: lowercase lookup in synonym index (disease) or region index.
Tier 2 — Fuzzy match: Jaro-Winkler similarity ≥ threshold.
Tier 3 — LLM disambiguation: for ambiguous abbreviations or near-matches.
Minting  — Deterministic slug-based URI for any unmatched entity.

All minted URIs are flagged for the gap log.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from openai import AzureOpenAI
from rapidfuzz.distance import JaroWinkler
from rdflib import Namespace, URIRef

from .models import ExtractedEntity, LinkedEntity
from .ontology_parser import OntologyParser

logger = logging.getLogger(__name__)

BRH = Namespace("http://example.org/brain-health#")

# Entity types that should be looked up in the disease synonym index
_DISEASE_TYPES = {"BrainDisease", "NeurodegenerativeDisease"}

# Entity types that should be looked up in the region index
_REGION_TYPES = {"BrainRegion"}

# URI prefix map: entity_type → slug prefix
_PREFIX_MAP: dict[str, str] = {
    "Patient": "patient",
    "BrainDisease": "disease",
    "NeurodegenerativeDisease": "disease",
    "BrainRegion": "region",
    "CognitiveTest": "cogtest",
    "ImagingStudy": "imaging",
    "Symptom": "symptom",
    "Biomarker": "biomarker",
    "CognitiveDomain": "domain",
    "Treatment": "treatment",
    "Pharmacotherapy": "pharma",
    "Clinician": "clinician",
    "Neurologist": "clinician",
    "ClinicalFinding": "finding",
    "RiskLevel": "risk",
    "DiagnosticAssessment": "assessment",
    "MRIScanner": "scanner",
}

# Fixed URIs for risk levels
_RISK_LEVEL_MAP: dict[str, URIRef] = {
    "low": BRH.risk_low,
    "low risk": BRH.risk_low,
    "moderate": BRH.risk_moderate,
    "moderate risk": BRH.risk_moderate,
    "high": BRH.risk_high,
    "high risk": BRH.risk_high,
}

# Fixed URIs for cognitive domains
_DOMAIN_MAP: dict[str, URIRef] = {
    "memory": BRH.domain_memory,
    "episodic memory": BRH.domain_memory,
    "working memory": BRH.domain_memory,
    "attention": BRH.domain_attention,
    "sustained attention": BRH.domain_attention,
    "executive function": BRH.domain_executive_function,
    "executive": BRH.domain_executive_function,
    "language": BRH.domain_language,
    "verbal fluency": BRH.domain_language,
    "visuospatial": BRH.domain_visuospatial,
    "visuo-spatial": BRH.domain_visuospatial,
    "spatial": BRH.domain_visuospatial,
    "processing speed": BRH.domain_processing_speed,
}


def mint_uri(entity_type: str, normalized_name: str) -> URIRef:
    """Create a deterministic slug-based URI for an unmatched entity."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", normalized_name.lower()).strip("_")
    prefix = _PREFIX_MAP.get(entity_type, "entity")
    return BRH[f"{prefix}_{slug}"]


class EntityLinker:
    """Link extracted entities to ontology URIs via three-tier strategy."""

    def __init__(
        self,
        ontology_parser: OntologyParser,
        fuzzy_threshold: float = 0.85,
        llm_client: AzureOpenAI | None = None,
        llm_model: str | None = None,
    ) -> None:
        self.onto = ontology_parser
        self.fuzzy_threshold = fuzzy_threshold
        self.llm_client = llm_client
        self.llm_model = llm_model

        # Pre-flatten synonym keys for fuzzy matching
        self._disease_keys = list(self.onto.synonym_index.keys())
        self._region_keys = list(self.onto.region_index.keys())

    def link(
        self, entities: list[ExtractedEntity]
    ) -> tuple[list[LinkedEntity], list[dict]]:
        """Assign URIs to all entities.

        Returns:
            (linked_entities, minted_uris_for_gap_log)
        """
        linked: list[LinkedEntity] = []
        minted_gaps: list[dict] = []

        for entity in entities:
            le = self._link_entity(entity)
            linked.append(le)
            if le.link_method == "minted":
                minted_gaps.append({
                    "uri": str(le.uri),
                    "text_span": entity.text_span,
                    "entity_type": entity.entity_type,
                    "link_method": "minted",
                })

        return linked, minted_gaps

    def _link_entity(self, entity: ExtractedEntity) -> LinkedEntity:
        """Apply the three-tier strategy for a single entity."""
        name = entity.normalized_name

        # --- Fixed-vocabulary lookups ---
        if entity.entity_type == "RiskLevel":
            uri = _RISK_LEVEL_MAP.get(name.lower())
            if uri:
                return LinkedEntity(entity=entity, uri=uri, link_method="exact", link_confidence=1.0)

        if entity.entity_type == "CognitiveDomain":
            uri = _DOMAIN_MAP.get(name.lower())
            if uri:
                return LinkedEntity(entity=entity, uri=uri, link_method="exact", link_confidence=1.0)

        # --- Tier 1: exact synonym match ---
        if entity.entity_type in _DISEASE_TYPES:
            uri = self.onto.lookup_disease(name)
            if uri:
                return LinkedEntity(entity=entity, uri=uri, link_method="exact", link_confidence=1.0)

        if entity.entity_type in _REGION_TYPES:
            uri = self.onto.lookup_region(name)
            if uri:
                return LinkedEntity(entity=entity, uri=uri, link_method="exact", link_confidence=1.0)

        # --- Tier 2: fuzzy match ---
        if entity.entity_type in _DISEASE_TYPES:
            best_key, score = self._best_fuzzy(name, self._disease_keys)
            if score >= self.fuzzy_threshold:
                uri = self.onto.synonym_index[best_key]
                return LinkedEntity(entity=entity, uri=uri, link_method="fuzzy", link_confidence=score)

            # Tier 3: LLM disambiguation for ambiguous abbreviations
            if score >= 0.70 and self.llm_client and self.llm_model:
                uri = self._llm_disambiguate(entity, self.onto.synonym_index, best_key)
                if uri:
                    return LinkedEntity(entity=entity, uri=uri, link_method="llm", link_confidence=0.75)

        if entity.entity_type in _REGION_TYPES:
            best_key, score = self._best_fuzzy(name, self._region_keys)
            if score >= self.fuzzy_threshold:
                uri = self.onto.region_index[best_key]
                return LinkedEntity(entity=entity, uri=uri, link_method="fuzzy", link_confidence=score)

        # --- Minting fallback ---
        uri = mint_uri(entity.entity_type, name)
        return LinkedEntity(entity=entity, uri=uri, link_method="minted", link_confidence=0.0)

    def _best_fuzzy(self, name: str, keys: list[str]) -> tuple[str, float]:
        """Return (best_matching_key, jaro_winkler_score)."""
        if not keys:
            return "", 0.0
        name_lower = name.lower()
        best_key = keys[0]
        best_score = 0.0
        for key in keys:
            score = JaroWinkler.normalized_similarity(name_lower, key)
            if score > best_score:
                best_score = score
                best_key = key
        return best_key, best_score

    def _llm_disambiguate(
        self,
        entity: ExtractedEntity,
        candidate_index: dict[str, URIRef],
        best_key: str,
    ) -> URIRef | None:
        """Ask the LLM to pick the correct candidate for an ambiguous entity."""
        candidates = {k: str(v) for k, v in list(candidate_index.items())[:20]}
        prompt = (
            f"In a clinical neurology note, the text '{entity.text_span}' "
            f"(normalized: '{entity.normalized_name}') appears. "
            f"From these candidates: {candidates}, which one best matches? "
            "Reply with the exact key string only, or 'none' if no match."
        )
        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=50,
            )
            answer = response.choices[0].message.content.strip().lower()
            if answer in candidate_index:
                return candidate_index[answer]
        except Exception as exc:
            logger.warning("LLM disambiguation failed: %s", exc)
        return None
