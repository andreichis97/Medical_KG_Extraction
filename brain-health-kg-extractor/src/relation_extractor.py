"""Relation extractor: identifies semantic relations between extracted entities.

Uses Azure OpenAI structured outputs with post-extraction domain/range validation.
"""

from __future__ import annotations

import logging
from pathlib import Path

from openai import AzureOpenAI

from .models import (
    ExtractedEntity,
    ExtractedRelation,
    ProcessedDocument,
    RelationExtractionResult,
)
from .ontology_parser import OntologyParser

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM_PROMPT_PATH = (
    Path(__file__).parent.parent / "config" / "prompts" / "relation_extraction.txt"
)

# Maps predicate → (valid subject entity types, valid object entity types)
_DOMAIN_RANGE_RULES: dict[str, tuple[set[str], set[str]]] = {
    "hasBrainDisease": (
        {"Patient"},
        {"BrainDisease", "NeurodegenerativeDisease"},
    ),
    "testResults": (
        {"Patient"},
        {"CognitiveTest", "ImagingStudy"},
    ),
    "assessesRegion": (
        {"CognitiveTest", "ImagingStudy"},
        {"BrainRegion"},
    ),
    "measuresDomain": (
        {"CognitiveTest", "ImagingStudy"},
        {"CognitiveDomain"},
    ),
    "hasBiomarker": (
        set(),   # any subject
        {"Biomarker"},
    ),
    "performedBy": (
        {"CognitiveTest", "ImagingStudy"},
        {"Clinician", "Neurologist"},
    ),
    "hasSymptom": (
        {"Patient"},
        {"Symptom"},
    ),
    "hasAffectedRegion": (
        set(),   # Patient or BrainDisease/NeurodegenerativeDisease
        {"BrainRegion"},
    ),
    "usesEquipment": (
        {"ImagingStudy"},
        {"MRIScanner"},
    ),
}


def _load_system_prompt(path: Path | None = None) -> str:
    p = path or _DEFAULT_SYSTEM_PROMPT_PATH
    return p.read_text(encoding="utf-8")


def _entity_map(entities: list[ExtractedEntity]) -> dict[str, ExtractedEntity]:
    """Build a lookup dict from normalized_name (lowercased) → entity."""
    return {e.normalized_name.lower(): e for e in entities}


def _validate_relation(
    relation: ExtractedRelation,
    entity_map: dict[str, ExtractedEntity],
) -> tuple[bool, str]:
    """Return (is_valid, reason) for a candidate relation triple."""
    subj = entity_map.get(relation.subject_name.lower())
    obj = entity_map.get(relation.object_name.lower())

    if subj is None:
        return False, f"subject '{relation.subject_name}' not in entity list"
    if obj is None:
        return False, f"object '{relation.object_name}' not in entity list"

    rules = _DOMAIN_RANGE_RULES.get(relation.predicate)
    if rules is None:
        return False, f"unknown predicate '{relation.predicate}'"

    valid_domains, valid_ranges = rules
    if valid_domains and subj.entity_type not in valid_domains:
        return False, (
            f"domain_range_mismatch: subject type '{subj.entity_type}' "
            f"not valid for predicate '{relation.predicate}' "
            f"(expected one of {valid_domains})"
        )
    if valid_ranges and obj.entity_type not in valid_ranges:
        return False, (
            f"domain_range_mismatch: object type '{obj.entity_type}' "
            f"not valid for predicate '{relation.predicate}' "
            f"(expected one of {valid_ranges})"
        )
    return True, ""


class RelationExtractor:
    """Extract relations between entities using Azure OpenAI."""

    def __init__(
        self,
        client: AzureOpenAI,
        model: str,
        confidence_threshold: float = 0.4,
        system_prompt_path: Path | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.confidence_threshold = confidence_threshold
        self.system_prompt = _load_system_prompt(system_prompt_path)

    def extract(
        self,
        entities: list[ExtractedEntity],
        document: ProcessedDocument,
    ) -> tuple[list[ExtractedRelation], list[dict]]:
        """Extract valid relations from a document given its entities.

        Returns:
            (valid_relations, discarded_relations_for_gap_log)
        """
        if not entities:
            return [], []

        source_text = document.raw_text
        entity_context = self._build_entity_context(entities)
        emap = _entity_map(entities)

        raw_relations = self._call_llm(entity_context, source_text)

        valid: list[ExtractedRelation] = []
        discarded: list[dict] = []

        for rel in raw_relations:
            if rel.confidence < self.confidence_threshold:
                discarded.append({
                    "subject": rel.subject_name,
                    "predicate": rel.predicate,
                    "object": rel.object_name,
                    "reason": f"low_confidence ({rel.confidence:.2f} < {self.confidence_threshold})",
                })
                continue

            ok, reason = _validate_relation(rel, emap)
            if ok:
                valid.append(rel)
            else:
                discarded.append({
                    "subject": rel.subject_name,
                    "predicate": rel.predicate,
                    "object": rel.object_name,
                    "reason": reason,
                })

        logger.info(
            "Relations: %d extracted, %d valid, %d discarded",
            len(raw_relations),
            len(valid),
            len(discarded),
        )
        return valid, discarded

    def _build_entity_context(self, entities: list[ExtractedEntity]) -> str:
        lines = ["Extracted entities (normalized_name → entity_type):"]
        for e in entities:
            lines.append(f'  - "{e.normalized_name}" ({e.entity_type})')
        return "\n".join(lines)

    def _call_llm(
        self, entity_context: str, source_text: str
    ) -> list[ExtractedRelation]:
        user_message = (
            f"{entity_context}\n\n"
            f"--- SOURCE TEXT ---\n{source_text}"
        )
        try:
            response = self.client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_message},
                ],
                response_format=RelationExtractionResult,
                temperature=0.0,
            )
            result: RelationExtractionResult = response.choices[0].message.parsed
            if result is None:
                return []
            return result.relations
        except Exception as exc:
            logger.error("Relation extraction failed: %s", exc)
            return []
