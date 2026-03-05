"""Pydantic schemas for the Brain Health KG Extractor pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field
from rdflib import URIRef


# ---------------------------------------------------------------------------
# Preprocessor models
# ---------------------------------------------------------------------------

@dataclass
class Section:
    """A detected section of a clinical note."""
    name: str
    sentences: list[str]


@dataclass
class ProcessedDocument:
    """Result of preprocessing a clinical note file."""
    filename: str
    sections: list[Section]
    raw_text: str


# ---------------------------------------------------------------------------
# Entity extraction models
# ---------------------------------------------------------------------------

class EntityAttributes(BaseModel):
    """Optional attributes attached to an extracted entity."""
    age: int | None = None
    score: float | None = None
    normal_range_min: float | None = None
    normal_range_max: float | None = None
    date: str | None = None           # ISO 8601
    modality: str | None = None
    snr: float | None = None
    findings: list[str] = Field(default_factory=list)


EntityType = Literal[
    "Patient",
    "BrainDisease",
    "BrainRegion",
    "CognitiveTest",
    "ImagingStudy",
    "Symptom",
    "Biomarker",
    "CognitiveDomain",
    "Treatment",
    "Pharmacotherapy",
    "Clinician",
    "Neurologist",
    "ClinicalFinding",
    "RiskLevel",
    "DiagnosticAssessment",
    "MRIScanner",
    "NeurodegenerativeDisease",
]


class ExtractedEntity(BaseModel):
    """A single entity extracted from the clinical note text."""
    text_span: str
    entity_type: EntityType
    normalized_name: str
    attributes: EntityAttributes = Field(default_factory=EntityAttributes)
    confidence: float = Field(ge=0.0, le=1.0)


class EntityExtractionResult(BaseModel):
    """Result of an entity extraction call."""
    entities: list[ExtractedEntity]


# ---------------------------------------------------------------------------
# Relation extraction models
# ---------------------------------------------------------------------------

PredicateType = Literal[
    "hasBrainDisease",
    "testResults",
    "assessesRegion",
    "measuresDomain",
    "hasBiomarker",
    "performedBy",
    "hasSymptom",
    "hasAffectedRegion",
    "usesEquipment",
]


class ExtractedRelation(BaseModel):
    """A single relation triple extracted from the clinical note text."""
    subject_name: str       # matches an entity's normalized_name
    predicate: PredicateType
    object_name: str        # matches an entity's normalized_name
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str           # short text snippet supporting the relation


class RelationExtractionResult(BaseModel):
    """Result of a relation extraction call."""
    relations: list[ExtractedRelation]


# ---------------------------------------------------------------------------
# Entity linking models
# ---------------------------------------------------------------------------

@dataclass
class LinkedEntity:
    """An extracted entity paired with its assigned URI."""
    entity: ExtractedEntity
    uri: URIRef
    link_method: str        # "exact", "fuzzy", "llm", "minted"
    link_confidence: float


# ---------------------------------------------------------------------------
# Gap logger models (plain dicts for JSON serialisation)
# ---------------------------------------------------------------------------

@dataclass
class GapReport:
    """Container for all gap data produced during a pipeline run."""
    minted_uris: list[dict] = field(default_factory=list)
    low_confidence_extractions: list[dict] = field(default_factory=list)
    discarded_relations: list[dict] = field(default_factory=list)
