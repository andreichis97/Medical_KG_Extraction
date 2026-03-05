"""Entity extractor: uses Azure OpenAI structured outputs to extract entities.

Processing strategy:
- Process each section independently.
- Chunk sections longer than max_chunk_tokens with chunk_overlap_tokens overlap.
- Merge results across chunks: deduplicate by (entity_type, normalized_name),
  keep highest confidence.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from openai import AzureOpenAI

from .models import EntityExtractionResult, ExtractedEntity, ProcessedDocument

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM_PROMPT_PATH = Path(__file__).parent.parent / "config" / "prompts" / "entity_extraction.txt"


def _load_system_prompt(path: Path | None = None) -> str:
    p = path or _DEFAULT_SYSTEM_PROMPT_PATH
    return p.read_text(encoding="utf-8")


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token for English clinical text."""
    return max(1, len(text) // 4)


def _chunk_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split *text* into overlapping chunks of at most *max_tokens* tokens."""
    max_chars = max_tokens * 4
    overlap_chars = overlap_tokens * 4
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap_chars

    return chunks


def _merge_entities(all_entities: list[ExtractedEntity]) -> list[ExtractedEntity]:
    """Deduplicate by (entity_type, normalized_name), keeping highest confidence."""
    best: dict[tuple[str, str], ExtractedEntity] = {}
    for entity in all_entities:
        key = (entity.entity_type, entity.normalized_name.lower())
        existing = best.get(key)
        if existing is None or entity.confidence > existing.confidence:
            best[key] = entity
    return list(best.values())


class EntityExtractor:
    """Extract entities from a ProcessedDocument using Azure OpenAI."""

    def __init__(
        self,
        client: AzureOpenAI,
        model: str,
        max_chunk_tokens: int = 800,
        chunk_overlap_tokens: int = 200,
        confidence_threshold: float = 0.3,
        system_prompt_path: Path | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.max_chunk_tokens = max_chunk_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.confidence_threshold = confidence_threshold
        self.system_prompt = _load_system_prompt(system_prompt_path)

    def extract(self, document: ProcessedDocument) -> list[ExtractedEntity]:
        """Extract all entities from *document*."""
        all_entities: list[ExtractedEntity] = []

        for section in document.sections:
            section_text = " ".join(section.sentences)
            if not section_text.strip():
                continue

            chunks = _chunk_text(section_text, self.max_chunk_tokens, self.chunk_overlap_tokens)
            logger.debug(
                "Section '%s': %d chunks", section.name, len(chunks)
            )

            for i, chunk in enumerate(chunks):
                logger.debug("  Chunk %d/%d (%d chars)", i + 1, len(chunks), len(chunk))
                entities = self._extract_from_chunk(chunk, section.name)
                all_entities.extend(entities)

        merged = _merge_entities(all_entities)
        filtered = [e for e in merged if e.confidence >= self.confidence_threshold]
        logger.info(
            "Extracted %d entities (%d after merge+filter)", len(all_entities), len(filtered)
        )
        return filtered

    def _extract_from_chunk(self, text: str, section_name: str) -> list[ExtractedEntity]:
        """Call Azure OpenAI to extract entities from a single text chunk."""
        user_message = (
            f"[Section: {section_name}]\n\n{text}"
        )
        try:
            response = self.client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_message},
                ],
                response_format=EntityExtractionResult,
                temperature=0.0,
            )
            result: EntityExtractionResult = response.choices[0].message.parsed
            if result is None:
                logger.warning("Empty parse result for chunk in section '%s'", section_name)
                return []
            return result.entities
        except Exception as exc:
            logger.error("Entity extraction failed for section '%s': %s", section_name, exc)
            return []
