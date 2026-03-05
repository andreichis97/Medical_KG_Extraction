"""Gap logger: collects and serialises the gap report alongside each .ttl output."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .models import GapReport

logger = logging.getLogger(__name__)


class GapLogger:
    """Accumulate pipeline gaps and write them to a _gaps.json file."""

    def __init__(self) -> None:
        self.report = GapReport()

    def add_minted_uri(self, uri: str, text_span: str, entity_type: str) -> None:
        self.report.minted_uris.append({
            "uri": uri,
            "text_span": text_span,
            "entity_type": entity_type,
            "link_method": "minted",
        })

    def add_low_confidence(self, text_span: str, entity_type: str, confidence: float) -> None:
        self.report.low_confidence_extractions.append({
            "text_span": text_span,
            "entity_type": entity_type,
            "confidence": round(confidence, 4),
        })

    def add_discarded_relation(
        self, subject: str, predicate: str, object_: str, reason: str
    ) -> None:
        self.report.discarded_relations.append({
            "subject": subject,
            "predicate": predicate,
            "object": object_,
            "reason": reason,
        })

    def ingest_minted_uris(self, minted: list[dict]) -> None:
        """Bulk-add minted URI records from the entity linker."""
        self.report.minted_uris.extend(minted)

    def ingest_discarded_relations(self, discarded: list[dict]) -> None:
        """Bulk-add discarded relation records from the relation extractor."""
        self.report.discarded_relations.extend(discarded)

    def write(self, output_path: Path) -> None:
        """Write the gap report to *output_path* as JSON."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "minted_uris": self.report.minted_uris,
            "low_confidence_extractions": self.report.low_confidence_extractions,
            "discarded_relations": self.report.discarded_relations,
        }
        output_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info(
            "Gap report written to %s (%d minted, %d low-conf, %d discarded)",
            output_path,
            len(self.report.minted_uris),
            len(self.report.low_confidence_extractions),
            len(self.report.discarded_relations),
        )

    def summary(self) -> str:
        return (
            f"Gaps: {len(self.report.minted_uris)} minted URIs, "
            f"{len(self.report.low_confidence_extractions)} low-confidence, "
            f"{len(self.report.discarded_relations)} discarded relations"
        )
