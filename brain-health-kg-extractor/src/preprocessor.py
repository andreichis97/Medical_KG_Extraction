"""Preprocessor: read a clinical note .txt file and produce a ProcessedDocument.

Steps:
1. Detect encoding (chardet) and normalise to UTF-8.
2. Detect clinical sections via regex (HISTORY, EXAMINATION, IMAGING, etc.).
3. Segment sentences using scispaCy en_core_sci_lg.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import chardet

from .models import ProcessedDocument, Section

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Section heading patterns
# ---------------------------------------------------------------------------
_SECTION_HEADING_RE = re.compile(
    r"^\s*("
    r"HISTORY|CHIEF\s+COMPLAINT|HPI|PAST\s+(?:MEDICAL\s+)?HISTORY|"
    r"EXAMINATION|PHYSICAL\s+EXAMINATION|NEUROLOGICAL\s+EXAMINATION|"
    r"IMAGING|RADIOLOGY|MRI|CT\s+SCAN|"
    r"ASSESSMENT|IMPRESSION|DIAGNOSIS|DIAGNOS(?:ES|IS)|"
    r"PLAN|TREATMENT|MANAGEMENT|RECOMMENDATIONS|"
    r"MEDICATIONS|CURRENT\s+MEDICATIONS|"
    r"COGNITIVE\s+TESTING|NEUROPSYCHOLOGICAL\s+TESTING|"
    r"LABORATORY|LABS|LAB\s+RESULTS|"
    r"SOCIAL\s+HISTORY|FAMILY\s+HISTORY|"
    r"REVIEW\s+OF\s+SYSTEMS|ROS|"
    r"FUNCTIONAL\s+STATUS|DISCHARGE\s+SUMMARY"
    r")\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def _load_spacy():
    """Lazily load scispaCy model; fall back to blank spaCy if unavailable."""
    try:
        import spacy
        nlp = spacy.load("en_core_sci_lg")
        logger.debug("Loaded en_core_sci_lg")
        return nlp
    except Exception:
        try:
            import spacy
            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
            logger.warning(
                "en_core_sci_lg not found, using blank English model with sentencizer"
            )
            return nlp
        except Exception as exc:
            raise RuntimeError(
                "Neither en_core_sci_lg nor spacy is available. "
                "Install scispacy: pip install scispacy && "
                "pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/"
                "releases/v0.5.4/en_core_sci_lg-0.5.4.tar.gz"
            ) from exc


_NLP = None  # module-level singleton


def _get_nlp():
    global _NLP
    if _NLP is None:
        _NLP = _load_spacy()
    return _NLP


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess(filepath: str | Path) -> ProcessedDocument:
    """Read and preprocess a clinical note.

    Args:
        filepath: Path to the .txt clinical note file.

    Returns:
        ProcessedDocument with sections and sentences.
    """
    filepath = Path(filepath)
    raw_bytes = filepath.read_bytes()

    # 1. Detect encoding
    detected = chardet.detect(raw_bytes)
    encoding = detected.get("encoding") or "utf-8"
    logger.debug("Detected encoding: %s (confidence %.2f)", encoding, detected.get("confidence", 0))

    raw_text = raw_bytes.decode(encoding, errors="replace")

    # 2. Detect sections
    sections = _split_into_sections(raw_text)

    # 3. Sentence-segment each section
    nlp = _get_nlp()
    processed_sections: list[Section] = []
    for name, text in sections:
        sentences = _segment_sentences(text.strip(), nlp)
        if sentences:
            processed_sections.append(Section(name=name, sentences=sentences))

    return ProcessedDocument(
        filename=filepath.name,
        sections=processed_sections,
        raw_text=raw_text,
    )


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split the raw text into (section_name, section_text) pairs."""
    lines = text.splitlines(keepends=True)
    sections: list[tuple[str, str]] = []
    current_name = "body"
    current_lines: list[str] = []

    for line in lines:
        m = _SECTION_HEADING_RE.match(line)
        if m:
            # Flush the previous section
            if current_lines:
                sections.append((current_name, "".join(current_lines)))
            current_name = _normalise_section_name(m.group(1))
            current_lines = []
        else:
            current_lines.append(line)

    # Flush the last section
    if current_lines:
        sections.append((current_name, "".join(current_lines)))

    # If no headings found at all, return single "body" section
    if not sections:
        sections = [("body", text)]

    return sections


def _normalise_section_name(raw: str) -> str:
    """Normalise a detected heading to a canonical section name."""
    upper = raw.upper().strip()
    mapping = {
        "HISTORY": "History",
        "CHIEF COMPLAINT": "History",
        "HPI": "History",
        "PAST MEDICAL HISTORY": "History",
        "PAST HISTORY": "History",
        "EXAMINATION": "Examination",
        "PHYSICAL EXAMINATION": "Examination",
        "NEUROLOGICAL EXAMINATION": "Examination",
        "IMAGING": "Imaging",
        "RADIOLOGY": "Imaging",
        "MRI": "Imaging",
        "CT SCAN": "Imaging",
        "ASSESSMENT": "Assessment",
        "IMPRESSION": "Assessment",
        "DIAGNOSIS": "Assessment",
        "DIAGNOSES": "Assessment",
        "PLAN": "Plan",
        "TREATMENT": "Plan",
        "MANAGEMENT": "Plan",
        "RECOMMENDATIONS": "Plan",
        "MEDICATIONS": "Plan",
        "CURRENT MEDICATIONS": "Plan",
        "COGNITIVE TESTING": "CognitiveTesting",
        "NEUROPSYCHOLOGICAL TESTING": "CognitiveTesting",
        "LABORATORY": "Laboratory",
        "LABS": "Laboratory",
        "LAB RESULTS": "Laboratory",
        "SOCIAL HISTORY": "History",
        "FAMILY HISTORY": "History",
        "REVIEW OF SYSTEMS": "Examination",
        "ROS": "Examination",
        "FUNCTIONAL STATUS": "Examination",
        "DISCHARGE SUMMARY": "Assessment",
    }
    # Normalise whitespace for key lookup
    key = re.sub(r"\s+", " ", upper)
    return mapping.get(key, raw.title())


def _segment_sentences(text: str, nlp) -> list[str]:
    """Segment *text* into sentences using the loaded spaCy/scispaCy model."""
    if not text.strip():
        return []
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
