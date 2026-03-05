"""Unit tests for preprocessor.py."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest


SAMPLE_NOTE = """\
HISTORY:
Mr. John Smith, a 72-year-old male, presented with memory loss.

EXAMINATION:
Neurological exam performed by Dr. Jones was unremarkable.

ASSESSMENT:
Probable Alzheimer's disease.
"""

HEADINGLESS_NOTE = """\
The patient is a 65-year-old woman with a history of stroke.
She presents with right hemiparesis and difficulty speaking.
MRI brain showed left MCA territory infarction.
"""


@pytest.fixture
def tmp_note(tmp_path):
    """Write SAMPLE_NOTE to a temp file and return the path."""
    p = tmp_path / "test_note.txt"
    p.write_text(SAMPLE_NOTE, encoding="utf-8")
    return p


@pytest.fixture
def tmp_headingless(tmp_path):
    p = tmp_path / "headingless.txt"
    p.write_text(HEADINGLESS_NOTE, encoding="utf-8")
    return p


class TestPreprocessor:
    def test_returns_processed_document(self, tmp_note):
        from src.preprocessor import preprocess
        doc = preprocess(tmp_note)
        from src.models import ProcessedDocument
        assert isinstance(doc, ProcessedDocument)

    def test_filename_set(self, tmp_note):
        from src.preprocessor import preprocess
        doc = preprocess(tmp_note)
        assert doc.filename == "test_note.txt"

    def test_raw_text_preserved(self, tmp_note):
        from src.preprocessor import preprocess
        doc = preprocess(tmp_note)
        assert "John Smith" in doc.raw_text

    def test_sections_detected(self, tmp_note):
        from src.preprocessor import preprocess
        doc = preprocess(tmp_note)
        section_names = [s.name for s in doc.sections]
        assert "History" in section_names
        assert "Examination" in section_names
        assert "Assessment" in section_names

    def test_sentences_populated(self, tmp_note):
        from src.preprocessor import preprocess
        doc = preprocess(tmp_note)
        for section in doc.sections:
            assert len(section.sentences) > 0

    def test_headingless_note_becomes_body(self, tmp_headingless):
        from src.preprocessor import preprocess
        doc = preprocess(tmp_headingless)
        section_names = [s.name for s in doc.sections]
        assert "body" in section_names

    def test_encoding_detection(self, tmp_path):
        from src.preprocessor import preprocess
        p = tmp_path / "latin.txt"
        p.write_bytes("Patient: caf\xe9 au lait spots noted.\n".encode("latin-1"))
        doc = preprocess(p)
        assert doc.filename == "latin.txt"
        assert len(doc.sections) > 0
