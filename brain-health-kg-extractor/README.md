# Brain Health KG Extractor

A Python CLI tool that extracts brain health knowledge graphs from clinical notes, producing RDF Turtle files conforming to the `brh:` ontology.

## Architecture

```
clinical_note.txt
     │
     ▼
┌─────────────────────┐
│  1. Preprocessor    │  Encoding detection, section detection, sentence segmentation
└────────┬────────────┘
         │  ProcessedDocument
         ▼
┌─────────────────────┐
│  2. Entity          │  Azure OpenAI GPT-4o + Pydantic structured outputs
│     Extractor       │
└────────┬────────────┘
         │  list[ExtractedEntity]
         ▼
┌─────────────────────┐
│  3. Relation        │  Azure OpenAI + domain/range validation
│     Extractor       │
└────────┬────────────┘
         │  list[ExtractedRelation]
         ▼
┌─────────────────────┐
│  4. Entity Linker   │  Exact → Fuzzy → LLM → Mint (three-tier)
└────────┬────────────┘
         │  list[LinkedEntity]
         ▼
┌─────────────────────┐
│  5. Graph Builder   │  RDFLib: URIs, types, properties, literals
└────────┬────────────┘
         │  RDFLib Graph
         ▼
┌─────────────────────┐
│  6. Validator       │  pySHACL (advisory — never blocks output)
└────────┬────────────┘
         │
         ▼
    output.ttl + _gaps.json + _report.txt
```

## Requirements

- Python 3.11+
- Azure OpenAI subscription with GPT-4o deployment

### Install dependencies

```bash
pip install -r requirements.txt

# scispaCy model (required for sentence segmentation)
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_lg-0.5.4.tar.gz
```

## Configuration

Copy and edit `config/config.yaml`:

```yaml
azure_openai:
  endpoint: "https://<your-resource>.openai.azure.com/"
  api_version: "2024-12-01-preview"
  extraction_model: "gpt-4o"
  disambiguation_model: "gpt-4o-mini"
```

Set the API key as an environment variable:

```bash
export AZURE_OPENAI_API_KEY="your-api-key-here"
```

## Usage

```bash
# Extract from a single clinical note
python -m src.cli extract notes/patient_note.txt -o output/

# Batch process a directory of .txt files
python -m src.cli extract notes/ -o output/ --batch

# Validate an existing .ttl file
python -m src.cli validate output/patient_note.ttl

# Show current configuration
python -m src.cli config --show

# Enable verbose/debug logging
python -m src.cli -v extract notes/patient_note.txt
```

### Output files (per input note)

| File | Description |
|---|---|
| `<stem>.ttl` | Extracted knowledge graph in Turtle format |
| `<stem>_gaps.json` | Minted URIs, low-confidence extractions, discarded relations |
| `<stem>_report.txt` | Human-readable extraction summary and validation results |

## Project Structure

```
brain-health-kg-extractor/
├── config/
│   ├── config.yaml              # Azure OpenAI endpoints, thresholds
│   └── prompts/
│       ├── entity_extraction.txt
│       └── relation_extraction.txt
├── ontology/
│   ├── brain_health_tbox.ttl    # Brain health ontology (TBox only)
│   └── shacl_shapes.ttl         # SHACL validation shapes
├── src/
│   ├── cli.py                   # CLI entry point (click)
│   ├── preprocessor.py          # Encoding, section detection, sentence segmentation
│   ├── entity_extractor.py      # Azure OpenAI entity extraction
│   ├── relation_extractor.py    # Azure OpenAI relation extraction
│   ├── entity_linker.py         # Three-tier entity linking + URI minting
│   ├── graph_builder.py         # RDFLib graph assembly and serialization
│   ├── validator.py             # pySHACL validation
│   ├── ontology_parser.py       # TBox parser: synonym + domain/range indices
│   ├── gap_logger.py            # Gap report writer
│   └── models.py                # Pydantic schemas
├── tests/
│   ├── sample_notes/            # 5 sample clinical notes
│   ├── gold_standard/           # Expected .ttl outputs
│   ├── test_ontology_parser.py
│   ├── test_preprocessor.py
│   ├── test_entity_linker.py
│   ├── test_graph_builder.py
│   └── test_end_to_end.py
└── output/                      # Default output directory
```

## Running Tests

```bash
# Run all tests (no Azure API calls needed — LLM is mocked)
pytest tests/ -v

# Run a specific test module
pytest tests/test_ontology_parser.py -v
pytest tests/test_entity_linker.py -v
```

## Ontology

The extractor targets the `brh:` (Brain Health) ontology, which extends NIF/BIRNLEX classes:

- **Diseases**: `BIRNLEX:2092` (Alzheimer's), `BIRNLEX:2098` (Parkinson's), `BIRNLEX:2061` (MCI), `NLX:143898` (TBI), `BIRNLEX:12783` (Stroke)
- **Tests**: `brh:CognitiveTest`, `brh:ImagingStudy`
- **Properties**: `brh:hasBrainDisease`, `brh:testResults`, `brh:assessesRegion`, `brh:hasSymptom`, etc.

## Entity Linking Strategy

1. **Exact match** — Lowercase lookup in synonym index built from TBox `rdfs:label`, `skos:prefLabel`, `NIFRID:synonym`, `NIFRID:abbrev`
2. **Fuzzy match** — Jaro-Winkler similarity ≥ 0.85 against all synonym keys
3. **LLM disambiguation** — For ambiguous abbreviations (0.70–0.85 similarity range)
4. **URI minting** — Deterministic slug-based fallback; flagged in `_gaps.json`

## Key Design Decisions

- **SHACL validation is advisory** — the `.ttl` is always written; violations are logged
- **Domain/range post-validation** on relations — hard filter catches LLM hallucinations
- **Deterministic URI minting** — same entity always gets the same URI across runs
- **Ontology-driven synonym index** — parsing the TBox at startup, no hardcoded synonyms
