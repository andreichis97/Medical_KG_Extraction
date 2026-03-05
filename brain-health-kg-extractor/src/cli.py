"""CLI entry point for the Brain Health KG Extractor.

Usage:
    python -m src.cli extract notes/patient_note.txt -o output/
    python -m src.cli extract notes/ -o output/ --batch
    python -m src.cli validate output/patient_note.ttl
    python -m src.cli config --show
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import click
import yaml

logger = logging.getLogger("brh")


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _load_config(config_path: str | None) -> dict:
    default = Path(__file__).parent.parent / "config" / "config.yaml"
    p = Path(config_path) if config_path else default
    with p.open() as f:
        return yaml.safe_load(f)


def _make_azure_client(cfg: dict):
    """Initialise an Azure OpenAI client from config + environment."""
    from openai import AzureOpenAI

    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    if not api_key:
        raise click.ClickException(
            "AZURE_OPENAI_API_KEY environment variable is not set."
        )
    return AzureOpenAI(
        api_key=api_key,
        azure_endpoint=cfg["azure_openai"]["endpoint"],
        api_version=cfg["azure_openai"]["api_version"],
    )


def _process_single_file(
    txt_path: Path,
    output_dir: Path,
    cfg: dict,
    client,
) -> None:
    """Run the full extraction pipeline for a single clinical note file."""
    from .entity_extractor import EntityExtractor
    from .entity_linker import EntityLinker
    from .gap_logger import GapLogger
    from .graph_builder import GraphBuilder
    from .models import ExtractedEntity
    from .ontology_parser import OntologyParser
    from .preprocessor import preprocess
    from .relation_extractor import RelationExtractor
    from .validator import validate

    click.echo(f"  Processing: {txt_path.name}")

    # --- Config knobs ---
    ext_cfg = cfg.get("extraction", {})
    out_cfg = cfg.get("output", {})
    ont_cfg = cfg.get("ontology", {})

    tbox_path = Path(ont_cfg.get("tbox_path", "ontology/brain_health_tbox.ttl"))
    shacl_path = Path(ont_cfg.get("shacl_path", "ontology/shacl_shapes.ttl"))
    extraction_model = cfg["azure_openai"]["extraction_model"]
    disambiguation_model = cfg["azure_openai"].get("disambiguation_model", extraction_model)

    # --- Pipeline ---
    # 1. Preprocess
    doc = preprocess(txt_path)
    click.echo(f"    Sections: {[s.name for s in doc.sections]}")

    # 2. Parse ontology
    onto = OntologyParser(tbox_path)

    # 3. Extract entities
    entity_extractor = EntityExtractor(
        client=client,
        model=extraction_model,
        max_chunk_tokens=ext_cfg.get("max_chunk_tokens", 800),
        chunk_overlap_tokens=ext_cfg.get("chunk_overlap_tokens", 200),
        confidence_threshold=ext_cfg.get("entity_confidence_threshold", 0.3),
    )
    entities = entity_extractor.extract(doc)
    click.echo(f"    Entities: {len(entities)}")

    # 4. Extract relations
    relation_extractor = RelationExtractor(
        client=client,
        model=extraction_model,
        confidence_threshold=ext_cfg.get("relation_confidence_threshold", 0.4),
    )
    relations, discarded_relations = relation_extractor.extract(entities, doc)
    click.echo(f"    Relations: {len(relations)} valid, {len(discarded_relations)} discarded")

    # 5. Link entities
    linker = EntityLinker(
        ontology_parser=onto,
        fuzzy_threshold=ext_cfg.get("fuzzy_match_threshold", 0.85),
        llm_client=client,
        llm_model=disambiguation_model,
    )
    linked_entities, minted_gaps = linker.link(entities)

    # 6. Build graph
    builder = GraphBuilder(
        include_provenance=out_cfg.get("include_provenance", True)
    )
    graph = builder.build(linked_entities, relations)

    # 7. Validate (advisory)
    stem = txt_path.stem
    ttl_path = output_dir / f"{stem}.ttl"
    builder.serialize(graph, ttl_path)
    click.echo(f"    Output: {ttl_path}")

    if shacl_path.exists():
        result = validate(graph, shacl_path, tbox_path if tbox_path.exists() else None)
        status = "CONFORMS" if result.conforms else f"NON-CONFORMANT ({len(result.violations)} violations)"
        click.echo(f"    Validation: {status}")
    else:
        result = None
        click.echo("    Validation: SHACL shapes file not found, skipped")

    # 8. Write gap report
    gap_logger = GapLogger()
    gap_logger.ingest_minted_uris(minted_gaps)
    gap_logger.ingest_discarded_relations(discarded_relations)
    for e in entities:
        if e.confidence < ext_cfg.get("entity_confidence_threshold", 0.3) + 0.1:
            gap_logger.add_low_confidence(e.text_span, e.entity_type, e.confidence)

    if out_cfg.get("include_gaps", True):
        gap_path = output_dir / f"{stem}_gaps.json"
        gap_logger.write(gap_path)

    # 9. Write summary report
    report_path = output_dir / f"{stem}_report.txt"
    _write_report(report_path, doc, entities, relations, linked_entities, result, gap_logger)
    click.echo(f"    Report: {report_path}")


def _write_report(
    report_path: Path,
    doc,
    entities,
    relations,
    linked_entities,
    validation_result,
    gap_logger,
) -> None:
    from .models import LinkedEntity

    lines = [
        "=" * 60,
        "BRAIN HEALTH KG EXTRACTION REPORT",
        "=" * 60,
        f"File: {doc.filename}",
        f"Sections detected: {[s.name for s in doc.sections]}",
        "",
        "--- ENTITY EXTRACTION ---",
        f"Total entities extracted: {len(entities)}",
    ]

    type_counts: dict[str, int] = {}
    for e in entities:
        type_counts[e.entity_type] = type_counts.get(e.entity_type, 0) + 1
    for etype, count in sorted(type_counts.items()):
        lines.append(f"  {etype}: {count}")

    lines += [
        "",
        "--- RELATION EXTRACTION ---",
        f"Valid relations: {len(relations)}",
    ]
    for r in relations:
        lines.append(f"  ({r.subject_name}) --[{r.predicate}]--> ({r.object_name})")

    lines += [
        "",
        "--- ENTITY LINKING ---",
        f"Total linked entities: {len(linked_entities)}",
    ]
    method_counts: dict[str, int] = {}
    for le in linked_entities:
        method_counts[le.link_method] = method_counts.get(le.link_method, 0) + 1
    for method, count in sorted(method_counts.items()):
        lines.append(f"  {method}: {count}")

    lines += [
        "",
        "--- VALIDATION ---",
    ]
    if validation_result:
        lines.append(f"Conforms: {validation_result.conforms}")
        if validation_result.violations:
            for v in validation_result.violations:
                lines.append(f"  [{v.get('severity')}] {v.get('message')} @ {v.get('focus_node')}")
    else:
        lines.append("Not run (SHACL shapes not found)")

    lines += [
        "",
        "--- GAPS ---",
        gap_logger.summary(),
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

@click.group()
@click.option("--config", "-c", default=None, help="Path to config.yaml")
@click.option("--verbose", "-v", is_flag=True, default=False, help="Enable debug logging")
@click.pass_context
def cli(ctx: click.Context, config: str | None, verbose: bool) -> None:
    """Brain Health Knowledge Graph Extractor."""
    _setup_logging(verbose)
    ctx.ensure_object(dict)
    ctx.obj["config"] = _load_config(config)


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--output", "-o", default=None, help="Output directory")
@click.option("--batch", is_flag=True, default=False, help="Process all .txt files in directory")
@click.pass_context
def extract(ctx: click.Context, input_path: str, output: str | None, batch: bool) -> None:
    """Extract a knowledge graph from clinical note(s)."""
    cfg = ctx.obj["config"]
    client = _make_azure_client(cfg)

    out_dir = Path(output) if output else Path(cfg["output"].get("default_dir", "output"))
    out_dir.mkdir(parents=True, exist_ok=True)

    inp = Path(input_path)

    if batch or inp.is_dir():
        txt_files = sorted(inp.glob("*.txt"))
        if not txt_files:
            click.echo(f"No .txt files found in {inp}", err=True)
            sys.exit(1)
        click.echo(f"Batch mode: {len(txt_files)} file(s) found in {inp}")
        for f in txt_files:
            try:
                _process_single_file(f, out_dir, cfg, client)
            except Exception as exc:
                click.echo(f"  ERROR processing {f.name}: {exc}", err=True)
                logger.exception("Batch processing error for %s", f)
    else:
        if not inp.suffix.lower() == ".txt":
            click.echo(f"Expected a .txt file, got: {inp}", err=True)
            sys.exit(1)
        _process_single_file(inp, out_dir, cfg, client)

    click.echo("Done.")


@cli.command()
@click.argument("ttl_path", type=click.Path(exists=True))
@click.option("--shapes", default=None, help="Path to SHACL shapes .ttl file")
@click.option("--ontology", default=None, help="Path to TBox ontology .ttl file")
@click.pass_context
def validate(ctx: click.Context, ttl_path: str, shapes: str | None, ontology: str | None) -> None:
    """Validate an existing .ttl file against SHACL shapes."""
    from rdflib import Graph

    from .validator import validate as run_validate

    cfg = ctx.obj["config"]
    ont_cfg = cfg.get("ontology", {})

    shacl_path = Path(shapes) if shapes else Path(ont_cfg.get("shacl_path", "ontology/shacl_shapes.ttl"))
    tbox_path = Path(ontology) if ontology else Path(ont_cfg.get("tbox_path", "ontology/brain_health_tbox.ttl"))

    g = Graph()
    g.parse(ttl_path, format="turtle")
    click.echo(f"Loaded graph: {len(g)} triples from {ttl_path}")

    result = run_validate(g, shacl_path, tbox_path if tbox_path.exists() else None)

    if result.conforms:
        click.echo("Validation result: CONFORMS")
    else:
        click.echo(f"Validation result: NON-CONFORMANT ({len(result.violations)} violations)")
        for v in result.violations:
            click.echo(f"  [{v.get('severity')}] {v.get('message')} @ {v.get('focus_node')}")

    click.echo("\n--- Full Report ---")
    click.echo(result.report_text)


@cli.command("config")
@click.option("--show", is_flag=True, default=False, help="Print current configuration")
@click.pass_context
def show_config(ctx: click.Context, show: bool) -> None:
    """Show or manage configuration."""
    if show:
        cfg = ctx.obj["config"]
        import json
        click.echo(json.dumps(cfg, indent=2))
    else:
        click.echo("Use --show to display the current configuration.")


if __name__ == "__main__":
    cli()
