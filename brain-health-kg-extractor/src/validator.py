"""Validator: runs pySHACL against the generated RDF graph.

Validation is advisory — non-conformance does NOT block output.
Violations are returned for logging/reporting.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from rdflib import Graph

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of a SHACL validation run."""
    conforms: bool
    violations: list[dict] = field(default_factory=list)
    report_text: str = ""


def validate(
    data_graph: Graph,
    shacl_path: str | Path,
    ont_path: str | Path | None = None,
) -> ValidationResult:
    """Validate *data_graph* against the SHACL shapes at *shacl_path*.

    Args:
        data_graph: The RDFLib graph to validate.
        shacl_path: Path to the SHACL shapes .ttl file.
        ont_path: Optional path to the TBox ontology for additional inference.

    Returns:
        ValidationResult with conformance flag and list of violations.
    """
    try:
        import pyshacl
    except ImportError as exc:
        raise ImportError(
            "pyshacl is required for validation. Install it: pip install pyshacl"
        ) from exc

    shacl_graph = Graph()
    shacl_graph.parse(str(shacl_path), format="turtle")

    ont_graph: Graph | None = None
    if ont_path:
        ont_graph = Graph()
        ont_graph.parse(str(ont_path), format="turtle")

    try:
        conforms, results_graph, results_text = pyshacl.validate(
            data_graph=data_graph,
            shacl_graph=shacl_graph,
            ont_graph=ont_graph,
            inference="rdfs",
            abort_on_first=False,
            allow_infos=True,
            allow_warnings=True,
        )
    except Exception as exc:
        logger.error("pySHACL validation raised an exception: %s", exc)
        return ValidationResult(conforms=False, report_text=str(exc))

    violations = _parse_violations(results_graph)

    if conforms:
        logger.info("SHACL validation: CONFORMS")
    else:
        logger.warning("SHACL validation: %d violation(s)", len(violations))
        for v in violations:
            logger.warning("  [%s] %s", v.get("severity", "?"), v.get("message", "?"))

    return ValidationResult(
        conforms=conforms,
        violations=violations,
        report_text=results_text,
    )


def _parse_violations(results_graph: Graph) -> list[dict]:
    """Extract violation details from the SHACL results graph."""
    from rdflib.namespace import SH

    violations: list[dict] = []
    for result in results_graph.subjects(
        predicate=results_graph.namespace_manager.namespace_for_term("type"),  # type: ignore[arg-type]
    ):
        pass  # handled below via SPARQL-style iteration

    # Use rdflib to iterate sh:ValidationResult nodes
    try:
        from rdflib import Namespace
        SH_NS = Namespace("http://www.w3.org/ns/shacl#")
        for result_node in results_graph.subjects(
            results_graph.namespace_manager.namespace_for_term,  # type: ignore[arg-type]
        ):
            pass
    except Exception:
        pass

    # Simpler: parse using rdflib's SH namespace bindings
    try:
        from rdflib.namespace import SH as SH2
        for result_node in results_graph.subjects(SH2.focusNode):
            v: dict = {}
            focus = results_graph.value(result_node, SH2.focusNode)
            message = results_graph.value(result_node, SH2.resultMessage)
            severity = results_graph.value(result_node, SH2.resultSeverity)
            path = results_graph.value(result_node, SH2.resultPath)

            v["focus_node"] = str(focus) if focus else None
            v["message"] = str(message) if message else None
            v["path"] = str(path) if path else None
            severity_str = str(severity) if severity else ""
            if "Violation" in severity_str:
                v["severity"] = "Violation"
            elif "Warning" in severity_str:
                v["severity"] = "Warning"
            elif "Info" in severity_str:
                v["severity"] = "Info"
            else:
                v["severity"] = severity_str
            violations.append(v)
    except Exception as exc:
        logger.warning("Could not parse SHACL violations in detail: %s", exc)

    return violations
