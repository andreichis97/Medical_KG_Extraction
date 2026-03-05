"""Ontology parser: reads the TBox and builds runtime lookup indices.

Outputs:
- SynonymIndex  : dict[str, URIRef]  — lowercase string → class URI
- DomainRangeIndex : dict[str, dict] — property local-name → {domain, range}
- RegionIndex   : dict[str, URIRef]  — lowercase label/synonym → region URI
"""

from __future__ import annotations

import logging
from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS, XSD

logger = logging.getLogger(__name__)

NIFRID = Namespace("http://uri.neuinfo.org/nif/nifstd/readable/")
BRH = Namespace("http://example.org/brain-health#")

# Properties whose string values are used as synonyms
_SYNONYM_PROPS = [
    NIFRID.synonym,
    NIFRID.abbrev,
    SKOS.prefLabel,
    RDFS.label,
]

# Entity-type classes that constitute the *disease* synonym index
_DISEASE_CLASSES = {
    BRH.BrainDisease,
    BRH.NeurodegenerativeDisease,
}

# Entity-type classes that constitute the *region* synonym index
_REGION_CLASS = BRH.BrainRegion


class OntologyParser:
    """Parse a TBox Turtle file and expose synonym/domain-range indices."""

    def __init__(self, tbox_path: str | Path) -> None:
        self.tbox_path = Path(tbox_path)
        self._graph: Graph = Graph()
        self._graph.parse(str(self.tbox_path), format="turtle")

        # Public indices (populated by _build_*)
        self.synonym_index: dict[str, URIRef] = {}
        self.region_index: dict[str, URIRef] = {}
        self.domain_range_index: dict[str, dict[str, set[URIRef]]] = {}

        self._build_synonym_index()
        self._build_region_index()
        self._build_domain_range_index()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_subclass_of(self, cls: URIRef, target: URIRef) -> bool:
        """Return True if *cls* is (transitively) a subclass of *target*."""
        visited: set[URIRef] = set()
        queue = [cls]
        while queue:
            current = queue.pop()
            if current in visited:
                continue
            visited.add(current)
            if current == target:
                return True
            for parent in self._graph.objects(current, RDFS.subClassOf):
                if isinstance(parent, URIRef):
                    queue.append(parent)
        return False

    def _collect_labels_for(self, uri: URIRef) -> list[str]:
        """Collect all string labels / synonyms attached to *uri*."""
        labels: list[str] = []
        for prop in _SYNONYM_PROPS:
            for obj in self._graph.objects(uri, prop):
                if isinstance(obj, Literal):
                    labels.append(str(obj))
        return labels

    # ------------------------------------------------------------------
    # Index builders
    # ------------------------------------------------------------------

    def _build_synonym_index(self) -> None:
        """Map every known disease synonym (lowercase) → class URI."""
        # Collect all classes that are BrainDisease or subclass thereof
        disease_uris: set[URIRef] = set()
        for cls in self._graph.subjects(RDF.type, OWL.Class):
            if not isinstance(cls, URIRef):
                continue
            if self._is_subclass_of(cls, BRH.BrainDisease):
                disease_uris.add(cls)
            # Also pick up classes directly typed as brh:BrainDisease / brh:NeurodegenerativeDisease
            for dtype in _DISEASE_CLASSES:
                if (cls, RDF.type, dtype) in self._graph:
                    disease_uris.add(cls)

        for uri in disease_uris:
            for label in self._collect_labels_for(uri):
                key = label.strip().lower()
                if key:
                    self.synonym_index[key] = uri

        logger.debug("Synonym index built: %d entries", len(self.synonym_index))

    def _build_region_index(self) -> None:
        """Map every known brain-region synonym (lowercase) → region URI."""
        # Individual instances of brh:BrainRegion
        for subj in self._graph.subjects(RDF.type, _REGION_CLASS):
            if not isinstance(subj, URIRef):
                continue
            for label in self._collect_labels_for(subj):
                key = label.strip().lower()
                if key:
                    self.region_index[key] = subj

        logger.debug("Region index built: %d entries", len(self.region_index))

    def _build_domain_range_index(self) -> None:
        """Map property local-name → {domain: set[URIRef], range: set[URIRef]}."""
        for prop_type in (OWL.ObjectProperty, OWL.DatatypeProperty):
            for prop in self._graph.subjects(RDF.type, prop_type):
                if not isinstance(prop, URIRef):
                    continue
                local = prop.split("#")[-1].split("/")[-1]
                entry: dict[str, set[URIRef]] = {"domain": set(), "range": set()}
                for dom in self._graph.objects(prop, RDFS.domain):
                    if isinstance(dom, URIRef):
                        entry["domain"].add(dom)
                for rng in self._graph.objects(prop, RDFS.range):
                    if isinstance(rng, URIRef):
                        entry["range"].add(rng)
                self.domain_range_index[local] = entry

        logger.debug(
            "Domain/range index built: %d properties", len(self.domain_range_index)
        )

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def lookup_disease(self, name: str) -> URIRef | None:
        """Exact-match lookup in the disease synonym index (case-insensitive)."""
        return self.synonym_index.get(name.strip().lower())

    def lookup_region(self, name: str) -> URIRef | None:
        """Exact-match lookup in the region index (case-insensitive)."""
        return self.region_index.get(name.strip().lower())

    def get_domain_range(self, predicate: str) -> dict[str, set[URIRef]]:
        """Return domain/range sets for a property local-name."""
        return self.domain_range_index.get(predicate, {"domain": set(), "range": set()})

    def print_synonym_index(self) -> None:
        """Pretty-print the synonym index for debugging."""
        print(f"\n{'='*60}")
        print(f"{'DISEASE SYNONYM INDEX':^60}")
        print(f"{'='*60}")
        for key, uri in sorted(self.synonym_index.items()):
            short_uri = str(uri).split("/")[-1].replace("birnlex_", "BIRNLEX:")
            print(f"  {key:<45} → {short_uri}")

    def print_region_index(self) -> None:
        """Pretty-print the region index for debugging."""
        print(f"\n{'='*60}")
        print(f"{'BRAIN REGION INDEX':^60}")
        print(f"{'='*60}")
        for key, uri in sorted(self.region_index.items()):
            short_uri = str(uri).split("#")[-1]
            print(f"  {key:<45} → {short_uri}")

    def print_domain_range_index(self) -> None:
        """Pretty-print the domain/range index for debugging."""
        print(f"\n{'='*60}")
        print(f"{'PROPERTY DOMAIN/RANGE':^60}")
        print(f"{'='*60}")
        for prop, dr in sorted(self.domain_range_index.items()):
            doms = ", ".join(str(u).split("#")[-1] for u in dr["domain"]) or "-"
            rngs = ", ".join(str(u).split("#")[-1] for u in dr["range"]) or "-"
            print(f"  {prop:<30} domain={doms}  range={rngs}")
