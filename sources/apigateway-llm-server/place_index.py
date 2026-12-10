"""Place-category index (contract v2.2.0 PlaceCategoryIndex, ADR-017): versioned static content read through an IndexStore.

The data pipeline writes immutable place_category_index.v{N}.json files plus manifest.json {latest, versions: [{version,
file, sha256, corpus_version, created_at}]}. FileIndexStore reads them from PLACE_INDEX_DIR (default
$RAG_DATA_DIR/place_index); a storage service later replaces only the store. Bytes are served as written, and a file
whose sha256 differs from its manifest entry is refused.
"""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ValidationError

DomainTag = Literal["finance_legal_proc", "legal_statute", "corporate_dart"]


class ManifestEntry(BaseModel):
    version: int
    file: str
    sha256: str
    corpus_version: str
    created_at: str


class Category(BaseModel):
    key: str
    label: str
    tmap_terms: list[str]
    domain_tag: DomainTag


class Entity(BaseModel):
    name: str
    category_key: str
    domain_tag: DomainTag
    doc_count: int


class PlaceCategoryIndex(BaseModel):
    version: int
    corpus_version: str
    created_at: str
    name_suffixes: list[str] = []
    category_first_suffixes: list[str] = []  # v2.3.0, optional
    categories: list[Category]
    entities: list[Entity]


class IndexCorrupt(Exception):
    """The manifest or a version file cannot be trusted (bad JSON, schema, path or sha256)."""


class IndexStore(Protocol):
    def entry(self, version: int | None = None) -> ManifestEntry | None:
        """The manifest entry of that version (latest when None); None when there is no index or no such version."""

    def read(self, entry: ManifestEntry) -> bytes:
        """The version file's bytes, verified against the entry's sha256."""


@dataclass(frozen=True)
class FileIndexStore:
    root: Path

    def entry(self, version: int | None = None) -> ManifestEntry | None:
        path = self.root / "manifest.json"
        if not path.is_file():
            return None
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            want = version or manifest["latest"]
            return next((ManifestEntry(**e) for e in manifest["versions"] if e["version"] == want), None)
        except (json.JSONDecodeError, KeyError, TypeError, ValidationError) as exc:
            raise IndexCorrupt(f"manifest.json: {type(exc).__name__}") from exc

    def read(self, entry: ManifestEntry) -> bytes:
        if Path(entry.file).name != entry.file:
            raise IndexCorrupt(f"manifest file {entry.file!r} is not a plain file name")
        try:
            raw = (self.root / entry.file).read_bytes()
        except OSError as exc:
            raise IndexCorrupt(f"{entry.file}: {type(exc).__name__}") from exc
        if hashlib.sha256(raw).hexdigest() != entry.sha256:
            raise IndexCorrupt(f"{entry.file}: sha256 differs from manifest")
        return raw


def index_store() -> IndexStore:
    return FileIndexStore(Path(os.getenv("PLACE_INDEX_DIR") or Path(os.getenv("RAG_DATA_DIR", "data")) / "place_index"))


_parsed: dict[str, PlaceCategoryIndex] = {}


def latest() -> tuple[ManifestEntry, PlaceCategoryIndex] | None:
    """The latest index, parsed once per sha256; None when there is none. Raises IndexCorrupt."""
    store = index_store()
    entry = store.entry()
    if entry is None:
        return None
    if entry.sha256 not in _parsed:
        try:
            _parsed[entry.sha256] = PlaceCategoryIndex.model_validate_json(store.read(entry))
        except ValidationError as exc:
            raise IndexCorrupt(f"{entry.file}: not a PlaceCategoryIndex ({exc.error_count()} errors)") from exc
    return entry, _parsed[entry.sha256]


def corpus_version() -> str | None:
    """corpus_version of the latest index entry (the pipeline writes both from one corpus), None without a usable index."""
    try:
        entry = index_store().entry()
    except IndexCorrupt:
        return None
    return entry.corpus_version if entry else None


# --- destination match (contract DestinationMatch) ---------------------------

@dataclass(frozen=True)
class Match:
    rule: Literal["entity", "category", "none"]
    entity: str | None = None
    poi_category: str | None = None
    index_version: int | None = None
    reason: str = ""  # trace only

    def public(self) -> dict:
        return {"rule": self.rule, "entity": self.entity, "poi_category": self.poi_category, "index_version": self.index_version}


def strip_suffixes(name: str, suffixes: list[str]) -> tuple[str, list[str]]:
    """The name with suffixes repeatedly removed from its end, and the suffixes removed."""
    name, cut = name.strip(), []
    while s := next((s for s in sorted(suffixes, key=len, reverse=True) if s and name.endswith(s) and name != s), None):
        name, cut = name[: -len(s)].strip(), [*cut, s]
    return name, cut


def bounded(entity: str, name: str) -> bool:
    """Contract v2.3.0: the entity sits in the name with a name end or a non-alphanumeric character on each side, case ignored."""
    return re.search(rf"(?<![^\W_]){re.escape(entity.casefold())}(?![^\W_])", name.casefold()) is not None


def match(index: PlaceCategoryIndex, poi_name: str, poi_category: str | None) -> Match:
    """Contract v2.3.0 (PlaceCategoryIndex). The app's poi_category stands for the step-0 candidate only when that category has
    tmap_terms, since only those can come from end_poi.biz_category; an unknown category is none (the v2.1.0 path)."""
    categories = {c.key: c for c in index.categories}
    if poi_category not in categories:
        return Match("none", index_version=index.version, reason=f"poi_category {poi_category!r} not in index v{index.version}")
    candidate = poi_category if categories[poi_category].tmap_terms else None
    name, cut = strip_suffixes(poi_name, index.name_suffixes)
    first = [s for s in cut if s in index.category_first_suffixes]
    if candidate and first:
        return Match("category", None, candidate, index.version, reason=f"category-first suffix {first} removed, category {candidate!r}")
    hits = [e for e in index.entities if bounded(e.name, name)]
    if hits:
        best = max(hits, key=lambda e: (len(e.name), e.doc_count))
        return Match("entity", best.name, best.category_key, index.version, reason=f"entity {best.name!r} at a word boundary in {name!r}")
    if candidate:
        return Match("category", None, candidate, index.version, reason=f"no entity in {name!r}, category {candidate!r}")
    return Match("none", index_version=index.version, reason=f"no entity in {name!r} and {poi_category!r} has no tmap_terms")


def revalidate(index: PlaceCategoryIndex, rule: str, entity: str | None, poi_category: str | None) -> Match:
    """A match the app sent back (contract v2.4.0) holds only while the current index still has its entity or category; the
    scope comes from the index, not from the request. Anything else is none, with the reason."""
    if rule == "entity":
        hit = next((e for e in index.entities if e.name == entity), None)
        if hit is None:
            return Match("none", index_version=index.version, reason=f"entity {entity!r} not in index v{index.version}" if entity else "entity rule with no entity")
        return Match("entity", hit.name, hit.category_key, index.version)
    if rule == "category":
        if poi_category not in {c.key for c in index.categories}:
            return Match("none", index_version=index.version, reason=f"category {poi_category!r} not in index v{index.version}")
        return Match("category", None, poi_category, index.version)
    return Match("none", index_version=index.version, reason="rule none")
