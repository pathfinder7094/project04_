"""corpus_version consistency (T-077, ADR-017).

The place index manifest, the local chunks' ingest_version and the Qdrant payloads' ingest_version must name one corpus (the
pipeline stamps every chunk with one version per run). The check runs at startup; a mismatch, or a check it could not make,
is logged and goes on every prefetch/qa trace record. Responses carry the version of what was searched: the local chunks
(BM25 runs on every search); the manifest only stands in for a corpus written before T-073 added ingest_version.
"""

import logging
from dataclasses import dataclass

import httpx

import place_index
import rag

log_ = logging.getLogger("gateway")


@dataclass(frozen=True)
class Check:
    index: str | None
    chunks: list[str]
    qdrant: list[str] | None  # None: not configured or not reachable; with error set, only the versions seen before it
    error: str | None = None

    @property
    def consistent(self) -> bool:
        return len(self.chunks) <= 1 and len({v for v in [self.index, *self.chunks, *(self.qdrant or [])] if v}) <= 1

    def warning(self) -> str | None:
        if not self.consistent:
            return f"corpus_version mismatch: index {self.index}, chunks {self.chunks}, qdrant {self.qdrant}"
        if self.error:
            return f"qdrant ingest_version {'partly checked, seen ' + str(self.qdrant) if self.qdrant else 'unchecked'}: {self.error}"
        return None


LAST: Check | None = None


def searched() -> str | None:
    versions = rag.current_index().versions
    if len(versions) == 1:
        return next(iter(versions))
    return None if versions else place_index.corpus_version()


async def _qdrant_versions(client: httpx.AsyncClient, config: rag.QdrantConfig, seen: list[str]) -> None:
    """Every ingest_version in the collection into `seen`, one scroll of one point per version (each call excludes those
    already seen). Excluding needs a payload index on ingest_version; without one Qdrant Cloud answers 400 and `seen` keeps
    the first point's version."""
    headers = {"api-key": config.api_key} if config.api_key else {}
    while len(seen) < 10:
        body = {"limit": 1, "with_payload": ["ingest_version"], "with_vector": False,
                "filter": {"must_not": [{"key": "ingest_version", "match": {"value": v}} for v in seen]}}
        resp = await client.post(f"{config.url}/collections/{config.collection}/points/scroll", json=body, headers=headers, timeout=config.timeout_s)
        if resp.status_code != 200:
            raise rag.QdrantError(f"upstream_status: HTTP {resp.status_code}")
        points = resp.json()["result"]["points"]
        version = points[0].get("payload", {}).get("ingest_version") if points else None
        if not version:
            break
        seen.append(str(version))


async def check(client: httpx.AsyncClient) -> Check:
    try:
        index = place_index.corpus_version()
    except place_index.IndexCorrupt:
        index = None
    chunks, config = sorted(rag.current_index().versions), rag.QdrantConfig.from_env()
    if config is None:
        return Check(index, chunks, None)
    seen: list[str] = []
    try:
        await _qdrant_versions(client, config, seen)
    except (rag.QdrantError, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        return Check(index, chunks, sorted(seen) or None, error.replace(config.api_key, rag.REDACTED) if config.api_key else error)
    return Check(index, chunks, sorted(seen))


def log(result: Check) -> None:
    if warning := result.warning():
        log_.warning(warning)


def warning() -> str | None:
    return LAST.warning() if LAST else None
