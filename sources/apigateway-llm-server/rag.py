"""Central RAG over rag_chunk records only (ADR-015: no built-in knowledge): local BM25 with raw scores and a calibrated relevance floor; Qdrant dense fusion only when the caller passes a QdrantConfig (live: LIVE_RETRIEVAL=hybrid, ADR-043)."""

import asyncio
import dataclasses
import hashlib
import json
import math
import os
import re
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Literal

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from qa.context_prompt import Passage
from tracing import REDACTED

# --- BM25 retrieval over RAG_DATA_DIR/rag_chunks.jsonl (T-040 dataset-extract output) ---

CHUNK_FIELDS = ("doc_id", "dataset_source", "domain_tag", "title_or_file", "page_or_row", "text")


DOMAIN_FILTERS = ("must", "tags", "boost")


class DomainTagsError(Exception):
    """The chunk-side domain_tags file is missing, or does not belong to the loaded chunks; never replaced by the primary tag."""


def domain_filter() -> str:
    """T-149 DOMAIN_FILTER, read only when a request domain is given (STEP 5 passes none): must (default) = the chunk's primary
    domain_tag equals it; tags = the chunk's domain_tags contain it; boost = no filter, plus a ranking of the tagged chunks."""
    mode = os.getenv("DOMAIN_FILTER", "").strip().lower() or "must"
    if mode not in DOMAIN_FILTERS:
        raise ValueError(f"DOMAIN_FILTER must be one of {DOMAIN_FILTERS}, got {mode!r}")
    return mode


def tokenize(text: str) -> list[str]:
    """Hangul words become character bigrams so particles ("과태료가" vs "과태료") still match; other words stay whole."""
    tokens: list[str] = []
    for word in re.findall(r"[가-힣]+|[a-z0-9]+", text.lower()):
        tokens += [word[i : i + 2] for i in range(len(word) - 1)] if len(word) > 1 and "가" <= word[0] <= "힣" else [word]
    return tokens


class Bm25Index:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75, tags: list[tuple[frozenset[str], frozenset[str]]] | None = None,
                 versions: frozenset[str] = frozenset(), source: str | None = None) -> None:
        self.chunks, self.k1, self.b, self.versions = chunks, k1, b, versions  # versions: the chunks' ingest_version values (T-073)
        self.source = source  # the rag_chunks.jsonl these chunks came from: the domain_tags file must name its sha256 (T-149)
        self.tags = tags or [(frozenset(), frozenset())] * len(chunks)  # per chunk: (place_categories, entities), T-073
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.lengths: list[int] = []
        for i, chunk in enumerate(chunks):
            tokens = tokenize(f"{chunk['title_or_file']} {chunk['text']}")
            self.lengths.append(len(tokens))
            for token, tf in Counter(tokens).items():
                self.postings[token][i] = tf
        self.avg_length = sum(self.lengths) / len(chunks) if chunks else 0.0

    @cached_property
    def domain_sets(self) -> list[frozenset[str]]:
        """Per chunk: domain_tags from the T-148 file at DOMAIN_TAGS_FILE (rule dt1). It must name this corpus's sha256 and give every chunk a row."""
        path = os.getenv("DOMAIN_TAGS_FILE", "").strip()
        if not path:
            raise DomainTagsError("DOMAIN_TAGS_FILE is not set")
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if self.source is None or hashlib.sha256(Path(self.source).read_bytes()).hexdigest() != data.get("source_sha256"):
            raise DomainTagsError(f"{path}: source_sha256 is not the sha256 of the loaded rag_chunks.jsonl")
        rows = {(r["doc_id"], str(r["page_or_row"])): frozenset(r["domain_tags"]) for r in data["chunks"]}
        out = []
        for chunk in self.chunks:
            tags = rows.get((chunk["doc_id"], chunk["page_or_row"]))
            if tags is None or chunk["domain_tag"] not in tags:
                raise DomainTagsError(f"{path}: no usable row for {chunk['doc_id']}#{chunk['page_or_row']}")
            out.append(tags)
        return out

    def allows(self, i: int, domain_tag: str | None, mode: str) -> bool:
        """The one domain predicate (BM25 here, the dense post-filter in hybrid_retrieve): must = primary tag, tags/boost = any domain_tag."""
        if domain_tag is None:
            return True
        return self.chunks[i]["domain_tag"] == domain_tag if mode == "must" else domain_tag in self.domain_sets[i]

    def allows_hit(self, chunk: dict, domain_tag: str | None, mode: str) -> bool:
        """A Qdrant hit carries only the primary tag; for tags/boost its domain_tags come from the local chunk with the same key."""
        if domain_tag is None or mode == "must":
            return domain_tag in (None, chunk["domain_tag"])
        i = self.position.get((chunk["doc_id"], chunk["page_or_row"]))
        return i is not None and self.allows(i, domain_tag, mode)

    @cached_property
    def position(self) -> dict[tuple[str, str], int]:
        return {(c["doc_id"], c["page_or_row"]): i for i, c in enumerate(self.chunks)}

    def scored(self, query: str, domain_tag: str | None, top_k: int, *, mode: str | None = None) -> list[tuple[dict, float]]:
        """Top chunks with their raw BM25 score (the relevance floor's lexical score, DQ-009).

        Raw BM25 separated Dev questions from POI names and off-corpus requests far better than BM25 divided by the
        query's ceiling (96% vs 77% of negatives blocked); it depends on corpus statistics, so recalibrate when it changes.
        """
        scores = self._scores(query)
        mode = (mode or domain_filter()) if domain_tag else "must"
        ranked = sorted((i for i in scores if self.allows(i, domain_tag, mode)), key=lambda i: (-scores[i], i))[:top_k]
        return [(self.chunks[i], scores[i]) for i in ranked]

    def in_scope(self, query: str, *, entity: str | None, category: str | None, top_k: int) -> list[tuple[dict, float]]:
        """Chunks tagged with the entity (else the category), ranked by BM25 with zero scores kept: the tag is the relevance (DQ-010)."""
        scores = self._scores(query)
        ids = [i for i, (cats, ents) in enumerate(self.tags) if (entity in ents if entity else category in cats)]
        return [(self.chunks[i], scores.get(i, 0.0)) for i in sorted(ids, key=lambda i: (-scores.get(i, 0.0), i))[:top_k]]

    def _scores(self, query: str) -> dict[int, float]:
        n, scores = len(self.chunks), defaultdict(float)
        for token in set(tokenize(query)):
            docs = self.postings.get(token, {})
            idf = math.log(1 + (n - len(docs) + 0.5) / (len(docs) + 0.5))
            for i, tf in docs.items():
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def search(self, query: str, domain_tag: str | None, top_k: int) -> list[dict]:
        return [chunk for chunk, _ in self.scored(query, domain_tag, top_k)]


def _valid(record: object) -> bool:
    return isinstance(record, dict) and all(isinstance(record.get(f), str | int) and str(record.get(f)).strip() for f in CHUNK_FIELDS)


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> Bm25Index:
    chunks, tags, versions = [], [], set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if _valid(record):
                chunks.append({f: str(record[f]) for f in CHUNK_FIELDS})
                tags.append((_tag_set(record.get("place_categories")), _tag_set(record.get("entities"))))
                if isinstance(record.get("ingest_version"), str) and record["ingest_version"]:
                    versions.add(record["ingest_version"])
    return Bm25Index(chunks, tags=tags, versions=frozenset(versions), source=path)


def _tag_set(value: object) -> frozenset[str]:
    return frozenset(v for v in value if isinstance(v, str) and v) if isinstance(value, list) else frozenset()


EMPTY_INDEX = Bm25Index([])


def current_index() -> Bm25Index:
    """Index of $RAG_DATA_DIR/rag_chunks.jsonl, rebuilt when the file changes; an empty index (no results) when it is absent."""
    path = Path(os.getenv("RAG_DATA_DIR", "data")) / "rag_chunks.jsonl"
    return _load(str(path), path.stat().st_mtime) if path.is_file() else EMPTY_INDEX


class Bm25Retriever(BaseRetriever):
    """LangChain retriever over a Bm25Index; documents carry the rag_chunk fields as metadata."""

    index: Bm25Index
    k: int = 3
    domain_tag: str | None = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [Document(page_content=c["text"], metadata=c) for c in self.index.search(query, self.domain_tag, self.k)]


def retrieve(query: str, domain_tag: str | None, top_k: int) -> list[Passage]:
    docs = Bm25Retriever(index=current_index(), k=top_k, domain_tag=domain_tag).invoke(query)
    return [Passage(**{f: d.metadata[f] for f in CHUNK_FIELDS}) for d in docs]


# --- Qdrant Cloud + BM25 hybrid (RRF); any Qdrant problem silently degrades to BM25 ---

# Must equal the dataset-extract uploader's embedder (H-T042): 384d cosine on the collection's unnamed dense vector.
EMBEDDER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def _embedding_model():
    from fastembed import TextEmbedding  # heavy import (onnxruntime); loaded on first Qdrant query only

    return TextEmbedding(EMBEDDER)


def embed_query(text: str) -> list[float]:
    return next(iter(_embedding_model().embed([text]))).tolist()


# EmbeddingGemma 2 collections (ADR-085 supplement 2): the uploader writes this model at this commit as the payload's embedder.
# The gateway embeds queries through the local Ollama build of the same model (cosine 0.99986 against the HF f32 vectors, T-176).
GEMMA_PREFIX = "google/embeddinggemma-2@"
GEMMA_QUERY = "task: search result | query: {text}"  # the model card's query prompt, as the uploader's query_template


def ollama_embed_url() -> str:
    return os.getenv("OLLAMA_EMBED_URL", "http://127.0.0.1:11434").strip().rstrip("/")


def ollama_embed_model() -> str:
    return os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma-2:440m").strip()


def gemma_query(text: str) -> list[float]:
    resp = httpx.post(f"{ollama_embed_url()}/api/embed", json={"model": ollama_embed_model(), "input": GEMMA_QUERY.format(text=text)}, timeout=30)
    resp.raise_for_status()
    return resp.json()["embeddings"][0]


def query_embedder(embedder: str) -> Callable[[str], list[float]]:
    """The query embedding for a collection whose payloads carry `embedder`; looked up by name at call time so tests can replace it."""
    if embedder == EMBEDDER:
        return lambda text: embed_query(text)
    if embedder.startswith(GEMMA_PREFIX):
        return lambda text: gemma_query(text)
    raise ValueError(f"no query embedder for {embedder}")


@dataclass(frozen=True)
class QdrantConfig:
    url: str
    collection: str
    api_key: str = field(default="", repr=False)
    timeout_s: float = 3.0
    embedder: str = EMBEDDER  # the payloads' embedder: picks the query embedding (QDRANT_EMBEDDER)

    @classmethod
    def from_env(cls) -> "QdrantConfig | None":
        url, collection = os.getenv("QDRANT_URL", "").strip(), os.getenv("QDRANT_COLLECTION", "").strip()
        if not url or not collection:
            return None
        return cls(url=url.rstrip("/"), collection=collection, api_key=os.getenv("QDRANT_API_KEY", "").strip(),
                   embedder=os.getenv("QDRANT_EMBEDDER", "").strip() or EMBEDDER)


class QdrantError(Exception):
    """kind is one of embedder_unavailable | timeout | unreachable | upstream_status | bad_response; the message never carries the API key."""


async def qdrant_search(client: httpx.AsyncClient, config: QdrantConfig, query: str, domain_tag: str | None, limit: int,
                        *, scope: dict | None = None) -> list[tuple[dict, float]]:
    try:
        vector = await asyncio.to_thread(query_embedder(config.embedder), query)
    except Exception as exc:  # model download/load/inference: any failure means no vector, so BM25 alone
        raise QdrantError(f"embedder_unavailable: {type(exc).__name__}") from None
    body: dict = {"query": vector, "limit": limit, "with_payload": True}
    key = "domain_tag" if not domain_tag or domain_filter() == "must" else "domain_tags"  # tags/boost: the new collections' keyword-indexed list (T-148)
    must = ([{"key": key, "match": {"value": domain_tag}}] if domain_tag else []) + ([scope] if scope else [])
    if must:
        body["filter"] = {"must": must}
    hits = await _query_points(client, config, body)
    # payload text is the uploader's 500-char window of the chunk; vectors from another embedder are meaningless here
    return [({f: str(p[f]) for f in CHUNK_FIELDS}, score) for p, score in hits if _valid(p) and p.get("embedder") == config.embedder]


async def _query_points(client: httpx.AsyncClient, config: QdrantConfig, body: dict) -> list[tuple[dict, float]]:
    """POST /points/query; the points' (payload, score). Failures raise QdrantError with the API key masked."""
    headers = {"api-key": config.api_key} if config.api_key else {}

    def fail(kind: str, detail: str) -> QdrantError:
        return QdrantError(f"{kind}: {detail.replace(config.api_key, REDACTED) if config.api_key else detail}")

    try:
        resp = await client.post(f"{config.url}/collections/{config.collection}/points/query", json=body, headers=headers, timeout=config.timeout_s)
    except httpx.TimeoutException as exc:
        raise fail("timeout", f"{type(exc).__name__} after {config.timeout_s}s") from None
    except httpx.HTTPError as exc:
        raise fail("unreachable", f"{type(exc).__name__}: {exc}") from None
    if resp.status_code != 200:
        raise fail("upstream_status", f"HTTP {resp.status_code}: {resp.text[:200]}")
    try:
        return [(h.get("payload"), float(h["score"])) for h in resp.json()["result"]["points"]]
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise fail("bad_response", f"{type(exc).__name__}: {resp.text[:200]}") from None


# --- T-235: BM25 candidates re-ordered by dense cosine (RERANK_DENSE=on) ---

POINT_NS = uuid.UUID("6f1d0c52-0b3a-4a53-9a4e-3f0f6a2d8c11")  # dataset_extract.uploaders.qdrant_uploader point-id namespace
WINDOW_CHARS, WINDOW_OVERLAP = 500, 50  # the uploader's window split; a point id is uuid5("doc_id|page_or_row|window")
WINDOW_MARGIN = 2  # ids for windows past the local count cost nothing; the collection may have been built from a slightly different text
RERANK_MODES = ("cos", "rrf", "blend")


def window_count(text: str) -> int:
    n, i = 1, 0
    while i + WINDOW_CHARS < len(text):
        i += WINDOW_CHARS - WINDOW_OVERLAP
        n += 1
    return n


def point_ids(chunk: dict) -> dict[str, tuple[str, str]]:
    """The collection's point ids for one chunk's windows (plus the margin), each mapped to the chunk key it must carry in its payload."""
    key = (chunk["doc_id"], chunk["page_or_row"])
    return {str(uuid.uuid5(POINT_NS, f"{key[0]}|{key[1]}|{w}")): key for w in range(window_count(chunk["text"]) + WINDOW_MARGIN)}


async def candidate_cosines(client: httpx.AsyncClient, config: QdrantConfig, query: str, chunks: list[dict]) -> tuple[dict[tuple[str, str], float], dict]:
    """Cosine of the query to each chunk's best window, read by point id (no search): {chunk key: cosine}. A point whose payload key or
    embedder is not the one its id was derived from is ignored. info: embed_ms, qdrant_ms, points, ignored."""
    started = time.perf_counter()
    try:
        vector = await asyncio.to_thread(query_embedder(config.embedder), query)
    except Exception as exc:  # same degradation as qdrant_search
        raise QdrantError(f"embedder_unavailable: {type(exc).__name__}") from None
    embedded = time.perf_counter()
    ids: dict[str, tuple[str, str]] = {}
    for chunk in chunks:
        ids |= point_ids(chunk)
    hits = await _query_points(client, config, {"query": vector, "limit": len(ids), "with_payload": ["doc_id", "page_or_row", "embedder"],
                                                "filter": {"must": [{"has_id": list(ids)}]}, "params": {"exact": True}}) if ids else []
    scores: dict[tuple[str, str], float] = {}
    ignored, wanted = 0, set(ids.values())
    for point, score in hits:
        key = (str(point.get("doc_id")), str(point.get("page_or_row"))) if isinstance(point, dict) else None
        if key is None or point.get("embedder") != config.embedder or key not in wanted:
            ignored += 1
            continue
        scores[key] = max(scores.get(key, -1.0), score)
    done = time.perf_counter()
    return scores, {"embed_ms": round((embedded - started) * 1000, 1), "qdrant_ms": round((done - embedded) * 1000, 1), "points": len(hits), "ignored": ignored}


def _z(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
    return [(v - mean) / std if std else 0.0 for v in values]


def rerank_order(bm25: list[float], cosine: list[float], mode: str, alpha: float = 0.5) -> list[int]:
    """New order of candidates given in BM25 order: indices, best first, ties keeping BM25 order. cos: cosine only; rrf: BM25 rank and
    cosine rank fused (k 60); blend: alpha * z(bm25) + (1 - alpha) * z(cosine) over the pool."""
    n = len(bm25)
    if mode == "cos":
        score = cosine
    elif mode == "rrf":
        by_cos = sorted(range(n), key=lambda i: (-cosine[i], i))
        score = [1 / (60 + i + 1) + 1 / (60 + by_cos.index(i) + 1) for i in range(n)]
    elif mode == "blend":
        score = [alpha * b + (1 - alpha) * c for b, c in zip(_z(bm25), _z(cosine), strict=True)] if n else []
    else:
        raise ValueError(f"rerank mode must be one of {RERANK_MODES}, got {mode!r}")
    return sorted(range(n), key=lambda i: (-score[i], i))


@dataclass(frozen=True)
class RerankConfig:
    qdrant: QdrantConfig  # the rerank collection (its own name and embedder) on the same Qdrant
    pool: int = 20
    mode: str = "cos"
    alpha: float = 0.5
    floor_first: bool = True  # True: only floor-passing candidates compete; False: all of the pool are reordered, then the floor drops

    @classmethod
    def from_env(cls) -> "RerankConfig | None":
        """RERANK_DENSE=on plus RERANK_COLLECTION and RERANK_EMBEDDER (url and key from QDRANT_URL/QDRANT_API_KEY); RERANK_POOL, RERANK_MODE,
        RERANK_ALPHA, RERANK_FLOOR_FIRST tune it. Off (None) by default."""
        if os.environ.get("RERANK_DENSE", "").strip().lower() != "on":
            return None
        base, collection, embedder = QdrantConfig.from_env(), os.getenv("RERANK_COLLECTION", "").strip(), os.getenv("RERANK_EMBEDDER", "").strip()
        if not collection or not embedder or base is None:  # QdrantConfig.from_env is None without QDRANT_URL and QDRANT_COLLECTION
            raise ValueError("RERANK_DENSE=on needs RERANK_COLLECTION, RERANK_EMBEDDER, QDRANT_URL and QDRANT_COLLECTION")
        mode = os.getenv("RERANK_MODE", "cos").strip().lower()
        if mode not in RERANK_MODES:
            raise ValueError(f"RERANK_MODE must be one of {RERANK_MODES}, got {mode!r}")
        return cls(qdrant=dataclasses.replace(base, collection=collection, embedder=embedder), pool=int(os.getenv("RERANK_POOL", "20")), mode=mode,
                   alpha=float(os.getenv("RERANK_ALPHA", "0.5")), floor_first=os.getenv("RERANK_FLOOR_FIRST", "on").strip().lower() != "off")


def apply_rerank(ranked: list[tuple[dict, float]], cosines: dict[tuple[str, str], float], cfg: RerankConfig, floor: "Floor | None") -> list[tuple[dict, float]]:
    """ranked: (chunk, raw BM25) in rank order, every pool chunk having a cosine. The first cfg.pool are reordered; with a floor and
    floor_first only those at or above it compete and the others follow them. Everything past the pool keeps its place."""
    head, tail = ranked[: cfg.pool], ranked[cfg.pool :]
    gated = floor is not None and cfg.floor_first
    in_pool = [not gated or s >= floor.bm25 for _, s in head]
    pool = [x for x, keep in zip(head, in_pool, strict=True) if keep]
    rest = [x for x, keep in zip(head, in_pool, strict=True) if not keep]
    order = rerank_order([s for _, s in pool], [cosines[(c["doc_id"], c["page_or_row"])] for c, _ in pool], cfg.mode, cfg.alpha)
    return [pool[i] for i in order] + rest + tail


def rrf(rankings: list[list[dict]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion; a chunk is (doc_id, page_or_row) and counts once per ranking at its best rank (Qdrant returns
    several windows of one chunk); ties keep first-seen order."""
    scores: dict[tuple[str, str], float] = defaultdict(float)
    chunks: dict[tuple[str, str], dict] = {}
    for ranking in rankings:
        seen: set[tuple[str, str]] = set()
        for chunk in ranking:
            key = (chunk["doc_id"], chunk["page_or_row"])
            if key in seen:
                continue
            seen.add(key)
            chunks.setdefault(key, chunk)
            scores[key] += 1 / (k + len(seen))
    return [chunks[key] for key in sorted(chunks, key=lambda key: -scores[key])]


@dataclass(frozen=True)
class Floor:
    """relevance_floor (docs/GLOSSARY.md): a chunk is evidence when one retriever's raw score reaches its floor."""

    dense: float  # Qdrant cosine
    bm25: float  # raw BM25 from Bm25Index.scored

    def clears(self, scores: dict[str, float]) -> bool:
        return scores.get("dense", -1.0) >= self.dense or scores.get("bm25", 0.0) >= self.bm25


FLOOR_FILE = Path(__file__).parent / "qa" / "relevance_floor.json"


@lru_cache(maxsize=1)
def relevance_floor() -> Floor:
    """Calibrated on Dev questions vs out-of-corpus queries and POI names by qa.calibrate_floor (DQ-009); never hand-set."""
    data = json.loads(FLOOR_FILE.read_text(encoding="utf-8"))
    return Floor(dense=float(data["dense"]), bm25=float(data["bm25"]))


@dataclass(frozen=True)
class Retrieval:
    passages: list[Passage]
    source: Literal["hybrid", "bm25"]
    fallback: str | None
    scores: list[dict[str, float]] = field(default_factory=list)  # raw per-passage scores ({"bm25", "dense"}), RRF keeps none
    below_floor: int = 0  # fused candidates the relevance floor rejected
    comparison: dict = field(default_factory=dict)  # scoped search only: each retriever's own top chunks
    # T-156: fused candidates in rank order down to the last passage used (at most 10), floor rejects included: {chunk, score, passed}
    candidates: list[dict] = field(default_factory=list)
    rerank: dict = field(default_factory=dict)  # T-235: empty when off; else applied, fallback, pool, changed, timings and per-candidate rows


def _key(chunk: dict) -> tuple[str, str]:
    return chunk["doc_id"], chunk["page_or_row"]


def live_qdrant() -> QdrantConfig | None:
    """The dense config live search uses: only with LIVE_RETRIEVAL=hybrid; otherwise BM25 alone (ADR-043)."""
    return QdrantConfig.from_env() if os.environ.get("LIVE_RETRIEVAL", "").strip().lower() == "hybrid" else None


async def _rerank(client: httpx.AsyncClient, cfg: RerankConfig, query: str, fused: list[dict], raw: dict, floor: Floor | None, top_k: int) -> tuple[list[dict], dict]:
    """BM25 order in, dense-reordered order out; on any Qdrant problem or a pool the collection does not cover, the BM25 order and the reason."""
    ranked = [(c, raw[_key(c)].get("bm25", 0.0)) for c in fused]
    head = [c for c, _ in ranked[: cfg.pool]]
    base = {"applied": False, "pool": cfg.pool, "mode": cfg.mode, "alpha": cfg.alpha, "floor_first": cfg.floor_first, "collection": cfg.qdrant.collection}
    try:
        cosines, info = await candidate_cosines(client, cfg.qdrant, query, head)
    except QdrantError as exc:
        return fused, base | {"fallback": str(exc)}
    covered = sum(_key(c) in cosines for c in head)
    if covered < len(head):
        return fused, base | info | {"fallback": f"coverage: {covered} of {len(head)}"}
    order = [c for c, _ in apply_rerank(ranked, cosines, cfg, floor)]
    for c in head:
        raw[_key(c)]["rerank_cos"] = cosines[_key(c)]  # not "dense": Floor.clears reads that key as the MiniLM cosine

    def served(chunks: list[dict]) -> list[dict]:
        return [c for c in chunks if floor is None or floor.clears(raw[_key(c)])][:top_k]

    before, after = served(fused), served(order)
    rows = [{"chunk_id": _label(c), "bm25_rank": fused.index(c) + 1, "bm25": raw[_key(c)].get("bm25"), "cos": round(cosines[_key(c)], 4), "rank": order.index(c) + 1} for c in head]
    changed = len({_key(c) for c in after} - {_key(c) for c in before})
    return order, base | info | {"applied": True, "fallback": None, "changed": changed, "moved": sum(a != b for a, b in zip(before, after, strict=False)), "before": [_label(c) for c in before], "after": [_label(c) for c in after], "rows": rows}


async def hybrid_retrieve(client: httpx.AsyncClient, query: str, domain_tag: str | None, top_k: int, *, qdrant: QdrantConfig | None, floor: Floor | None = None,
                          rerank: RerankConfig | None = None) -> Retrieval:
    """BM25, fused by RRF with Qdrant when `qdrant` is given (None: BM25 alone); with a floor, fused chunks whose raw scores all fall short are dropped (STEP 5 passes none).
    `rerank` (T-235, only without `qdrant`): the BM25 candidates are reordered by dense cosine before the floor; callers that do not pass it are unchanged."""
    depth = max(top_k * 3, 10, rerank.pool if rerank and not qdrant else 0)  # each retriever ranks deeper than top_k so fusion has something to fuse
    raw: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    index = current_index()
    mode = domain_filter() if domain_tag else "must"
    asks = [None, domain_tag] if mode == "boost" else [domain_tag]  # boost: everything, plus a ranking of the tagged chunks
    lexical = [index.scored(query, d, depth, mode=mode) for d in asks]
    for ranked in lexical:  # BM25 scores are corpus-wide, so a chunk found only in the tagged ranking keeps its floor score
        for chunk, score in ranked:
            raw[_key(chunk)].setdefault("bm25", score)
    config, source, fallback = qdrant, "bm25", "not_configured"
    rankings = [[c for c, _ in ranked] for ranked in lexical]
    if config:
        try:
            for d in asks:
                dense = [(c, s) for c, s in await qdrant_search(client, config, query, d, depth) if index.allows_hit(c, d, mode)]
                for chunk, score in dense:
                    raw[_key(chunk)]["dense"] = max(raw[_key(chunk)].get("dense", -1.0), score)
                rankings.append([c for c, _ in dense])
            source, fallback = "hybrid", None
        except QdrantError as exc:
            fallback = str(exc)
    fused, reranked = rrf(rankings), {}
    if rerank and not config:
        fused, reranked = await _rerank(client, rerank, query, fused, raw, floor, top_k)
    kept = [c for c in fused if floor is None or floor.clears(raw[_key(c)])]
    top = kept[:top_k]
    shown = fused[: fused.index(top[-1]) + 1] if top else fused[:top_k]
    candidates = [{"chunk": c, "score": raw[_key(c)], "passed": floor is None or floor.clears(raw[_key(c)])} for c in shown[:10]]
    return Retrieval([Passage(**c) for c in top], source, fallback, [raw[_key(c)] for c in top], len(fused) - len(kept), candidates=candidates, rerank=reranked)


def _label(chunk: dict) -> str:
    return f"{chunk['doc_id']}#{chunk['page_or_row']}"


async def scoped_retrieve(client: httpx.AsyncClient, query: str, *, entity: str | None, category: str | None, top_k: int, qdrant: QdrantConfig | None) -> Retrieval:
    """Destination scope (chunks tagged with the entity, else the category): local BM25 over the same tags; with `qdrant`, a payload
    filter on the T-073 keyword index fused in by RRF; BM25 alone when `qdrant` is None or failing. No floor: the tag is
    the relevance (DQ-010). A dense hit takes the local chunk's full text; one the local tags lack is counted as drift."""
    depth = max(top_k * 3, 10)
    scoped = current_index().in_scope(query, entity=entity, category=category, top_k=len(current_index().chunks))
    local = {_key(c): c for c, _ in scoped}
    raw: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for chunk, score in scoped[:depth]:
        raw[_key(chunk)]["bm25"] = score
    rankings, dense = [[c for c, _ in scoped[:depth]]], []
    config, source, fallback = qdrant, "bm25", "not_configured"
    if config:
        condition = {"key": "entities", "match": {"value": entity}} if entity else {"key": "place_categories", "match": {"value": category}}
        try:
            dense = await qdrant_search(client, config, query, None, depth, scope=condition)
            for chunk, score in dense:
                raw[_key(chunk)]["dense"] = max(raw[_key(chunk)].get("dense", -1.0), score)
            rankings.append([local.get(_key(c), c) for c, _ in dense])
            source, fallback = "hybrid", None
        except QdrantError as exc:
            fallback = str(exc)
    top = rrf(rankings)[:top_k]
    bm25_top = [_label(c) for c, _ in scoped[:top_k]]
    dense_top = list(dict.fromkeys(_label(c) for c, _ in dense))[:top_k]
    comparison = {"bm25": bm25_top, "dense": dense_top, "overlap": len(set(bm25_top) & set(dense_top)),
                  "dense_outside_local_scope": len({_key(c) for c, _ in dense} - local.keys())}
    return Retrieval([Passage(**c) for c in top], source, fallback, [raw[_key(c)] for c in top], comparison=comparison)


class HybridRetriever(BaseRetriever):
    """LangChain async retriever: BM25, fused with Qdrant by RRF when `qdrant` is set; BM25 alone when it is None or failing."""

    client: httpx.AsyncClient
    k: int = 3
    domain_tag: str | None = None
    qdrant: QdrantConfig | None = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        raise NotImplementedError("HybridRetriever is async-only; use ainvoke")

    async def _aget_relevant_documents(self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun) -> list[Document]:
        got = await hybrid_retrieve(self.client, query, self.domain_tag, self.k, qdrant=self.qdrant)
        return [Document(page_content=p.text, metadata={**asdict(p), "retrieval_source": got.source}) for p in got.passages]
