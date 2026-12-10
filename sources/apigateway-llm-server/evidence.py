"""Evidence for /prefetch and /qa under ADR-015: a real search judged by the relevance floor, then the fixed retry.

fixed_retry (docs/GLOSSARY.md) runs in code, in this order, never chosen by a model: one central-LLM query rewrite and a
second search (qa only; a rewrite containing a foreign script fails), then a TMAP POI search for location queries. Nothing found means retrieval_status no_evidence;
no step invents text. Every attempt is traced as what it was: rag_retrieval only for corpus chunks, llm_call for the
rewrite, tmap_call for TMAP. FIXED_RETRY=off turns the retry off (STEP 5 never uses this module).

Scope (contract v2.4.0, H-T076): backing() is the one check for a question inside a destination scope, shared by the
prefetch suggestion check and /qa with a match, so a question the prefetch confirmed is backed by the same passages at /qa.
No relevance floor in scope: the tag is the relevance (DQ-010).
"""

import asyncio
import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Literal

import httpx
from langchain_core.prompts import ChatPromptTemplate

import place_index
import rag
import tmap
from qa.context_prompt import (
    QWEN3_TOKENIZER,
    ROLES,
    Budget,
    BuiltPrompt,
    Passage,
    build_prompt,
    estimate_tokens,
    qwen3_prompt_tokens,
)
from qa.links import accepted, missing_terms, support, thresholds, word_share
from qa.model_client import Completion, EndpointConfig, Failure, complete
from tracing import Span, Store

# Cyrillic, Greek, Arabic, Thai, kana, Han: a rewrite in one of these scripts is a model slip, not a Korean query
FOREIGN_SCRIPT = re.compile("[\u0370-\u03ff\u0400-\u052f\u0600-\u06ff\u0e00-\u0e7f\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

RetrievalStatus = Literal["found", "found_after_retry", "no_evidence"]
SourceType = Literal["rag", "tmap", "none"]
TMAP_DATASET = "TMAP POI"
SCOPE_TOP_K = 3  # as the v2.1.0 prefetch search
# Routing only (is this about a place?), never an answer.
LOCATION = re.compile(r"어디|위치|근처|가까운|주변|가는\s*길|찾아|주차장|충전소|주유소|휴게소|정류장|병원|약국|은행|매장|지점")
ELLIPSIS = re.compile(r"(?<![가-힣])(?:그거|이거|저거|그건|이건|거긴|여긴|거기|그곳|이곳|여기)")  # demonstratives: grammar words, not knowledge (ADR-015)
FILLER = re.compile(r"어디(에|야|예요|인가요|있어|있나요)?|위치(가|는)?|근처(에)?|가까운|주변(에)?|찾아(줘|주세요)?|알려(줘|주세요)|있(어|나요|니)|[?？]")
REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "당신은 금융·법률·공시 문서 검색용 질의 재작성기입니다. 사용자의 질문을 같은 뜻의 한국어 검색 질의 한 줄로 바꾸세요. "
               "질문에 없는 사실을 더하지 말고, 답하지 말고, 질의만 출력하세요."),
    ("human", "{question}"),
])


@dataclass(frozen=True)
class Evidence:
    passages: list[Passage]
    source_type: SourceType
    status: RetrievalStatus
    attempts: list[str] = field(default_factory=list)  # initial, rewrite, tmap: what ran
    retrieval_source: str = "bm25"  # of the first corpus search
    retrieval_fallback: str | None = None
    scoped_check: dict | None = None  # with a match: the in-scope verdict (best_support, threshold, passed, citations)


@dataclass(frozen=True)
class Backing:
    passages: list[Passage]  # in-scope passages whose support reaches the threshold
    best_support: float
    threshold: float
    retrieval: rag.Retrieval
    missing_terms: list[str] = field(default_factory=list)  # Latin-script words of the question no in-scope passage has (T-109)

    def verdict(self) -> dict:
        return {"passed": bool(self.passages), "best_support": round(self.best_support, 4), "threshold": self.threshold, "citations": [p.doc_id for p in self.passages], "missing_terms": self.missing_terms}


def evidence_of(first: rag.Retrieval, *args, **kwargs) -> Evidence:
    return Evidence(*args, retrieval_source=first.source, retrieval_fallback=first.fallback, **kwargs)


def retry_enabled() -> bool:
    return os.getenv("FIXED_RETRY", "on").strip().lower() not in {"off", "false", "0", "no"}


def chunk_id(p: Passage) -> str:
    return f"{p.doc_id}#{p.page_or_row}"


def template_hash(prompt: ChatPromptTemplate) -> str:
    """The template's own text, not the rendered prompt (T-156 prompt.hash)."""
    return hashlib.sha256("\n".join(m.prompt.template for m in prompt.messages).encode()).hexdigest()[:12]


def assembled(span: Span, retrieved: list[Passage], kept: list[Passage], budget: Budget) -> None:
    """gw.context_assemble's before/after: passages in, kept in retriever order, cut to the per-passage cap, dropped past the budget."""
    def tokens(ps: list[Passage]) -> int:
        return sum(estimate_tokens(p.text) for p in ps)

    span.set(**{"ctx.chunks_in": len(retrieved), "ctx.chunks_out": len(kept), "ctx.tokens_in": tokens(retrieved), "ctx.tokens_out": tokens(kept),
                "ctx.chars_in": sum(len(p.text) for p in retrieved), "ctx.chars_out": sum(len(p.text) for p in kept),
                "ctx.budget_tokens": budget.context_window - budget.max_output_tokens})
    span.io(input={"chunks": [chunk_id(p) for p in retrieved]},
            output={"included": [chunk_id(p) for p in kept], "order": [chunk_id(p) for p in kept],
                    "excluded": [{"chunk_id": chunk_id(p), "reason": "budget"} for p in retrieved[len(kept):]],
                    "cut": [{"chunk_id": chunk_id(p), "at_char": len(p.text)} for p in kept if p.truncated]})


def prompted(store: Store, trace_id: str, question: str, passages: list[Passage], budget: Budget, prompt: ChatPromptTemplate, template: str) -> BuiltPrompt:
    """build_prompt as two spans: what the budget kept (gw.context_assemble) and the messages it rendered (gw.prompt_render).
    The fit counts the request in real Qwen3 tokens (T-167): the byte estimate undercounts by up to 1.5x and Ollama cuts a long
    prompt silently. Passages are still cut by the estimate, as STEP 5 cuts them. Without the tokenizer, the estimate, said so."""
    with store.span(trace_id, "gw.context_assemble") as span:
        try:
            qwen3_prompt_tokens([])
            counter, label = qwen3_prompt_tokens, f"{QWEN3_TOKENIZER[0]}@{QWEN3_TOKENIZER[1][:8]}"
        except Exception as exc:  # no network and no cached tokenizer.json: the budget is the byte estimate's, and the trace says so
            counter, label = None, f"estimate ({type(exc).__name__})"
        built = build_prompt(question, passages, budget, prompt=prompt, count_messages=counter)
        assembled(span, passages, built.passages, budget)
        span.set(**{"ctx.token_counter": label})
    # rendering happens inside build_prompt, so this span only carries what it produced
    with store.span(trace_id, "gw.prompt_render", **{"prompt.template": template, "prompt.hash": template_hash(prompt), "prompt.tokens": built.prompt_tokens}) as span:
        span.io(input={"template": template}, output={"messages": built.messages})
    return built


def generated[O: Completion | Failure](span: Span, outcome: O) -> O:
    """A gw.central_llm span's result: usage and the answer text, or the failure kind."""
    if isinstance(outcome, Failure):
        span.fail()
        span.set(**{"error.kind": outcome.kind})
    else:
        span.set(**{"tokens.input": outcome.prompt_tokens, "tokens.output": outcome.completion_tokens, "llm.finish_reason": outcome.finish_reason})
        span.io(output={"text": outcome.text})
    return outcome


def citation(p: Passage, source_type: str = "rag") -> dict[str, str]:
    return {"doc_id": p.doc_id, "title_or_file": p.title_or_file, "page_or_row": p.page_or_row, "dataset_source": p.dataset_source, "source_type": source_type}


def cited(p: Passage, source_type: str) -> dict:
    """A citation as the API returns it (contract v2.2.0): with the excerpt the prompt or briefing used. Traces and STEP 5 keep citation()."""
    return {**citation(p, source_type), "excerpt": p.text, "truncated": p.truncated}


def is_location_query(query: str, poi_category: str | None) -> bool:
    """T-192: location words in the question, or a destination category with an elliptical question only the destination completes ('그거 얼마야').
    A category alone no longer counts: /qa carries no destination name, so the TMAP keyword is the question text and a filing question finds no POI
    (Dev questions below the floor routed to TMAP: 180 → 12)."""
    return bool(LOCATION.search(query)) or (bool(poi_category) and bool(ELLIPSIS.search(query)))


def tmap_keyword(query: str) -> str:
    return " ".join(FILLER.sub(" ", query).split()) or query.strip()


def candidate(chunk_or_passage: dict | Passage, score: dict, passed: bool) -> dict:
    c = chunk_or_passage if isinstance(chunk_or_passage, dict) else vars(chunk_or_passage)
    return {"chunk_id": f"{c['doc_id']}#{c['page_or_row']}", "score": score, "passed_floor": passed, "text_head": c["text"][:160]}


def searched(span: Span, source: str, rows: list[dict], rerank: dict | None = None, **inputs) -> None:
    """gw.rag.search's summary and contents (T-156): what was asked, the candidates in rank order and which cleared the floor.
    T-235: with a dense rerank, its outcome (applied or why not, passages changed in the served top, dense-step milliseconds) and its per-candidate ranks."""
    span.set(**{"rag.source": source, "rag.candidates": len(rows), "rag.passed_floor": sum(r["passed_floor"] for r in rows)})
    if rerank:
        span.set(**{"rag.rerank.applied": rerank["applied"], "rag.rerank.changed": rerank.get("changed", 0), "rag.rerank.moved": rerank.get("moved", 0), "rag.rerank.pool": rerank["pool"],
                    "rag.rerank.ms": round(rerank.get("embed_ms", 0) + rerank.get("qdrant_ms", 0), 1)} | ({"rag.rerank.fallback": rerank["fallback"]} if rerank.get("fallback") else {}))
    span.io(input=inputs, output={"candidates": rows} | ({"rerank": rerank} if rerank else {}))


async def search(client: httpx.AsyncClient, store: Store, trace_id: str, *, query: str, domain_tag: str | None, top_k: int, attempt: str, endpoint: str) -> rag.Retrieval:
    floor = rag.relevance_floor()
    with store.span(trace_id, "gw.rag.search", **{"rag.attempt": attempt}) as span:
        qdrant = rag.live_qdrant()
        got = await rag.hybrid_retrieve(client, query, domain_tag, top_k, qdrant=qdrant, floor=floor, rerank=None if qdrant else rag.RerankConfig.from_env())  # T-235: exclusive with hybrid
        searched(span, got.source, [candidate(c["chunk"], c["score"], c["passed"]) for c in got.candidates], got.rerank, query=query, domain_tag=domain_tag, top_k=top_k)
    store.record("rag_retrieval", trace_id, {
        "source": endpoint, "attempt": attempt, "query": query, "domain_tag": domain_tag, "top_k": top_k,
        "retrieval_source": got.source, "retrieval_fallback": got.fallback,
        "relevance_floor": {"dense": floor.dense, "bm25": floor.bm25}, "below_floor": got.below_floor,
        "citations": [citation(p) for p in got.passages], "chunks": [p.text for p in got.passages], "scores": got.scores,
    } | ({"rerank": got.rerank} if got.rerank else {}))
    return got


async def scoped(client: httpx.AsyncClient, store: Store, trace_id: str, m: place_index.Match, query: str, *, attempt: str, endpoint: str) -> rag.Retrieval:
    with store.span(trace_id, "gw.rag.search", **{"rag.attempt": attempt}) as span:
        got = await rag.scoped_retrieve(client, query, entity=m.entity, category=m.poi_category if m.rule == "category" else None, top_k=SCOPE_TOP_K,
                                        qdrant=rag.live_qdrant())
        scores = got.scores or [{} for _ in got.passages]
        searched(span, got.source, [candidate(p, sc, True) for p, sc in zip(got.passages, scores, strict=False)], query=query, scope=m.public(), top_k=SCOPE_TOP_K)
    store.record("rag_retrieval", trace_id, {
        "source": endpoint, "attempt": attempt, "query": query, "domain_tag": None, "top_k": SCOPE_TOP_K, "retrieval_source": got.source,
        "retrieval_fallback": got.fallback, "scope": m.public(), "relevance": "place_index_match (DQ-010)",
        "citations": [citation(p) for p in got.passages], "chunks": [p.text for p in got.passages], "scores": got.scores, "comparison": got.comparison,
    })
    return got


async def backing(client: httpx.AsyncClient, store: Store, trace_id: str, m: place_index.Match, question: str, *, attempt: str, endpoint: str,
                  now: str | None = None) -> Backing:
    """The question searched in the match's scope; a passage backs it when qa.links support reaches the calibrated question threshold
    and no Latin-script term of the question (HBM) is missing from the in-scope passages (T-109, DQ-013).
    `now` (a follow-up's current words): `question` is still searched, but `now` decides which passages back it (qa.links.accepted)."""
    t = thresholds().question
    got = await scoped(client, store, trace_id, m, question, attempt=attempt, endpoint=endpoint)
    scored = [(p, word_share(now, f"{p.title_or_file} {p.text}") if now else support(question, p.text)) for p in got.passages]
    missing = missing_terms(now or question, [f"{p.title_or_file} {p.text}" for p in got.passages], m.entity)
    return Backing([] if missing else [p for p, s in scored if s >= t], max((s for _, s in scored), default=0.0), t, got, missing)


def _poi_passage(rank: int, poi: dict) -> Passage:
    """Text built only from TMAP response fields."""
    address = " ".join(poi[f] for f in ("upperAddrName", "middleAddrName", "lowerAddrName", "detailAddrName") if poi[f])
    road = " ".join(poi[f] for f in ("roadName", "firstBuildNo") if poi[f])
    kind = " > ".join(poi[f] for f in ("upperBizName", "middleBizName", "lowerBizName") if poi[f])
    parts = [poi["name"], address and f"주소 {address}", road and f"도로명 {road}", kind and f"분류 {kind}", poi["telNo"] and f"전화 {poi['telNo']}"]
    return Passage(doc_id=f"tmap:{poi['id']}", dataset_source=TMAP_DATASET, domain_tag="tmap_poi", title_or_file=poi["name"],
                   page_or_row=str(rank), text=" · ".join(p for p in parts if p))


async def tmap_pois(client: httpx.AsyncClient, store: Store, trace_id: str, keyword: str) -> list[Passage]:
    key = tmap.app_key()
    if key is None:
        store.record("tmap_call", trace_id, {"api": "POI", "method": "GET", "endpoint": tmap.POI_URL, "keyword": keyword, "skipped": "TMAP_APP_KEY not set",
                                             "succeeded": None, "status_code": None, "request_bytes": 0, "response_bytes": 0, "latency_ms": 0.0})
        return []
    try:
        with store.span(trace_id, "gw.rag.search", **{"rag.attempt": "tmap"}) as span:
            try:
                passages = [_poi_passage(i, p) for i, p in enumerate(await tmap.poi_search(client, store, key, keyword, trace_id), 1)]
            except tmap.TmapError as exc:
                if exc.status_code != 404:  # 404 is TMAP's 204, nothing found: an answer, not a failure (T-165)
                    raise
                passages = []
            searched(span, "tmap", [candidate(p, {}, True) for p in passages], query=keyword)
    except tmap.TmapError:  # already recorded as a failed tmap_call
        return []
    return passages


async def complete_or_trace_cut(client: httpx.AsyncClient, config: EndpointConfig, messages: list[dict], max_tokens: int,
                                store: Store, trace_id: str, record: dict):
    """complete(), and when the client hangs up mid-call (main.until_hang_up cancels the task) the llm_call it cut, so the
    trace shows which central LLM step the 499 came in."""
    try:
        return await complete(client, config, messages, max_tokens=max_tokens, trace_id=trace_id)
    except asyncio.CancelledError:
        store.record("llm_call", trace_id, {**record, "source": "cancelled", "steps": [{"step": "central_llm", "ok": False, "error": "client_disconnected"}]})
        raise


async def rewrite(client: httpx.AsyncClient, store: Store, trace_id: str, query: str) -> str | None:
    """One central-LLM rewrite; None when it fails, is unconfigured or returns the same query (each recorded)."""
    config = EndpointConfig.from_env()
    messages = [{"role": ROLES[m.type], "content": m.content} for m in REWRITE_PROMPT.format_messages(question=query)]
    record = {"purpose": "query_rewrite", "phase": "query_rewrite", "model": config.model_version if config else "none", "input": {"query": query},
              "prompt": "\n".join(m["content"] for m in messages), "raw_output": None, "output": None, "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
    if config is None:
        store.record("llm_call", trace_id, {**record, "source": "skipped", "steps": [{"step": "central_llm", "ok": False, "error": "not_configured"}]})
        return None
    with store.span(trace_id, "gw.query_rewrite", **{"model.version": config.model_version}) as span:
        span.io(input={"query": query})
        outcome = await complete_or_trace_cut(client, config, messages, 64, store, trace_id, record)
        if not isinstance(outcome, Completion):
            span.fail()
            span.set(**{"error.kind": outcome.kind})
            store.record("llm_call", trace_id, {**record, "source": "failed", "latency_ms": outcome.latency_ms,
                                                "steps": [{"step": "central_llm", "ok": False, "error": f"{outcome.kind}: {outcome.detail}"}]})
            return None
        lines = [line.strip().strip("\"'") for line in outcome.text.splitlines() if line.strip()]
        rewritten = lines[0] if lines else ""
        same = " ".join(rewritten.split()) == " ".join(query.split())
        foreign = bool(FOREIGN_SCRIPT.search(rewritten))
        span.set(**{"tokens.input": outcome.prompt_tokens, "tokens.output": outcome.completion_tokens})
        span.io(output={"rewritten": rewritten, "used": bool(rewritten) and not same and not foreign})
    last = {"step": "foreign_script", "ok": False} if foreign else {"step": "same_query" if same else "rewritten", "ok": bool(rewritten) and not same}
    steps = [{"step": "central_llm", "ok": True}, last]
    store.record("llm_call", trace_id, {**record, "source": "central_llm", "raw_output": outcome.text, "output": rewritten or None, "latency_ms": outcome.latency_ms,
                                        "usage": {"prompt_tokens": outcome.prompt_tokens, "completion_tokens": outcome.completion_tokens}, "steps": steps})
    return rewritten if rewritten and not same and not foreign else None


async def prefetch(client: httpx.AsyncClient, store: Store, trace_id: str, poi_name: str) -> Evidence:
    """Search the POI name; below the floor, TMAP POI; else no_evidence. No query rewrite for a place name."""
    got = await search(client, store, trace_id, query=poi_name, domain_tag=None, top_k=3, attempt="initial", endpoint="prefetch")
    if got.passages:
        return evidence_of(got, got.passages, "rag", "found", ["initial"])
    if not retry_enabled():
        return evidence_of(got, [], "none", "no_evidence", ["initial"])
    pois = await tmap_pois(client, store, trace_id, poi_name)
    return evidence_of(got, pois, "tmap", "found_after_retry", ["initial", "tmap"]) if pois else evidence_of(got, [], "none", "no_evidence", ["initial", "tmap"])


async def qa(client: httpx.AsyncClient, store: Store, trace_id: str, *, query: str, domain_tag: str | None, top_k: int, poi_category: str | None,
             scope: place_index.Match | None = None, question: str | None = None) -> Evidence:
    """With a scope (a revalidated match), the in-scope check first; only when no passage backs the query, the unscoped path.
    With `question` (contract v2.8.0), `query` is what is searched and rewritten, and `question` decides which passages are evidence
    and whether TMAP is asked, so a previous answer carried in `query` does not answer an unrelated follow-up."""
    def judged(passages: list[Passage]) -> list[Passage]:
        return accepted(question, passages) if question else passages

    checked, attempts = None, []
    if scope is not None and scope.rule != "none":
        b = await backing(client, store, trace_id, scope, query, attempt="scoped", endpoint="qa", now=question)
        if b.passages:
            return evidence_of(b.retrieval, b.passages, "rag", "found", ["scoped"], scoped_check=b.verdict())
        checked, attempts = b.verdict(), ["scoped"]
    got = await search(client, store, trace_id, query=query, domain_tag=domain_tag, top_k=top_k, attempt="initial", endpoint="qa")
    attempts.append("initial")
    if passages := judged(got.passages):
        return evidence_of(got, passages, "rag", "found", attempts, scoped_check=checked)
    if not retry_enabled():
        return evidence_of(got, [], "none", "no_evidence", attempts, scoped_check=checked)
    attempts.append("rewrite")
    if rewritten := await rewrite(client, store, trace_id, query):
        again = await search(client, store, trace_id, query=rewritten, domain_tag=domain_tag, top_k=top_k, attempt="rewrite", endpoint="qa")
        if passages := judged(again.passages):
            return evidence_of(got, passages, "rag", "found_after_retry", attempts, scoped_check=checked)
    asked = question or query
    if is_location_query(asked, poi_category):
        attempts.append("tmap")
        if pois := await tmap_pois(client, store, trace_id, tmap_keyword(asked)):
            return evidence_of(got, pois, "tmap", "found_after_retry", attempts, scoped_check=checked)
    return evidence_of(got, [], "none", "no_evidence", attempts, scoped_check=checked)
