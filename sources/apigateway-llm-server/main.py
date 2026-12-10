"""apigateway-llm-server: Zero-PII RAG prefetch, TMAP proxy, central LLM fallback, tracing."""

import asyncio
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

import corpus
import destination
import evidence
import examples
import llm
import pii
import place_index
import rag
import tmap
import ui
from qa import service as qa_service
from qa.model_client import EndpointConfig, connection_state, deploy_env
from schemas import ClientEvent, FallbackRequest, PrefetchRequest, QaRequest, RouteRequest
from tracing import (
    PARENT,
    SESSION,
    Span,
    Store,
    langfuse_settings,
    make_tracer,
    sanitize,
    timeline_event,
    trace_attributes,
)

load_dotenv()
store = Store()
TRACE_ID = re.compile(r"[A-Za-z0-9._:-]{1,64}")
TRACEPARENT = re.compile(r"00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with httpx.AsyncClient(timeout=10.0) as client:
        app.state.http = client
        corpus.LAST = await corpus.check(client)  # T-077: index, chunks and Qdrant must name one corpus_version
        corpus.log(corpus.LAST)
        yield


app = FastAPI(title="Gemma4 On-Device API Gateway", version="1.0.0", lifespan=lifespan)


def http_client(request: Request) -> httpx.AsyncClient:
    return request.app.state.http


Http = Annotated[httpx.AsyncClient, Depends(http_client)]


@app.middleware("http")
async def trace_context(request: Request, call_next):
    """Contract v2.5.0: the trace is traceparent's (its span the parent of this request's span), else X-Trace-Id, else a new one;
    X-Session-Id tags every span of the request. A malformed header is ignored."""
    parent = TRACEPARENT.fullmatch(request.headers.get("traceparent", "").strip())
    supplied, session = request.headers.get("x-trace-id", ""), request.headers.get("x-session-id", "")
    if parent and parent[1].strip("0") and parent[2].strip("0"):  # W3C: all-zero IDs are invalid
        request.state.trace_id = parent[1]
        PARENT.set(parent[2])
    else:
        request.state.trace_id = supplied if TRACE_ID.fullmatch(supplied) else uuid.uuid4().hex[:16]
    SESSION.set(session if TRACE_ID.fullmatch(session) else None)
    response = await call_next(request)
    response.headers["X-Trace-Id"] = request.state.trace_id
    return response


def current_trace_id(request: Request) -> str:
    return request.state.trace_id


TraceId = Annotated[str, Depends(current_trace_id)]


@app.exception_handler(tmap.TmapError)
async def tmap_error(_: Request, exc: tmap.TmapError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": sanitize(exc.detail)})


@app.get("/health")
async def health() -> dict:
    return readiness()


def readiness() -> dict:
    """Liveness stays "ok"; the flags only say which integrations are configured, never their values."""
    return {
        "status": "ok",
        "model_deploy_env": deploy_env(),
        "tmap_configured": tmap.app_key() is not None,
        "qdrant_configured": rag.QdrantConfig.from_env() is not None,
        "central_llm_configured": EndpointConfig.from_env() is not None,
        "langfuse_configured": langfuse_settings() is not None,
        "corpus_consistent": corpus.LAST.consistent if corpus.LAST else None,
    }


async def until_hang_up[T](request: Request, work: Awaitable[T]) -> T | None:
    """ADR-032: runs work until the client hangs up, then cancels it (an in-flight central LLM request is closed) and returns None.
    The LAN host serves one generation at a time, so a request nobody waits for would hold up the next one."""

    async def hang_up() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    task, watcher = asyncio.ensure_future(work), asyncio.ensure_future(hang_up())
    try:
        await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        watcher.cancel()
        if not task.done():
            task.cancel()
            await asyncio.wait({task})
    return None if task.cancelled() else task.result()


async def hung_up(client: httpx.AsyncClient, kind: str, tid: str, request: dict, t0: float, root: Span) -> Response:
    """The cut call as it ended: not answered, client gone (499, nginx's 'client closed request'); nobody reads the response."""
    latency_ms = round((time.perf_counter() - t0) * 1000)
    detail = "client closed the connection; the gateway cancelled the call (ADR-032)"
    store.record(kind, tid, {**request, "status": 499, "error": "client_disconnected", "detail": detail, "latency_ms": latency_ms})
    root.fail("cancelled")
    root_id = root.rec["span_id"]
    await make_tracer(client).spans(store.subtree(tid, root_id), {root_id: trace_attributes(kind.removesuffix("_call"), request, {})},
                                    {root_id: f"client_disconnected: {detail}"})
    return Response(status_code=499)


def without_pii[R: BaseModel](req: R, name: str, tid: str, optional: str | None = None) -> tuple[R, dict[str, int]]:
    """Second line behind the app's scrubPii (ADR-050): PII the app missed is removed before search, the central LLM, TMAP,
    Langfuse and the trace see the text; the trace keeps only counts by kind. Nothing left to search is a 422.
    `optional` names a second field scrubbed the same way, which becomes None when nothing is left of it."""
    raw = getattr(req, name)
    with store.span(tid, "gw.query_normalize") as span:
        got = pii.scrub(raw)
        update, removed = {name: got.text}, dict(got.removed)
        seen, kept = {"query": pii.marked(raw)}, {"query": got.text}
        if optional and (extra := getattr(req, optional)) is not None:
            other = pii.scrub(extra)
            update[optional] = kept[optional] = other.text or None
            seen[optional] = pii.marked(extra)
            for kind, n in other.removed.items():
                removed[kind] = removed.get(kind, 0) + n
        span.set(**{f"pii.removed.{pii.SHORT[k]}": n for k, n in removed.items()}, **{"ctx.chars_in": len(raw), "ctx.chars_out": len(got.text)})
        span.io(input=seen, output=kept)
        if not got.text:
            raise HTTPException(status_code=422, detail="개인정보를 지우면 남는 검색어가 없습니다.")
    return req.model_copy(update=update), removed


@app.post("/api/v1/prefetch", response_model=None)
async def prefetch(req: PrefetchRequest, request: Request, client: Http, tid: TraceId, background: BackgroundTasks) -> Response | dict:
    t0 = time.perf_counter()
    with store.span(tid, "gw.prefetch") as root:
        req, removed = without_pii(req, "poi_name", tid)
        root.set(**{"location.destination": req.poi_name})
        body = await until_hang_up(request, destination_prefetch(req, client, tid, removed))
        if body is None:
            return await hung_up(client, "prefetch_call", tid, {"poi_name": req.poi_name, "poi_category_requested": req.poi_category}, t0, root)
        root.set(**{"http.status": 200})
    root_id = root.rec["span_id"]  # after the response, so the briefing never waits on Langfuse
    background.add_task(make_tracer(client).spans, store.subtree(tid, root_id), {root_id: trace_attributes("prefetch", req.model_dump(), body)})
    return body


async def destination_prefetch(req: PrefetchRequest, client: httpx.AsyncClient, tid: str, pii_removed: dict[str, int]) -> dict:
    """Contract v2.2.0: with a known poi_category, the destination briefing (destination.py); otherwise, or when nothing in
    the matched scope is tagged, v2.1.0 (real search -> relevance floor -> TMAP POI -> no_evidence). context and citations share one order."""
    try:
        index, index_error = place_index.latest(), None
    except place_index.IndexCorrupt as exc:
        index, index_error = None, str(exc)
    briefing = await destination.brief(client, store, tid, req.poi_name, req.poi_category, index) if req.poi_category else destination.Briefing(place_index.Match("none"))
    if briefing.passages:
        passages, source_type, status, attempts = briefing.passages, "rag", "found", ["destination"]
    else:
        found = await evidence.prefetch(client, store, tid, req.poi_name)
        passages, source_type, status, attempts = found.passages, found.source_type, found.status, found.attempts
    citations = [evidence.cited(p, source_type) for p in passages]
    corpus_version = corpus.searched()
    store.record("prefetch_call", tid, {
        "poi_name": req.poi_name, "pii_removed": pii_removed, "poi_category_requested": req.poi_category, "retrieval_status": status, "source_type": source_type, "attempts": attempts,
        "citations": [evidence.citation(p, source_type) for p in passages], "match": briefing.match.public(), "match_reason": briefing.match.reason or index_error,
        "destination_context": briefing.destination_context, "suggestion_checks": briefing.checks, "destination_context_check": briefing.context_check, "model_version": briefing.model_version, "corpus_version": corpus_version,
        "corpus_warning": corpus.warning(),
    })
    return {"poi_name": req.poi_name, "context": [p.text for p in passages], "citations": citations, "retrieval_status": status, "privacy_guaranteed": True,
            "trace_id": tid, "match": briefing.match.public(), "destination_context": briefing.destination_context, "suggestions": briefing.suggestions,
            "model_version": briefing.model_version, "corpus_version": corpus_version}


@app.get("/api/v1/place-index")
def place_category_index(version: Annotated[int | None, Query(ge=1)] = None, if_none_match: Annotated[str | None, Header()] = None) -> Response:
    """Contract v2.2.0 (ADR-017): the index file's bytes as written, ETag = sha256, 304 when the app already holds them."""
    store_ = place_index.index_store()
    try:
        entry = store_.entry(version)
        if entry is None:
            raise HTTPException(status_code=404, detail="장소 카테고리 인덱스가 없거나 해당 버전이 없습니다.")
        etag = f'"{entry.sha256}"'
        headers = {"ETag": etag, "X-Index-Version": str(entry.version)}
        if if_none_match and etag in [t.strip() for t in if_none_match.split(",")]:
            return Response(status_code=304, headers=headers)
        return Response(content=store_.read(entry), media_type="application/json", headers=headers)
    except place_index.IndexCorrupt as exc:
        raise HTTPException(status_code=500, detail=f"장소 카테고리 인덱스 손상: {exc}") from exc


@app.post("/api/v1/route")
async def route(req: RouteRequest, client: Http, tid: TraceId) -> dict:
    app_key = tmap.app_key()
    if app_key is None:
        raise HTTPException(status_code=503, detail="TMAP_APP_KEY가 설정되지 않았습니다.")
    return {**await tmap.route(client, store, app_key, req.start_name, req.end_name, req.session_id, tid), "trace_id": tid}


@app.post("/api/v1/llm/fallback")
async def llm_fallback(req: FallbackRequest, client: Http, tid: TraceId) -> dict:
    url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate").strip()
    model = os.getenv("OLLAMA_MODEL", "gemma4:e4b").strip()
    t0 = time.perf_counter()
    result, processing = await llm.brief(client, req, url, model)
    store.record("llm_call", tid, {
        "phase": req.phase,
        "input": {
            "context": [{"text": c, "rag_trace_id": store.rag_origin(c)} for c in req.context],
            "delivered_summaries": list(dict.fromkeys(req.delivered_summaries)),
            "voice_query": req.voice_query,
        },
        **processing,
        "output": result["briefing"],
        "source": result["source"],
        "model": result["model"],
        "usage": result["usage"],
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    })
    return {**result, "trace_id": tid}


@app.post("/api/v1/trace-event")
async def trace_event(event: ClientEvent, client: Http, background: BackgroundTasks) -> dict:
    body = event.model_dump()
    session = SESSION.get() or (event.session_id if event.session_id != "default-session" and TRACE_ID.fullmatch(event.session_id) else None)
    if (span := store.app_span(body, session)) and span["status"] != "running":  # to Langfuse once it ends, after the response
        background.add_task(make_tracer(client).spans, [{**span, "attributes": dict(span["attributes"])}])
    # the span fields live on the span, filtered; kept on the event they would bypass the allowlist and OBS_PAYLOAD_ENABLED
    return {"ok": True, "event": store.record("client_event", event.trace_id, timeline_event(body))}


@app.get("/api/central-llm")
async def central_llm_state(client: Http) -> dict:
    """T-140 real requests' results + T-150 probe of the host (a model-list GET kept 60 s); never traced or counted as LLM usage."""
    return await connection_state(client)


@app.post("/api/v1/qa")
async def qa(req: QaRequest, request: Request, client: Http, tid: TraceId) -> Response:
    t0 = time.perf_counter()
    with store.span(tid, "gw.qa") as root:
        req, removed = without_pii(req, "query", tid, optional="question")
        answered = await until_hang_up(request, qa_service.answer(req, client=client, tracer=make_tracer(client), store=store, trace_id=tid, pii_removed=removed))
        if answered is None:
            return await hung_up(client, "qa_call", tid, {"query": req.query, "question": req.question}, t0, root)
        status, body = answered
        root.set(**{"http.status": status})
        if status != 200:
            root.fail()
    return JSONResponse(status_code=status, content=body)


@app.get("/api/qa/examples")
async def qa_examples(client: Http) -> dict:
    """T-140: example questions for the /qa page that the current corpus backs (training split only, ADR-015)."""
    return await examples.pick(client)


@app.get("/api/qa/progress")
async def qa_progress(trace_id: str) -> dict:
    """The steps recorded so far for one question, read by the /qa page while it waits."""
    return store.progress(trace_id)


@app.get("/qa", response_class=HTMLResponse, include_in_schema=False)
async def qa_page() -> HTMLResponse:
    return ui.page("qa")


@app.get("/ui/assets/{name}", include_in_schema=False)
def ui_asset(name: str) -> Response:
    return ui.asset(name)
