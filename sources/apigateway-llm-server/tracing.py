"""In-memory request records and Langfuse export: every record is sanitized on write, so reads never see secrets or PII."""

import asyncio
import hashlib
import json
import os
import re
import time
import uuid
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

import pii

REDACTED = "[REDACTED_CREDENTIAL]"
MASKED_PII = "[MASKED_PII]"
SECRET_ENV_VARS = ("TMAP_APP_KEY", "CENTRAL_LLM_API_KEY", "BASE_LLM_API_KEY", "QDRANT_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
CREDENTIAL_KEYS = ("appkey", "app_key", "api_key", "apikey", "authorization", "secret", "password", "bearer", "credential", "token_secret")
PII_KEYS = frozenset({"user_profile", "raw_profile", "driver_name", "phone", "email", "address"})


# T-165: identifiers in the shapes the app mints (TraceId, SpanId, SessionId "drive-%016x") and the gateway's uuid4().hex[:16];
# a random hex run can look like a phone number, and a masked copy would split one trace or session in two
ID_KEYS = frozenset({"trace_id", "span_id", "parent_span_id", "session_id", "gateway.trace_id", "session.id", "langfuse.session.id"})
ID_SHAPE = re.compile(r"(?:drive-)?[0-9a-f]{16}|[0-9a-f]{32}")


def _secret_values() -> list[str]:
    return [v for name in SECRET_ENV_VARS if len(v := os.getenv(name, "").strip()) >= 8]


IPV4 = r"(?:(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])"
# T-156 (ADR-067 class C): where the gateway's own hosts and files are, never a public address; an IP-literal, localhost,
# single-label or .local/.lan/.internal host is internal, any other dotted host (apis.openapi.sk.com, cloud.langfuse.com) public
INFRA_MASKS = (
    (re.compile(r"\b(?:https?|wss?)://(?:localhost|" + IPV4 + r"|[A-Za-z0-9.-]+\.(?:local|lan|internal|home|corp|localdomain)|[A-Za-z0-9-]+)"
                r"(?::[0-9]{1,5})?(?=[/?#\s\"'<>),]|$)[^\s\"'<>]*?(?=[.,;:!?)]?(?:[\s\"'<>]|$))", re.I), "[MASKED_URL]"),
    (re.compile(r"(?<![0-9.])" + IPV4 + r"(?::[0-9]{1,5})?(?![0-9.])"), "[MASKED_IP]"),
    (re.compile(r"(?:/home/|/Users/|/mnt/[a-z]/Users/|\b[A-Za-z]:\\Users\\)[^\s\"'<>]+"), "[MASKED_PATH]"),
)


def sanitize(data: Any) -> Any:
    secrets = _secret_values()

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                key = str(k).lower()
                if any(p in key for p in CREDENTIAL_KEYS):
                    out[k] = REDACTED
                elif key in PII_KEYS:
                    out[k] = MASKED_PII
                elif key in ID_KEYS and isinstance(v, str) and ID_SHAPE.fullmatch(v):
                    out[k] = v
                else:
                    out[k] = walk(v)
            return out
        if isinstance(value, list | tuple):
            return [walk(v) for v in value]
        if isinstance(value, str):
            for secret in secrets:
                value = value.replace(secret, REDACTED)
            value = pii.mask(value)
            for pattern, token in INFRA_MASKS:
                value = pattern.sub(token, value)
        return value

    return walk(data)


Kind = Literal["tmap_call", "rag_retrieval", "llm_call", "client_event", "qa_call", "prefetch_call"]
# T-156: the span a new span hangs under and the drive's session, set per request (main.trace_context) and by each open span
PARENT: ContextVar[str | None] = ContextVar("parent_span_id", default=None)
SESSION: ContextVar[str | None] = ContextVar("session_id", default=None)
PAYLOAD_MAX_CHARS = 8000
# what an app span may carry; everything else is dropped
APP_SPANS = frozenset({"app.trigger", "app.route", "app.query_rewrite", "app.central_qa", "app.rag_prefetch", "app.dedup_check", "app.cache_lookup",
                       "app.inference", "app.sanitize", "app.translation", "app.tts"})
LOCATION_TIME = frozenset({"location.start", "location.destination", "location.lat", "location.lon", "time.local"})  # shown, never masked (ADR-067)
APP_ATTRIBUTES = LOCATION_TIME | {
    "engine", "latency_ms", "tokens.input", "tokens.output", "chars.input", "chars.output", "rewrite.applied", "rewrite.intent",
    *(f"pii.removed.{k}" for k in ("email", "phone", "rrn", "account", "digits")), "utterance.within_limit", "cache.hit", "prompt.template",
    "prompt.version", "prompt.hash", "session.id", "device.os_version", "device.model", "translation.layer", "translation.lines",
    "translation.refused_lines", "translation.gate_reasons", "translation.fallback_ko", "output.kind", "tts.utterances", "tts.read", "tts.play_ms",
    "tts.end", "tts.held"}
APP_PAYLOAD = frozenset({"input", "output", "intent", "refined_template", "prompt", "utterances", "destination_context"})
# T-165: what of a client event is kept on the timeline beside its span; free text (input, output, metadata.detail) is not
EVENT_FIELDS = ("trace_id", "session_id", "event_type", "stage", "status", "source", "duration_ms", "span_id", "parent_span_id", "name", "start_ms", "end_ms")
EVENT_METADATA = ("stage_index", "ts_ms")
# T-165: Langfuse observation input/output of an app span: its payload keys by side (a lone input or output stays as it was)
APP_IO = {"input": ("input", "prompt", "intent"), "output": ("output", "refined_template", "utterances", "destination_context")}
APP_STATUS = {"COMPLETED": "ok", "FAILED": "error", "SKIPPED": "skipped", "WAITING": "running", "PROCESSING": "running"}


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def payload_enabled() -> bool:
    """OBS_PAYLOAD_ENABLED: stage contents in spans (ADR-067 supplement 1). Unset: on in dev, off in prod, since :8000 has no login."""
    value = os.getenv("OBS_PAYLOAD_ENABLED", "").strip().lower()
    return value == "true" if value in ("true", "false") else os.getenv("MODEL_DEPLOY_ENV", "dev").strip().lower() != "prod"


def capped(value: Any) -> tuple[Any, bool]:
    """Every string cut to PAYLOAD_MAX_CHARS; True when anything was cut."""
    if isinstance(value, str):
        return value[:PAYLOAD_MAX_CHARS], len(value) > PAYLOAD_MAX_CHARS
    if isinstance(value, dict):
        pairs = {k: capped(v) for k, v in value.items()}
        return {k: v for k, (v, _) in pairs.items()}, any(cut for _, cut in pairs.values())
    if isinstance(value, list | tuple):
        items = [capped(v) for v in value]
        return [v for v, _ in items], any(cut for _, cut in items)
    return value, False


class Span:
    """An open span. set() and io() sanitize what they store; a failure that returns rather than raises calls fail()."""

    def __init__(self, rec: dict) -> None:
        self.rec = rec

    @property
    def attributes(self) -> dict:
        """Written directly only by T-154 progress counters; the span sanitizes all attributes again when it ends."""
        return self.rec["attributes"]

    def set(self, **attributes: Any) -> None:
        self.rec["attributes"].update(sanitize(attributes))

    def fail(self, status: Literal["error", "cancelled"] = "error") -> None:
        self.rec["status"] = status

    def io(self, **parts: Any) -> None:
        """Stage input and/or output, masked and capped; nothing is kept while OBS_PAYLOAD_ENABLED is off."""
        if not payload_enabled():
            return
        clean, cut = capped(sanitize(parts))
        payload = self.rec["payload"] or {"input": None, "output": None, "truncated": False}
        self.rec["payload"] = {**payload, **clean, "truncated": payload["truncated"] or cut}


class Store:
    """One record stream; a trace is every record sharing a trace_id, in arrival order."""

    # shortcut: aggregates cover the retained window (maxlen records), move to a DB when usage must survive restarts.
    def __init__(self, maxlen: int = 1000, span_maxlen: int = 5000) -> None:
        self.records: deque[dict] = deque(maxlen=maxlen)
        # T-156: its own window, so ~8 spans per /qa do not push out the records.
        # shortcut: payloads stay in memory (5,000 spans, strings capped at 8,000 chars); move to a store with a TTL if it grows
        self.spans: deque[dict] = deque(maxlen=span_maxlen)

    def record(self, kind: Kind, trace_id: str, data: dict) -> dict:
        clean = sanitize({**data, "kind": kind, "trace_id": trace_id, "recorded_at": time.time()})
        self.records.append(clean)
        return clean

    @contextmanager
    def span(self, trace_id: str, name: str, **attributes: Any) -> Iterator[Span]:
        """One processing stage (T-154, T-156): stored when it starts and updated in place, so a running request is readable,
        under the span open in this context (or the request's traceparent parent). Never thinking text (ADR-066)."""
        rec = {"span_id": uuid.uuid4().hex[:16], "parent_span_id": PARENT.get(), "trace_id": trace_id, "session_id": SESSION.get(), "name": name,
               "source": "gateway", "start_ms": now_ms(), "end_ms": None, "status": "running", "attributes": sanitize(attributes), "payload": None}
        self.spans.append(rec)
        token = PARENT.set(rec["span_id"])
        try:
            yield Span(rec)
        except asyncio.CancelledError:
            rec["status"] = "cancelled"
            raise
        except Exception:
            rec["status"] = "error"
            raise
        finally:
            PARENT.reset(token)
            rec["attributes"] = sanitize(rec["attributes"])
            rec["end_ms"] = now_ms()
            rec["status"] = "ok" if rec["status"] == "running" else rec["status"]

    def app_span(self, event: dict, session_id: str | None) -> dict | None:
        """An app stage sent to /api/v1/trace-event (contract v2.5.0): allowed names, attribute and payload keys only, scalar values only.
        The same span sent again (WAITING, then COMPLETED) is updated in place."""
        if not event.get("span_id") or event.get("name") not in APP_SPANS:
            return None
        # shortcut: a linear scan of the span window, fine at 5,000; index by (trace, span) if the window grows
        rec = next((s for s in self.spans if s["source"] == "app" and s["trace_id"] == event["trace_id"] and s["span_id"] == event["span_id"]), None)
        if rec is None:
            rec = {"span_id": event["span_id"], "parent_span_id": event.get("parent_span_id"), "trace_id": event["trace_id"], "session_id": session_id,
                   "name": event["name"], "source": "app", "start_ms": event.get("start_ms") or now_ms(), "end_ms": None, "status": "running",
                   "attributes": {}, "payload": None}
            self.spans.append(rec)
        status = APP_STATUS[event["status"]]
        rec.update(status=status, end_ms=event.get("end_ms") or rec["end_ms"] or (None if status == "running" else now_ms()))  # ended without end_ms: on arrival
        span = Span(rec)
        span.set(**{k: v for k, v in event.get("attributes", {}).items() if k in APP_ATTRIBUTES and isinstance(v, str | int | float)})
        if parts := {k: v for k, v in (event.get("payload") or {}).items() if k in APP_PAYLOAD}:
            span.io(**parts)
        return rec

    def subtree(self, trace_id: str, span_id: str | None) -> list[dict]:
        """A span and everything under it in start order (the whole trace when span_id is None), for one Langfuse export."""
        mine = [s for s in self.spans if s["trace_id"] == trace_id]
        if span_id is None:
            return mine
        keep = {span_id}
        for s in mine:  # parents open before their children, so one pass in start order finds every descendant
            if s["parent_span_id"] in keep:
                keep.add(s["span_id"])
        return [s for s in mine if s["span_id"] in keep]

    def rag_origin(self, chunk: str) -> str | None:
        """trace_id of the latest prefetch that returned this chunk, None if the client supplied it."""
        return next((r["trace_id"] for r in reversed(self.records) if r["kind"] == "rag_retrieval" and chunk in r["chunks"]), None)

    def reset(self) -> None:
        self.records.clear()
        self.spans.clear()

    def progress(self, trace_id: str) -> dict:
        """What one question has recorded so far: searches, rewrites, the answer call and its spans."""
        kinds = {"rag_retrievals": "rag_retrieval", "llm_calls": "llm_call", "qa_calls": "qa_call"}
        records = [r for r in self.records if r["trace_id"] == trace_id]
        return {name: [r for r in records if r["kind"] == kind] for name, kind in kinds.items()} | {
            "spans": self.subtree(trace_id, None), "langfuse_url": langfuse_url(trace_id) if records else None}


class NoOpTracer:
    """Used when LANGFUSE_* is unset: tracing silently does nothing."""

    async def trace(self, *args: Any, **kwargs: Any) -> bool:
        return False

    async def generation(self, *args: Any, **kwargs: Any) -> bool:
        return False

    async def spans(self, *args: Any, **kwargs: Any) -> bool:
        return False


def otlp_trace_id(trace_id: str) -> str:
    """OTLP needs 32 lowercase hex chars: a 32-hex X-Trace-Id is kept, anything else is hashed (stable per X-Trace-Id)."""
    return trace_id.lower() if re.fullmatch(r"[0-9a-fA-F]{32}", trace_id) else hashlib.sha256(trace_id.encode()).hexdigest()[:32]


def _root_span_id(trace_id: str) -> str:
    return hashlib.sha256(f"root:{trace_id}".encode()).hexdigest()[:16]  # derivable, so generation spans find their parent


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


@dataclass(frozen=True)
class Sink:
    url: str
    auth: tuple[str, str] | None = field(default=None, repr=False)


class OtlpTracer:
    """OTLP/HTTP JSON span exporter to every configured sink: Langfuse (/api/public/otel/v1/traces, Basic pk:sk; the legacy
    /api/public/ingestion is 410 Gone since 2026-11-16) and/or an OpenTelemetry collector (-> Tempo).

    One span per call: trace() is the root span of the request, generation() a child generation span; both carry the
    gateway X-Trace-Id as gateway.trace_id and live in the OTLP trace derived from it. Sinks are sent the same bytes
    concurrently and fail independently. Returns True only if every sink accepted the span. Never raises.
    """

    def __init__(self, client: httpx.AsyncClient, sinks: list[Sink]) -> None:
        self.client, self.sinks = client, sinks

    async def _post(self, sink: Sink, content: bytes) -> bool:
        try:
            resp = await self.client.post(sink.url, content=content, headers={"content-type": "application/json"}, auth=sink.auth, timeout=5.0)
            return resp.status_code == 200 and not (resp.json() or {}).get("partialSuccess", {}).get("rejectedSpans")
        except (httpx.HTTPError, ValueError):
            return False

    async def _send(self, spans: list[dict]) -> bool:
        resource = {"attributes": [{"key": "service.name", "value": {"stringValue": "apigateway-llm-server"}}]}
        body = {"resourceSpans": [{"resource": resource, "scopeSpans": [{"scope": {"name": "apigateway-llm-server"}, "spans": spans}]}]}
        content = json.dumps(body, ensure_ascii=False).encode()
        return all(await asyncio.gather(*(self._post(sink, content) for sink in self.sinks)))

    async def _export(self, trace_id: str, *, name: str, attrs: dict[str, Any], root: bool, duration_ms: float, error: str | None) -> bool:
        end = time.time_ns()
        span = {
            "traceId": otlp_trace_id(trace_id),
            "spanId": _root_span_id(trace_id) if root else uuid.uuid4().hex[:16],
            "name": name,
            "kind": 1,
            "startTimeUnixNano": str(end - int(duration_ms * 1_000_000)),
            "endTimeUnixNano": str(end),
            "attributes": _attributes({**attrs, "gateway.trace_id": trace_id}),
            "status": {"code": 2, "message": sanitize(error)} if error else {"code": 1},
        }
        if not root:
            span["parentSpanId"] = _root_span_id(trace_id)
        return await self._send([span])

    async def trace(self, trace_id: str, name: str, input: Any, output: Any, metadata: dict | None = None, *, duration_ms: float = 0.0, error: str | None = None) -> bool:
        attrs = trace_attributes(name, input, output, metadata)
        if error:
            attrs["langfuse.observation.level"] = "ERROR"
        return await self._export(trace_id, name=name, attrs=attrs, root=True, duration_ms=duration_ms, error=error)

    async def generation(
        self, trace_id: str, name: str, *, model: str, input: Any, output: Any, prompt_tokens: int = 0, completion_tokens: int = 0,
        metadata: dict | None = None, duration_ms: float = 0.0, error: str | None = None,
    ) -> bool:
        attrs = generation_attributes(model, input, output, prompt_tokens, completion_tokens)
        attrs |= {f"langfuse.observation.metadata.{k}": v for k, v in (metadata or {}).items()}
        if error:
            attrs["langfuse.observation.level"] = "ERROR"
        return await self._export(trace_id, name=name, attrs=attrs, root=False, duration_ms=duration_ms, error=error)

    async def spans(self, recs: list[dict], extra: dict[str, dict] | None = None, errors: dict[str, str] | None = None) -> bool:
        """Store spans (T-156) in one export under their own span_id and parent_span_id. extra adds Langfuse attributes by span_id (the request's trace input and output, the prompt of a generation);
        errors gives a span still running at export its failure. Never raises."""
        if not recs:
            return False
        return await self._send([_otlp_span(r, (extra or {}).get(r["span_id"], {}), (errors or {}).get(r["span_id"])) for r in recs])


GENERATIONS = frozenset({"gw.central_llm", "gw.query_rewrite"})


def trace_attributes(name: str, input: Any, output: Any, metadata: dict | None = None) -> dict[str, Any]:
    attrs = {"langfuse.trace.name": name, "langfuse.trace.input": input, "langfuse.trace.output": output,
             "langfuse.observation.input": input, "langfuse.observation.output": output}
    return attrs | {f"langfuse.trace.metadata.{k}": v for k, v in (metadata or {}).items()}


def generation_attributes(model: str | None, input: Any, output: Any, prompt_tokens: int = 0, completion_tokens: int = 0) -> dict[str, Any]:
    return {"langfuse.observation.type": "generation", "langfuse.observation.model.name": model, "gen_ai.request.model": model,
            "langfuse.observation.input": input, "langfuse.observation.output": output if output is not None else "",
            "langfuse.observation.usage_details": {"input": prompt_tokens, "output": completion_tokens}}


def _attributes(attrs: dict[str, Any]) -> list[dict]:
    return [{"key": k, "value": {"stringValue": _text(v)}} for k, v in sanitize(attrs).items() if v is not None]


def observed(payload: dict, keys: tuple[str, ...]) -> Any:
    present = {k: payload[k] for k in keys if payload.get(k) is not None}
    return present[keys[0]] if list(present) == [keys[0]] else present or None


def timeline_event(body: dict) -> dict:
    """A client event as the timeline keeps it: fixed fields and numeric metadata only (T-165); the span carries the rest, filtered."""
    metadata = {k: v for k in EVENT_METADATA if isinstance(v := (body.get("metadata") or {}).get(k), int | float) and not isinstance(v, bool)}
    return {k: body[k] for k in EVENT_FIELDS if k in body} | {"metadata": metadata}


def _otlp_span(rec: dict, extra: dict[str, Any], error: str | None) -> dict:
    a = rec["attributes"]
    attrs = {**a, "gateway.trace_id": rec["trace_id"], "span.source": rec["source"]}
    if rec["session_id"]:
        # on every span: with a traceparent the request span is not the trace root; session.id is the OTel name (T-156 condition 1)
        attrs["langfuse.session.id"] = attrs["session.id"] = rec["session_id"]
    payload = rec["payload"] or {}
    if rec["name"] in GENERATIONS and a.get("model.version"):  # no model configured: nothing was generated, a plain error span
        out = payload.get("output")  # gw.central_llm keeps {"text": ...}; gw.query_rewrite {"rewritten", "used"}, which T-165 found missing in Langfuse
        attrs |= generation_attributes(a.get("model.version"), payload.get("input"), out.get("text", out) if isinstance(out, dict) else out,
                                       a.get("tokens.input") or 0, a.get("tokens.output") or 0)
    else:
        attrs |= {f"langfuse.observation.{side}": v for side, keys in APP_IO.items() if (v := observed(payload, keys)) is not None}
    attrs |= extra
    failed = error or (rec["status"] in ("error", "cancelled") and (a.get("error.kind") or rec["status"]))
    if failed:
        attrs["langfuse.observation.level"] = "ERROR"
    span = {"traceId": otlp_trace_id(rec["trace_id"]), "spanId": rec["span_id"], "name": rec["name"], "kind": 1,
            "startTimeUnixNano": str(rec["start_ms"] * 1_000_000), "endTimeUnixNano": str((rec["end_ms"] or now_ms()) * 1_000_000),
            "attributes": _attributes(attrs), "status": {"code": 2, "message": sanitize(failed)} if failed else {"code": 1}}
    if rec["parent_span_id"]:
        span["parentSpanId"] = rec["parent_span_id"]
    return span


def langfuse_url(trace_id: str) -> str | None:
    """The trace's page in the Langfuse UI; None when nothing is sent there or LANGFUSE_PROJECT_ID is unset."""
    settings, project = langfuse_settings(), os.getenv("LANGFUSE_PROJECT_ID", "").strip()
    return f"{settings[0].rstrip('/')}/project/{project}/traces/{otlp_trace_id(trace_id)}" if settings and project else None


def langfuse_settings() -> tuple[str, str, str] | None:
    host = os.getenv("LANGFUSE_HOST", "").strip() or os.getenv("LANGFUSE_BASE_URL", "").strip()
    public_key, secret_key = (os.getenv(n, "").strip() for n in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"))
    return (host, public_key, secret_key) if host and public_key and secret_key else None


def make_tracer(client: httpx.AsyncClient) -> OtlpTracer | NoOpTracer:
    sinks = []
    if settings := langfuse_settings():
        host, public_key, secret_key = settings
        sinks.append(Sink(f"{host.rstrip('/')}/api/public/otel/v1/traces", (public_key, secret_key)))
    if collector := os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "").strip():  # full URL, e.g. http://localhost:4318/v1/traces
        sinks.append(Sink(collector))
    return OtlpTracer(client, sinks) if sinks else NoOpTracer()
