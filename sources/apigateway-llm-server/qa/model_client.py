"""Central LLM (Qwen3-14B SFT tutor endpoint) client. Never raises: returns Completion or a Failure whose kind callers branch on."""

import asyncio
import json
import math
import os
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Literal

import httpx

from qa.context_prompt import DEFAULT_BUDGET, Budget
from tracing import REDACTED

THINK = re.compile(r"<think>.*?(</think>|$)", re.S)  # Qwen3/Gemma thinking blocks inside content
FailureKind = Literal["not_configured", "timeout", "unreachable", "upstream_status", "bad_response"]
DeployEnv = Literal["dev", "prod"]
# {PREFIX}_THINKING_OFF -> request fields that stop Qwen3 thinking; Ollama /v1 honours only reasoning_effort (not think:false or /no_think)
THINKING_OFF = {
    "": {},
    "reasoning_effort": {"reasoning_effort": "none"},
    "chat_template_kwargs": {"chat_template_kwargs": {"enable_thinking": False}},  # vLLM, which may reject reasoning_effort "none"
}


def deploy_env() -> DeployEnv:
    """Returns 'prod' when MODEL_DEPLOY_ENV=prod, otherwise safely defaults to 'dev'."""
    val = os.getenv("MODEL_DEPLOY_ENV", "dev").strip().lower()
    return "prod" if val == "prod" else "dev"


@dataclass(frozen=True)
class EndpointConfig:
    # shortcut: assumes an OpenAI-compatible /v1/chat/completions endpoint (vLLM default); confirm when the tutor endpoint ships.
    url: str
    model: str
    api_key: str = field(default="", repr=False)
    revision: str = ""
    timeout_s: float = 60.0
    # T-077: a host that never answers (SYN dropped) should fail fast, not after timeout_s. Measured: connects take <= 26 ms
    # (local Ollama 0.2-1 ms, TMAP TCP+TLS 14-26 ms); 5 s still allows two Linux SYN retransmits (at 1 s and 3 s).
    connect_timeout_s: float = 5.0
    thinking_off: str = ""
    context_window: int = DEFAULT_BUDGET.context_window
    max_output_tokens: int = DEFAULT_BUDGET.max_output_tokens  # T-167: e.g. 256 for a 2048 window (1792 in + 256 out)
    # T-101: the host's measured slowest decode and prefill (tok/s). Set, they cap the live paths' output to what fits timeout_s.
    decode_tok_s: float | None = None
    prefill_tok_s: float | None = None

    @classmethod
    def from_env(cls, prefix: str = "CENTRAL_LLM") -> "EndpointConfig | None":
        """CENTRAL_LLM_* supports MODEL_DEPLOY_ENV=dev|prod ({DEV|PROD}_CENTRAL_LLM_* first, legacy fallback); STEP 5 reads Base from BASE_LLM_*."""
        prefixes = [f"{deploy_env().upper()}_{prefix}", prefix] if prefix == "CENTRAL_LLM" else [prefix]
        for pref in prefixes:
            env = {k: os.getenv(f"{pref}_{k}", "").strip() for k in ("URL", "MODEL", "API_KEY", "REVISION", "THINKING_OFF", "TIMEOUT_S", "CONNECT_TIMEOUT_S", "CONTEXT_WINDOW",
                                                                 "MAX_OUTPUT_TOKENS", "DECODE_TOK_S", "PREFILL_TOK_S")}
            if env["URL"] and env["MODEL"]:
                if env["THINKING_OFF"] not in THINKING_OFF:
                    raise ValueError(f"{pref}_THINKING_OFF must be one of {sorted(m for m in THINKING_OFF if m)} or empty, got {env['THINKING_OFF']!r}")
                return cls(url=env["URL"], model=env["MODEL"], api_key=env["API_KEY"], revision=env["REVISION"], thinking_off=env["THINKING_OFF"],
                           timeout_s=float(env["TIMEOUT_S"] or cls.timeout_s), connect_timeout_s=float(env["CONNECT_TIMEOUT_S"] or cls.connect_timeout_s),
                           context_window=int(env["CONTEXT_WINDOW"] or cls.context_window),
                           max_output_tokens=int(env["MAX_OUTPUT_TOKENS"] or cls.max_output_tokens),
                           decode_tok_s=float(env["DECODE_TOK_S"]) if env["DECODE_TOK_S"] else None,
                           prefill_tok_s=float(env["PREFILL_TOK_S"]) if env["PREFILL_TOK_S"] else None)
        return None

    @property
    def budget(self) -> Budget:
        """The prompt budget inside this endpoint's context window (Ollama cuts a longer prompt silently)."""
        return replace(DEFAULT_BUDGET, context_window=self.context_window, max_output_tokens=self.max_output_tokens)

    @property
    def model_version(self) -> str:
        return f"{self.model}@{self.revision}" if self.revision else self.model

    def public(self) -> dict:
        return {"url": self.url, "model": self.model, "revision": self.revision, "api_key": REDACTED if self.api_key else None, "timeout_s": self.timeout_s,
                "connect_timeout_s": self.connect_timeout_s, "thinking_off": self.thinking_off, "context_window": self.context_window, "max_output_tokens": self.max_output_tokens,
                "decode_tok_s": self.decode_tok_s, "prefill_tok_s": self.prefill_tok_s}


@dataclass(frozen=True)
class Completion:
    text: str
    model_version: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    finish_reason: str | None = None  # "length": the model hit max_tokens and its text is cut (T-101)


@dataclass(frozen=True)
class Failure:
    kind: FailureKind
    detail: str
    status_code: int | None = None
    latency_ms: float = 0.0
    # bad_response only (T-134): the whole reply body and the parser's message (where and why it failed), API key masked
    raw: str | None = field(default=None, repr=False)
    parse_error: str | None = None


KST = timezone(timedelta(hours=9))
LAST: dict[str, dict] = {}  # T-140: this process's latest real request to an endpoint (attempt, success, failure); empty after a restart


def remember(config: EndpointConfig, outcome: Completion | Failure) -> None:
    """Only what the header may show: time, latency, model, failure kind and HTTP status; never the URL, key or error detail."""
    entry = {"at": datetime.now(KST).isoformat(timespec="seconds"), "latency_ms": outcome.latency_ms, "model_version": config.model_version}
    if isinstance(outcome, Completion):
        LAST["success"] = entry
        LAST["attempt"] = {**entry, "ok": True, "kind": None, "status_code": None}
    else:
        LAST["failure"] = {**entry, "kind": outcome.kind, "status_code": outcome.status_code}
        LAST["attempt"] = {**LAST["failure"], "ok": False}


async def connection_state(client: httpx.AsyncClient) -> dict:
    """GET /api/central-llm: how the latest real requests went (T-140) and the kept probe of the host (T-150)."""
    config = EndpointConfig.from_env()
    attempt = LAST.get("attempt")
    state = "not_configured" if config is None else "no_calls" if attempt is None else "ok" if attempt["ok"] else "failing"
    return {"configured": config is not None, "model_version": config.model_version if config else None, "state": state,
            "last_attempt": attempt, "last_success": LAST.get("success"), "last_failure": LAST.get("failure"),
            "probe": await probe(client, config)}


# --- T-150 (ADR-064 supplement 1): the host's own state, at most one LAN check per CENTRAL_LLM_PROBE_TTL_S -----------

clock = time.monotonic  # tests move this one, not time.monotonic (the event loop's clock)
PROBE: dict = {}  # key (the endpoint config), at (clock), result
PROBE_LOCK = asyncio.Lock()  # single flight: page loads that find no fresh result wait for the one check


def models_url(chat_url: str) -> str:
    """The OpenAI-compatible model list beside the chat endpoint: Ollama and vLLM both serve it, and it generates nothing."""
    return chat_url.removesuffix("/chat/completions") + "/models"  # EndpointConfig assumes an OpenAI-compatible chat URL


async def check(client: httpx.AsyncClient, config: EndpointConfig) -> dict:
    """One GET of the model list. Only state, kind and HTTP status leave here: never the URL, key or the error's text."""
    t0 = time.perf_counter()

    def result(state: str, kind: FailureKind | None = None, status_code: int | None = None) -> dict:
        return {"state": state, "checked_at": datetime.now(KST).isoformat(timespec="seconds"),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "kind": kind, "status_code": status_code}

    headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
    try:
        resp = await client.get(models_url(config.url), headers=headers, timeout=float(os.getenv("CENTRAL_LLM_PROBE_TIMEOUT_S") or 3))
    except httpx.TimeoutException:
        return result("unreachable", "timeout")
    except httpx.HTTPError:
        return result("unreachable", "unreachable")
    if resp.status_code != 200:
        return result("unreachable", "upstream_status", resp.status_code)
    try:
        ids = {m["id"] for m in resp.json()["data"]}
    except (ValueError, KeyError, TypeError):
        return result("unreachable", "bad_response", 200)
    return result("connected" if config.model in ids or f"{config.model}:latest" in ids else "model_missing")


def fresh(key: tuple) -> dict | None:
    ttl = float(os.getenv("CENTRAL_LLM_PROBE_TTL_S") or 60)
    return PROBE["result"] if PROBE.get("key") == key and clock() - PROBE["at"] < ttl else None


async def probe(client: httpx.AsyncClient, config: EndpointConfig | None) -> dict:
    """Kept for the TTL whatever it found, so a down host is not asked on every page load either."""
    if config is None:
        return {"state": "not_configured", "checked_at": None, "latency_ms": None, "kind": None, "status_code": None}
    key = (config.url, config.model, config.api_key)
    async with PROBE_LOCK:  # uncontended unless a check is under way, and then waiting for it is the point
        if (kept := fresh(key)) is not None:
            return kept
        PROBE.update(key=key, result=await check(client, config), at=clock())
        return PROBE["result"]


Phase = Literal["waiting", "thinking", "answer"]


def tick(progress: dict, phase: Phase) -> None:
    """One streamed delta (one token on Ollama and vLLM) counted into a span's progress attributes (T-154)."""
    now = time.time()
    if phase == "thinking" and progress["llm.thinking_started_at"] is None:
        progress["llm.thinking_started_at"] = now
    if phase == "answer" and progress["llm.phase"] == "thinking":
        progress["llm.thinking_ended_at"] = now
    progress["llm.phase"] = phase
    progress[f"llm.{phase}_tokens"] += 1


async def counted(lines: AsyncIterator[str], progress: dict) -> AsyncIterator[str]:
    """The stream's lines, unchanged, each delta counted as it arrives; the text itself never reaches progress (ADR-066)."""
    in_tags = False  # thinking inside content (<think>...</think>), when the server does not split it into reasoning
    async for line in lines:
        yield line
        try:
            deltas = [c.get("delta") or {} for c in json.loads(line.removeprefix("data:")).get("choices") or []]
        except (ValueError, AttributeError, TypeError):
            continue  # blank lines, [DONE]; a broken chunk fails in assembled()
        for delta in deltas:
            if delta.get("reasoning") or delta.get("reasoning_content"):
                tick(progress, "thinking")
            if piece := delta.get("content"):
                in_tags = in_tags or "<think>" in piece
                tick(progress, "thinking" if in_tags else "answer")
                in_tags = in_tags and "</think>" not in piece


def assembled(lines: list[str]) -> dict:
    """A streamed reply as the unstreamed body it adds up to, so both take one parsing path and give the same Completion."""
    content, reasoning, finish, usage = [], False, None, {}
    for line in lines:
        data = line.removeprefix("data:").strip()
        if not line.startswith("data:") or data == "[DONE]":
            continue
        chunk = json.loads(data)
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            content.append(delta.get("content") or "")
            reasoning = reasoning or bool(delta.get("reasoning") or delta.get("reasoning_content"))
            finish = choice.get("finish_reason") or finish
    return {"choices": [{"message": {"content": "".join(content), "reasoning": reasoning}, "finish_reason": finish}], "usage": usage}


async def complete(client: httpx.AsyncClient, config: EndpointConfig | None, messages: list[dict[str, str]], *, max_tokens: int, trace_id: str,
                   progress: dict | None = None) -> Completion | Failure:
    """With progress (a span's attributes), the reply is streamed and counted into it as it arrives (T-154); without, the
    request is the unstreamed one every other caller (rewrite, STEP 5) has always sent."""
    if progress is not None:
        progress.update({"llm.streamed": True, "llm.phase": "waiting", "llm.thinking_tokens": 0, "llm.answer_tokens": 0,
                         "llm.thinking_started_at": None, "llm.thinking_ended_at": None})
    if config is None:
        return Failure("not_configured", "CENTRAL_LLM_URL 또는 CENTRAL_LLM_MODEL이 설정되지 않았습니다.")
    outcome = await _request(client, config, messages, max_tokens=max_tokens, trace_id=trace_id, progress=progress)
    if progress is not None and isinstance(outcome, Failure) and outcome.status_code in (400, 422):  # it refused the stream fields, not the question
        progress["llm.streamed"] = False
        outcome = await _request(client, config, messages, max_tokens=max_tokens, trace_id=trace_id, progress=None)
    remember(config, outcome)
    return outcome


async def _request(client: httpx.AsyncClient, config: EndpointConfig, messages: list[dict[str, str]], *, max_tokens: int, trace_id: str,
                   progress: dict | None) -> Completion | Failure:
    headers = {"X-Trace-Id": trace_id}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    payload = {"model": config.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, **THINKING_OFF[config.thinking_off]}
    if progress is not None:
        payload |= {"stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()

    def mask(text: str) -> str:
        return text.replace(config.api_key, REDACTED) if config.api_key else text

    def fail(kind: FailureKind, detail: str, status_code: int | None = None, *, raw: str | None = None, parse_error: str | None = None) -> Failure:
        return Failure(kind, mask(detail), status_code, round((time.perf_counter() - t0) * 1000, 2),
                       None if raw is None else mask(raw), None if parse_error is None else mask(parse_error))

    lines: list[str] | None = None
    try:
        # httpx's read timeout restarts with every chunk, so a stream that keeps sending is held to timeout_s as a whole
        async with asyncio.timeout(config.timeout_s if progress is not None else None):
            async with client.stream("POST", config.url, json=payload, headers=headers,
                                     timeout=httpx.Timeout(config.timeout_s, connect=config.connect_timeout_s)) as resp:
                if progress is not None and resp.status_code == 200 and resp.headers.get("content-type", "").startswith("text/event-stream"):
                    lines, raw = [line async for line in counted(resp.aiter_lines(), progress)], ""
                else:  # an endpoint that ignores stream answers in one body, parsed as before
                    if progress is not None:
                        progress["llm.streamed"] = False
                    await resp.aread()
                    raw = resp.text
    except httpx.ConnectTimeout as exc:
        return fail("timeout", f"{type(exc).__name__}: no connect within {config.connect_timeout_s}s")
    except (httpx.TimeoutException, TimeoutError) as exc:
        return fail("timeout", f"{type(exc).__name__} after {config.timeout_s}s")
    except httpx.HTTPError as exc:
        return fail("unreachable", f"{type(exc).__name__}: {exc}")
    if resp.status_code != 200:
        return fail("upstream_status", f"HTTP {resp.status_code}: {raw[:200]}", resp.status_code)
    try:
        if lines is not None:  # the body it adds up to, which keeps only whether there was reasoning, never its text (ADR-066)
            raw = json.dumps(assembled(lines), ensure_ascii=False)
        data = json.loads(raw)
        choice = data["choices"][0]
        text = choice["message"]["content"]
        usage = data.get("usage") or {}
        if not isinstance(text, str):
            raise TypeError("content is not a string")
        text = THINK.sub("", text).strip()
        if not text:
            reasoning = "with reasoning only" if choice["message"].get("reasoning") or choice["message"].get("reasoning_content") else "no reasoning"
            raise ValueError(f"empty content ({reasoning}, finish_reason={choice.get('finish_reason')})")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        return fail("bad_response", f"{type(exc).__name__}: {raw[:200]}", resp.status_code, raw=raw, parse_error=f"{type(exc).__name__}: {exc}")
    return Completion(text, config.model_version, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), round((time.perf_counter() - t0) * 1000, 2),
                      choice.get("finish_reason"))


LIVE_MARGIN_S = 15.0  # T-101: model load, HTTP and decode slower than the measured floor, on top of prefill


def live_output_tokens(config: EndpointConfig | None, prompt_tokens: int) -> int:
    """T-101: the live paths' max_tokens, decode floor x (timeout - prefill - margin), at most the shared cap. STEP 5 keeps
    the shared cap (step5_eval.GENERATION); an endpoint without a measured decode rate keeps it too."""
    cap = config.max_output_tokens if config else DEFAULT_BUDGET.max_output_tokens
    if config is None or not config.decode_tok_s:
        return cap
    prefill_s = prompt_tokens / config.prefill_tok_s if config.prefill_tok_s else 0.0
    return max(1, min(cap, math.floor(round(config.decode_tok_s * (config.timeout_s - prefill_s - LIVE_MARGIN_S), 6))))
