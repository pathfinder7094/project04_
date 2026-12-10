"""Destination briefing for /api/v1/prefetch with poi_category (contract v2.2.0, ADR-018).

The destination name is matched again against the latest place-category index (entity first, then category). Chunks
tagged with that entity or category are the evidence, ranked by the destination name for an entity and by the category label for a category (local BM25 over the tags, rag.scoped_retrieve; Qdrant payload filter only with LIVE_RETRIEVAL=hybrid); the tag is the relevance basis because short
destination queries fall under the BM25 floor (DQ-010). The central LLM writes destination_context and candidate
questions from that evidence through a fixed ChatPromptTemplate (no free-text instruction from the app). Each candidate
is searched in the same scope and kept only when a chunk backs it (qa.links support >= the calibrated question
threshold); at most three are returned. No match or no tagged chunk returns no passages, so the caller takes the
v2.1.0 path; a central failure keeps the evidence with no context and no suggestions.

A category match (T-083, DQ-013) has evidence about the category, not about the destination: its prompt names the index's
category label, says the passages are not about a specific branch or institution, shows the label (not the destination) as the question, and asks for what to know about that category. A category
briefing or question that still names the destination (its name without suffixes, or a word of it) is dropped: it would tell
category passages as facts about this place.
"""

from dataclasses import dataclass, field

import httpx
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ValidationError

import evidence
import place_index
from qa.context_prompt import DEFAULT_BUDGET, Passage
from qa.model_client import Completion, EndpointConfig, live_output_tokens
from qa.service import parse_json_object
from qa.truncated import salvage
from tracing import Store

MAX_SUGGESTIONS = 3  # contract Suggestion: at most 3
DESTINATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "당신은 차량 내비게이션의 목적지 안내 작성기입니다. [근거 지문]에 있는 내용만 사용하세요. 지문에 없는 사실은 쓰지 마세요.\n"
               "반드시 아래 형식의 JSON 객체 하나만 출력하세요:\n"
               '{{"destination_context": "지문 근거로 쓴 목적지 소개 2~3문장", '
               '"questions": ["지문으로 답할 수 있는 연관 질문", "연관 질문", "연관 질문"]}}'),
    ("human", "[근거 지문]\n{context}\n\n[목적지]\n{question}"),
])
CATEGORY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "당신은 차량 내비게이션의 목적지 안내 작성기입니다. [근거 지문]은 '{category_label}' 업종의 일반 지문이며 특정 지점이나 기관에 대한 내용이 아닙니다. "
               "지점·은행·기관 이름을 그 내용의 주인처럼 쓰지 말고, 지문이 특정 기관의 사례이면 그 기관의 사례라고 밝히세요. "
               "'{category_label}'을(를) 이용할 때 알아 둘 내용을 [근거 지문]에 있는 내용만으로 쓰세요. 지문에 있는 사실을 지문의 표현대로 옮겨 쓰고, 조언·평가·일반론을 덧붙이지 마세요.\n"
               "반드시 아래 형식의 JSON 객체 하나만 출력하세요:\n"
               '{{"destination_context": "이 업종에서 알아 둘 내용 2~3문장", '
               '"questions": ["지문으로 답할 수 있는 업종 일반 질문", "연관 질문", "연관 질문"]}}'),
    ("human", "[근거 지문]\n{context}\n\n[업종]\n{question}"),
])


class Draft(BaseModel):
    destination_context: str
    questions: list[str]


def salvage_draft(text: str) -> tuple[Draft | None, list[dict]]:
    """T-101: a briefing cut at max_tokens, with only what the model wrote whole; None when nothing whole is left."""
    data, cuts = salvage(text)
    try:
        draft = Draft.model_validate({"destination_context": "", "questions": []} | data)
    except ValidationError:
        return None, cuts
    return (draft if draft.destination_context.strip() or draft.questions else None), cuts


@dataclass(frozen=True)
class Briefing:
    match: place_index.Match
    passages: list[Passage] = field(default_factory=list)  # [] -> the caller takes the v2.1.0 path
    destination_context: str | None = None
    suggestions: list[dict] = field(default_factory=list)
    model_version: str | None = None
    checks: list[dict] = field(default_factory=list)  # every candidate with passed / reason
    context_check: dict | None = None  # category matches only: destination_context kept or dropped, and why


def destination_words(poi_name: str, suffixes: list[str]) -> list[str]:
    name = place_index.strip_suffixes(poi_name, suffixes)[0]
    return list(dict.fromkeys([name, *name.split()]))


def _named(text: str, words: list[str]) -> str | None:
    return next((w for w in words if w.casefold() in text.casefold()), None)


async def _draft(client: httpx.AsyncClient, store: Store, trace_id: str, poi_name: str, passages: list[Passage],
                 prompt: ChatPromptTemplate, asked: str | None = None) -> tuple[Draft | None, str | None]:
    config = EndpointConfig.from_env()
    built = evidence.prompted(store, trace_id, asked or poi_name, passages, config.budget if config else DEFAULT_BUDGET, prompt,
                              "destination" if prompt is DESTINATION_PROMPT else "category_destination")
    record = {"purpose": "destination_context", "phase": "destination_briefing", "model": config.model_version if config else "none", "input": {"poi_name": poi_name},
              "prompt": "\n".join(m["content"] for m in built.messages), "raw_output": None, "output": None, "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
    if config is None:
        store.record("llm_call", trace_id, {**record, "source": "skipped", "steps": [{"step": "central_llm", "ok": False, "error": "not_configured"}]})
        return None, None
    max_tokens = live_output_tokens(config, built.prompt_tokens)
    record["generation"] = {"max_tokens": max_tokens, "finish_reason": None, "truncated": False, "cuts": []}
    with store.span(trace_id, "gw.central_llm", **{"model.version": config.model_version, "llm.max_tokens": max_tokens}) as span:
        outcome = evidence.generated(span, await evidence.complete_or_trace_cut(client, config, built.messages, max_tokens, store, trace_id, record))
    if not isinstance(outcome, Completion):
        store.record("llm_call", trace_id, {**record, "source": "failed", "latency_ms": outcome.latency_ms,
                                            "steps": [{"step": "central_llm", "ok": False, "error": f"{outcome.kind}: {outcome.detail}"}]})
        return None, None
    record["generation"] |= {"finish_reason": outcome.finish_reason, "truncated": outcome.finish_reason == "length"}
    usage = {"prompt_tokens": outcome.prompt_tokens, "completion_tokens": outcome.completion_tokens}
    with store.span(trace_id, "gw.json_refine") as span:
        try:
            draft = Draft.model_validate_json(parse_json_object(outcome.text))
        except (ValueError, ValidationError) as exc:
            draft = None
            if record["generation"]["truncated"]:
                draft, record["generation"]["cuts"] = salvage_draft(outcome.text)
            if draft is None:
                span.fail()
                store.record("llm_call", trace_id, {**record, "source": "failed", "raw_output": outcome.text, "latency_ms": outcome.latency_ms, "usage": usage,
                                                    "steps": [{"step": "central_llm", "ok": True}, {"step": "parse", "ok": False, "error": type(exc).__name__}]})
        cuts = record["generation"]["cuts"]
        span.set(**{"refine.passed": draft is not None, "refine.fixed": len(cuts), "refine.salvaged": bool(cuts) and draft is not None})
        span.io(input={"text": outcome.text}, output={"template": draft.model_dump() if draft else None, "fixed": [c["field"] for c in cuts]})
    if draft is None:
        return None, None
    store.record("llm_call", trace_id, {**record, "source": "central_llm", "raw_output": outcome.text, "output": draft.model_dump(), "latency_ms": outcome.latency_ms,
                                        "usage": usage, "steps": [{"step": "central_llm", "ok": True}, {"step": "parse", "ok": True}]})
    return draft, outcome.model_version


async def _check(client: httpx.AsyncClient, store: Store, trace_id: str, m: place_index.Match, questions: list[str],
                 banned: list[str]) -> tuple[list[dict], list[dict]]:
    suggestions, checks = [], []
    for q in dict.fromkeys(q.strip() for q in questions if q.strip()):
        if len(suggestions) == MAX_SUGGESTIONS:
            checks.append({"question": q, "passed": False, "reason": f"limit {MAX_SUGGESTIONS} reached"})
            continue
        if word := _named(q, banned):
            checks.append({"question": q, "passed": False, "reason": f"names the destination ({word!r}) in a category question"})
            continue
        b = await evidence.backing(client, store, trace_id, m, q, attempt="suggestion", endpoint="prefetch")
        checks.append({"question": q, **b.verdict(), "reason": None if b.passages else f"terms {b.missing_terms} not in scope" if b.missing_terms else f"best support {b.best_support:.2f} < {b.threshold} in scope"})
        if b.passages:
            suggestions.append({"question": q, "citations": [evidence.cited(p, "rag") for p in b.passages]})
    return suggestions, checks


async def brief(client: httpx.AsyncClient, store: Store, trace_id: str, poi_name: str, poi_category: str,
                index: tuple[place_index.ManifestEntry, place_index.PlaceCategoryIndex] | None) -> Briefing:
    if index is None:
        return Briefing(place_index.Match("none", reason="no place index"))
    m = place_index.match(index[1], poi_name, poi_category)
    if m.rule == "none":
        return Briefing(m)
    prompt, banned, asked = DESTINATION_PROMPT, [], poi_name
    if m.rule == "category":  # the destination name neither ranks the category passages nor reaches the model (T-109)
        label = next(c.label for c in index[1].categories if c.key == m.poi_category)
        prompt, banned, asked = CATEGORY_PROMPT.partial(category_label=label), destination_words(poi_name, index[1].name_suffixes), label
    passages = (await evidence.scoped(client, store, trace_id, m, asked, attempt="destination", endpoint="prefetch")).passages
    if not passages:
        return Briefing(place_index.Match("none", index_version=m.index_version, reason=f"{m.reason}; no chunk tagged for it"))
    draft, model_version = await _draft(client, store, trace_id, poi_name, passages, prompt, asked)
    if draft is None:
        return Briefing(m, passages)
    suggestions, checks = await _check(client, store, trace_id, m, draft.questions, banned)
    context, context_check = draft.destination_context or None, None  # a briefing cut before its context has none (T-101)
    if m.rule == "category":
        word = _named(context, banned) if context else None
        context_check = {"passed": word is None, "reason": f"names the destination ({word!r}) in a category briefing" if word else None}
        context = None if word else context
    return Briefing(m, passages, context, suggestions, model_version, checks, context_check)
