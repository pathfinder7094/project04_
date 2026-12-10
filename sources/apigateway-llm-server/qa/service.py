"""POST /api/v1/qa: evidence (search, relevance floor, fixed retry) -> context/prompt -> central LLM -> refined_template, traced."""

import re
import time

import httpx
from pydantic import BaseModel

import corpus
import evidence
import place_index
from qa.context_prompt import (
    CATEGORY_QA_PROMPT,
    DEFAULT_BUDGET,
    QA_PROMPT,
    Passage,
)
from qa.links import evidence_links
from qa.model_client import Completion, EndpointConfig, Failure, complete, live_output_tokens
from qa.truncated import salvage
from schemas import QaRequest
from tracing import PARENT, NoOpTracer, OtlpTracer, Store, sanitize, trace_attributes

NO_EVIDENCE = "검색되지 않음: 질문과 관련된 근거를 문서 코퍼스와 TMAP에서 찾지 못했습니다. 질문을 더 구체적으로 바꿔 다시 시도해 주세요."


class ModelTemplate(BaseModel):
    """The part of refined_template the model writes; citations come from the retrieved passages, never from the model."""

    answer_summary: str
    action_steps: list[str]
    key_conditions: list[str]
    evidence_quote: str


def parse_json_object(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in model output")
    return text[start : end + 1]


def parse_template(text: str) -> ModelTemplate:
    return ModelTemplate.model_validate_json(parse_json_object(text))


def salvage_template(text: str) -> tuple[ModelTemplate | None, list[dict]]:
    """T-101: an answer cut at max_tokens, with only what the model wrote whole; None without a whole answer_summary."""
    data, cuts = salvage(text)
    try:
        template = ModelTemplate.model_validate({"action_steps": [], "key_conditions": [], "evidence_quote": ""} | data)
    except ValueError:
        return None, cuts
    return template, cuts


def scope_of(req: QaRequest) -> tuple[place_index.Match | None, str | None, place_index.PlaceCategoryIndex | None]:
    """The request's match checked against the current place index (contract v2.4.0): (scope, None, index), or (None, why it is ignored, None)."""
    if req.match is None:
        return None, None, None
    try:
        index = place_index.latest()
    except place_index.IndexCorrupt as exc:
        return None, f"place index unusable: {exc}", None
    if index is None:
        return None, "no place index", None
    m = place_index.revalidate(index[1], req.match.rule, req.match.entity, req.match.poi_category)
    if m.rule == "none":
        return None, m.reason, None
    if req.match_origin == "direct" and (why := direct_out_of_scope(index[1], m, req.question or req.query)):
        return None, why, None
    return m, None, index[1]


PARTICLES = "에서|은|는|이|가|을|를|에|의|로|으로|과|와|도|만|까지|부터|이며|이다|입니다|이나|이라"  # grammar words that may follow a name (ADR-015)
POINTING = re.compile(r"(?<![가-힣])(?:거기|그곳|이곳|여기|목적지|[이그]\s?(?:회사|기업|기관|곳))")  # grammar words that point at a place, not knowledge about one (ADR-015)


def direct_out_of_scope(index: place_index.PlaceCategoryIndex, m: place_index.Match, query: str) -> str | None:
    """T-213 (contract v2.7.0): a direct question is in the match's scope only when it names the match (the entity at a word boundary, or the
    category's label or TMAP term, all from the index) or points at the place. Returns why not, None when it is in scope."""
    if POINTING.search(query) or place_reference(index, m.poi_category).search(query):
        return None
    if m.rule == "entity" and m.entity and names_entity(m.entity, query):
        return None
    category = next((c for c in index.categories if c.key == m.poi_category), None)
    if m.rule == "category" and category and any(term in query for term in (category.label, *category.tmap_terms)):
        return None
    return f"direct question neither names nor points at the {m.rule} match"


def names_entity(entity: str, query: str) -> bool:
    """The entity at a word boundary (contract v2.3.0), or followed by a Korean particle that ends the word: 'HMM의 사업' names HMM as 'HMM 사업' does
    (H-T213-LIVE). A Latin or other letter after it ('HMMX') does not."""
    return place_index.bounded(entity, query) or re.search(rf"(?<![^\W_]){re.escape(entity.casefold())}(?:{PARTICLES})(?![가-힣])", query.casefold()) is not None


def place_reference(index: place_index.PlaceCategoryIndex, poi_category: str) -> re.Pattern[str]:
    """T-088 / DQ-015: words that point at a place, so a line would tell category passages as facts of the place the user is going to:
    이/그 + a name suffix, the category label or a TMAP term, 이곳, 목적지. /qa carries no destination name (contract v2.4.0) and the
    model never sees one, so pointing is how it would attach the passages to the place. '해당' and '여기' are left out: they sit in
    category passages (12 of 96 bank_branch chunks; 90 of 4,659 chunks), so a faithful paraphrase would trip them.
    T-109: a place word counts only when it ends the word or a particle follows ('이 법무부장관' is not pointing). Measured:
    immigration_office scope passages flagged 1/38 -> 0/38, bank_branch 0/96 unchanged, corpus 5 -> 4 of 4,659."""
    category = next(c for c in index.categories if c.key == poi_category)
    terms = sorted({*index.name_suffixes, category.label, *category.tmap_terms}, key=len, reverse=True)
    return re.compile(rf"(?<![가-힣])[이그]\s?(?:{'|'.join(map(re.escape, terms))})(?:(?![가-힣])|(?=(?:{PARTICLES})))|이곳|목적지")


def judge_place_reference(template: ModelTemplate, words: re.Pattern[str]) -> tuple[ModelTemplate | None, dict]:
    """Lines that point at a place are dropped; a pointing answer_summary drops the answer (no substitute text, ADR-015).
    evidence_quote is the passage's own words and is not judged."""
    flagged = [{"field": f, "text": line, "word": m.group(0)}
               for f, lines in (("answer_summary", [template.answer_summary]), ("action_steps", template.action_steps), ("key_conditions", template.key_conditions))
               for line in lines if (m := words.search(line))]
    if any(x["field"] == "answer_summary" for x in flagged):
        return None, {"passed": False, "flagged": flagged, "action": "answer_dropped"}
    kept = template.model_copy(update={f: [line for line in getattr(template, f) if not words.search(line)] for f in ("action_steps", "key_conditions")})
    return kept, {"passed": not flagged, "flagged": flagged, "action": "lines_dropped" if flagged else "kept"}


async def answer(req: QaRequest, *, client: httpx.AsyncClient, tracer: OtlpTracer | NoOpTracer, store: Store, trace_id: str,
                 pii_removed: dict[str, int] | None = None) -> tuple[int, dict]:
    """Returns (HTTP status, body): 200 refined_template, or 502 {error: FailureKind, detail} when the central LLM fails."""
    t0 = time.perf_counter()
    # each search, rewrite and TMAP call is recorded as it happens, so the trace shows them even when the central LLM fails
    scope, scope_reason, index = scope_of(req)
    # a `question` that is the whole query is no follow-up: nothing to separate, and a confirmed suggestion keeps prefetch's criterion (v2.4.0)
    now = req.question if req.question and req.question.split() != req.query.split() else None
    retrieval = await evidence.qa(client, store, trace_id, query=req.query, domain_tag=req.domain_tag, top_k=req.top_k, poi_category=req.poi_category, scope=scope, question=now)
    passages = retrieval.passages
    # only passages the category scope itself returned are category passages; a fallback search answers with the QA prompt
    prompt, words = QA_PROMPT, None
    if scope and index and scope.rule == "category" and retrieval.attempts == ["scoped"]:
        label = next(c.label for c in index.categories if c.key == scope.poi_category)
        prompt, words = CATEGORY_QA_PROMPT.partial(category_label=label), place_reference(index, scope.poi_category)

    def citation(p: Passage) -> dict[str, str]:
        return evidence.citation(p, retrieval.source_type)

    no_links = {"answer_summary": [], "action_steps": [], "key_conditions": [], "evidence_quote": []}

    config = EndpointConfig.from_env()
    built, outcome, place_check, generation = None, None, None, None
    if not passages:
        status, body = 200, {"retrieval_status": "no_evidence", "answer_summary": NO_EVIDENCE, "action_steps": [], "key_conditions": [], "evidence_quote": "", "citations": [],
                             "evidence_links": no_links, "model_version": "none"}
    else:
        built = evidence.prompted(store, trace_id, req.query, passages, config.budget if config else DEFAULT_BUDGET, prompt, "category_qa" if words else "qa")
        max_tokens = live_output_tokens(config, built.prompt_tokens)
        with store.span(trace_id, "gw.central_llm", **{"model.version": config.model_version if config else None, "llm.max_tokens": max_tokens}) as span:
            outcome = evidence.generated(span, await complete(client, config, built.messages, max_tokens=max_tokens, trace_id=trace_id, progress=span.attributes))
        generation = {"max_tokens": max_tokens, "finish_reason": None, "truncated": False, "cuts": []}
        failure = outcome if isinstance(outcome, Failure) else None
        if isinstance(outcome, Completion):
            generation |= {"finish_reason": outcome.finish_reason, "truncated": outcome.finish_reason == "length"}
            with store.span(trace_id, "gw.json_refine") as span:
                try:
                    template = parse_template(outcome.text)
                except ValueError as exc:
                    template = None
                    if generation["truncated"]:
                        template, generation["cuts"] = salvage_template(outcome.text)
                    if template is None:
                        failure = Failure("bad_response", f"refined_template parse failed: {type(exc).__name__}", 200, outcome.latency_ms)
                if not failure and words:
                    template, place_check = judge_place_reference(template, words)
                    if template is None:
                        failure = Failure("bad_response", "answer_summary points at a place in a category answer (T-088)", 200, outcome.latency_ms)
                fixed = [c["field"] for c in generation["cuts"]] + [x["field"] for x in (place_check or {}).get("flagged", [])]
                span.set(**{"refine.passed": failure is None, "refine.fixed": len(fixed), "refine.salvaged": bool(generation["cuts"]) and template is not None})
                span.io(input={"text": outcome.text}, output={"template": template.model_dump() if template else None, "fixed": fixed})
                if failure:
                    span.fail()
        if failure:
            status, body = 502, {"error": failure.kind, "detail": sanitize(failure.detail)}  # the trace masks it; so must the response (T-165)
        else:
            status, body = 200, {"retrieval_status": retrieval.status, **template.model_dump(), "citations": [evidence.cited(p, retrieval.source_type) for p in built.passages],
                                 "evidence_links": evidence_links(template.model_dump(), [p.text for p in built.passages]), "model_version": outcome.model_version}
    latency_ms = round((time.perf_counter() - t0) * 1000)
    body["trace_id"] = trace_id
    body["corpus_version"] = corpus.searched()
    if status == 200:
        body["latency_ms"] = latency_ms

    with store.span(trace_id, "gw.response", **{"http.status": status, "qa.retrieval_status": body.get("retrieval_status"), "qa.citations": len(body.get("citations", []))}) as span:
        span.io(output=body)
        if status != 200:
            span.fail()

    retrieved = [p.doc_id for p in passages]
    dropped = built.dropped if built else []
    done = isinstance(outcome, Completion)
    usage = {"prompt_tokens": outcome.prompt_tokens if done else 0, "completion_tokens": outcome.completion_tokens if done else 0}
    sent = outcome is not None and config is not None  # no passages or no endpoint: nothing went to the central LLM
    store.record("qa_call", trace_id, {
        "query": req.query, "question": req.question, "pii_removed": pii_removed or {}, "domain_tag": req.domain_tag, "top_k": req.top_k, "retrieval_status": retrieval.status, "source_type": retrieval.source_type, "attempts": retrieval.attempts,
        "scope": scope.public() if scope else None, "scope_reason": scope_reason, "scoped_check": retrieval.scoped_check, "place_reference_check": place_check,
        "retrieval_source": retrieval.retrieval_source, "retrieval_fallback": retrieval.retrieval_fallback, "retrieved": retrieved, "dropped": dropped, "generation": generation,
        "status": status, "error": body.get("error"), "model_version": body.get("model_version"), "latency_ms": latency_ms,
        "usage": usage, "llm_latency_ms": outcome.latency_ms if sent else None, "corpus_version": body["corpus_version"], "corpus_warning": corpus.warning(),
    })
    # shortcut: the Langfuse export is awaited inline (5s timeout); move to a background task if it shows up in latency.
    error = f"{body['error']}: {body['detail']}" if status != 200 else None
    root = PARENT.get()  # gw.qa, open around this call; its subtree is every stage of this request
    tree = store.subtree(trace_id, root)
    extra = {root: trace_attributes("qa", req.model_dump(), body, metadata={
        "pii_removed": pii_removed or {}, "retrieval_status": retrieval.status, "source_type": retrieval.source_type, "attempts": retrieval.attempts,
        "scope": scope.public() if scope else None, "scope_reason": scope_reason, "scoped_check": retrieval.scoped_check, "place_reference_check": place_check,
        "retrieval_source": retrieval.retrieval_source, "retrieval_fallback": retrieval.retrieval_fallback, "dropped": dropped, "generation": generation,
        "passages": [{**citation(p), "text": p.text} for p in passages], "prompt_tokens": built.prompt_tokens if built else 0, "status": status,
    })}
    errors = {root: error} if error else {}
    if built and config and (gen := next((s for s in reversed(tree) if s["name"] == "gw.central_llm"), None)):
        # the prompt and answer go to Langfuse (it has a login) whatever OBS_PAYLOAD_ENABLED says for the web API (ADR-067 section 8 D)
        extra[gen["span_id"]] = {"langfuse.observation.input": built.messages, "langfuse.observation.output": outcome.text if done else ""}
        if not done:
            errors[gen["span_id"]] = f"{outcome.kind}: {outcome.detail}"
    await tracer.spans(tree, extra, errors)
    return status, body
