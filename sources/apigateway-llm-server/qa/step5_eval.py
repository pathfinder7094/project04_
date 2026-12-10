"""STEP 5 final RAG evaluation under the assignment's control conditions.

Per item: the raw question is searched exactly once (no rewriting, no domain hint) and the passages are frozen in
retrievals.json in retriever order; Base and SFT then get the same prompt built once from those passages and the same
generation settings. Re-runs reuse the frozen retrievals, so a resumed or repeated run cannot drift.

Run: uv run python -m qa.step5_eval --questions ../dataset-extract/output/qwen3_sft_final.jsonl --out evaluation/final/run1
Models: Base from BASE_LLM_URL/MODEL/API_KEY/REVISION, SFT from CENTRAL_LLM_*.
Train passages (ADR-019, DQ-007): an item whose input.context equals a Train passage is a train_context_overlap item.
EVAL_TRAIN_CONTEXT_RATIO (or --train-context-ratio) is the share of those items the evaluation keeps: 0 (default) keeps
none, 1 keeps all. --run-train-context-ratio runs more of them so the report can also show the overlap and all-items
views from the same per-item results.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

import place_index
import rag
from evidence import citation
from qa.context_prompt import DEFAULT_BUDGET, Passage, build_prompt
from qa.model_client import Completion, EndpointConfig, complete
from qa.service import parse_template
from tracing import NoOpTracer, make_tracer, sanitize

GENERATION = {"temperature": 0, "max_tokens": DEFAULT_BUDGET.max_output_tokens}  # model_client sends temperature 0
STATUSES = ("success", "call_failed", "template_invalid", "skipped_no_evidence")
ENTITY_RE = re.compile(r"\d+(?:[.,]\d+)*(?:%|원|억원|만원|조원|일|개월|년|조|항|건)?")
# T-094 / H-010: a value is a whole number token with its unit. No digit, letter, ':' or '.' right before it, so doc ids
# (findart:151001) and pieces of a larger number (the '20' in 20,139,289) are not values; one space before the unit is allowed.
VALUE_RE = re.compile(r"(?<![0-9A-Za-z_:./])(\d+(?:[.,]\d+)*) ?(억 ?원|만 ?원|조 ?원|천 ?원|개월|%|원|억|만|조|주|일|월|년|건|항|배|명|개|회)?")
REFERENCE_CUT = 300  # data before T-172 kept answer_summary=qa.answer[:300] (step5-base01); T-172 keeps the whole answer (H-T172-GWCUT)
LIST_NUMBER_RE = re.compile(r"(?m)^[\s*#>-]*\d+[.)]\s")  # '1. ', '**2. ', '- 3) ' at a line start number a list item, not a value
TOKEN_ESTIMATE = "ceil(UTF-8 bytes / 3)"  # qa.context_prompt.estimate_tokens: not the Qwen tokenizer
# T-134: aux metrics beside the main ones, whose definition stays. A list marker standing alone after whitespace ('- ', '• ',
# '· ', '1. ', '1) '); a unitless number next to × ÷ / is a calculation constant.
MARKER_RE = re.compile(r"(?m)(?:^|(?<=\s))(?:[-•·]|\d+[.)])(?=\s)")
OPERATOR_RE = re.compile(r"[×÷/]")
ZERO_SCORES = {"json_valid": 0.0, "entity_preservation": 0.0, "citation_hit": 0.0, "quote_grounded": 0.0, "answer_value_recall": None,
               "quote_grounded_norm": 0.0, "answer_value_recall_clean": None}


@dataclass(frozen=True)
class Question:
    qid: str
    doc_id: str
    domain_tag: str
    question: str
    reference: dict | str | None
    train_context_overlap: bool = False
    selection_point: float = 0.0


def _flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(_flatten_text(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(_flatten_text(v) for v in value)
    return str(value)


def _number(raw: str) -> str:
    whole, _, frac = raw.replace(",", "").partition(".")
    whole, frac = whole.lstrip("0") or "0", frac.rstrip("0")
    return f"{whole}.{frac}" if frac else whole


def values(text: str) -> set[tuple[str, str]]:
    """(number, unit) tokens: commas and the space before a unit removed, list numbers skipped. A bare number that also
    appears with a unit is the same value, so only the unit form is kept."""
    found = {(_number(n), u.replace(" ", "")) for n, u in VALUE_RE.findall(LIST_NUMBER_RE.sub(" ", text))}
    with_unit = {n for n, u in found if u}
    return {(n, u) for n, u in found if u or n not in with_unit}


def answer_body(answer: dict) -> str:
    """What the model answers with: summary, steps and conditions. evidence_quote is passage text (quote_grounded checks it)."""
    return "\n".join([str(answer.get("answer_summary") or ""), *map(str, answer.get("action_steps") or []), *map(str, answer.get("key_conditions") or [])])


def reference_values(reference: dict | str | None) -> set[tuple[str, str]]:
    """Values in the reference answer body only: key_conditions, evidence_quote and citations carry table headers, dates of
    side notes and document ids, not the answer."""
    body = reference.get("answer_summary") if isinstance(reference, dict) else reference
    return values(str(body or ""))


def excluded_values(reference: dict | str | None) -> set[tuple[str, str]]:
    """Reference values answer_value_recall_clean leaves out: a unitless number next to × ÷ / (a calculation constant), and the
    number the reference ends on when it was cut at REFERENCE_CUT characters (a trailing '.' or ',' means more digits followed)."""
    body = str((reference.get("answer_summary") if isinstance(reference, dict) else reference) or "")
    text, cut = LIST_NUMBER_RE.sub(" ", body), len(body) == REFERENCE_CUT  # a cut answer is exactly 300; a longer one is whole
    dropped = set()
    for m in VALUE_RE.finditer(text):
        unit = (m.group(2) or "").replace(" ", "")
        before, after = text[:m.start()].rstrip(" ("), text[m.end():].lstrip(" )")
        constant = not unit and bool((before and OPERATOR_RE.fullmatch(before[-1])) or (after and OPERATOR_RE.fullmatch(after[0])))
        if constant or (cut and text[m.end():] in ("", ".", ",")):
            dropped.add((_number(m.group(1)), unit))
    return dropped & values(body)


def value_recall(gold: set[tuple[str, str]], answer: set[tuple[str, str]]) -> float | None:
    """Share of reference values the answer states. Units must agree when both sides carry one."""
    if not gold:
        return None
    found = sum(1 for n, u in gold if any(n == an and (not u or not au or u == au) for an, au in answer))
    return round(found / len(gold), 4)


def _squash(text: str) -> str:
    return " ".join(text.split())


def _unmarked(text: str) -> str:
    return _squash(MARKER_RE.sub(" ", text))


def score_result(res: dict, reference: dict | str | None, gold_hit: bool, passages: list[str]) -> dict[str, float | None]:
    """Deterministic per-item quality metrics for Base vs SFT comparison. passages: the texts the model was given, after truncation.

    entity_preservation and citation_hit keep their pre-T-094 formula so past runs compare; quote_grounded and
    answer_value_recall check the answer against the passages and the reference text (H-010)."""
    gold = reference_values(reference)
    clean = gold - excluded_values(reference)
    if res.get("status") != "success":
        return {**ZERO_SCORES, "answer_value_recall": 0.0 if gold else None, "answer_value_recall_clean": 0.0 if clean else None}
    ans = res.get("answer") or {}
    ans_text = _flatten_text(ans)
    ref_entities = set(ENTITY_RE.findall(_flatten_text(reference)))
    if ref_entities:
        matched = sum(1 for tok in ref_entities if tok in ans_text)
        entity_score = round(matched / len(ref_entities), 4)
    else:
        entity_score = 1.0
    evidence_quote = (ans.get("evidence_quote") or "").strip()
    citation_hit = 1.0 if (gold_hit and bool(evidence_quote)) else 0.0
    quote = _squash(evidence_quote)
    grounded = 1.0 if quote and any(quote in _squash(p) for p in passages) else 0.0
    unmarked = _unmarked(evidence_quote)
    answer_values = values(answer_body(ans))
    return {"json_valid": 1.0, "entity_preservation": entity_score, "citation_hit": citation_hit, "quote_grounded": grounded,
            "answer_value_recall": value_recall(gold, answer_values),
            "quote_grounded_norm": 1.0 if unmarked and any(unmarked in _unmarked(p) for p in passages) else 0.0,
            "answer_value_recall_clean": value_recall(clean, answer_values)}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def _aggregate_metrics(items: list[dict], name: str, model_version: str) -> dict[str, Any]:
    evaluated = [i["results"][name] for i in items if i["results"][name]["status"] != "skipped_no_evidence"]
    n = len(evaluated)
    latencies = [float(r["latency_ms"]) for r in evaluated if "latency_ms" in r]
    comp_tokens = [int(r["completion_tokens"]) for r in evaluated if "completion_tokens" in r]
    scores = [r.get("scores") or ZERO_SCORES for r in evaluated]
    recalls = [s["answer_value_recall"] for s in scores if s.get("answer_value_recall") is not None]  # items whose reference states a value
    norms = [s["quote_grounded_norm"] for s in scores if "quote_grounded_norm" in s]  # scores stored before T-134 have no aux values
    cleans = [s["answer_value_recall_clean"] for s in scores if s.get("answer_value_recall_clean") is not None]
    return {
        "model_version": model_version,
        "evaluated": n,
        "json_valid_rate": round(sum(s["json_valid"] for s in scores) / n, 4) if n else 0.0,
        "entity_preservation_avg": round(sum(s["entity_preservation"] for s in scores) / n, 4) if n else 0.0,
        "citation_hit_rate": round(sum(s["citation_hit"] for s in scores) / n, 4) if n else 0.0,
        "quote_grounded_rate": round(sum(s.get("quote_grounded", 0.0) for s in scores) / n, 4) if n else 0.0,
        "answer_value_recall_avg": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "answer_value_recall_n": len(recalls),
        "quote_grounded_norm_rate": round(sum(norms) / len(norms), 4) if norms else None,
        "answer_value_recall_clean_avg": round(sum(cleans) / len(cleans), 4) if cleans else None,
        "answer_value_recall_clean_n": len(cleans),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "avg_completion_tokens": round(sum(comp_tokens) / len(comp_tokens), 1) if comp_tokens else 0.0,
    }


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _context(rec: dict) -> str:
    """Same normalisation as dataset_extract.lineage (DQ-007): whitespace runs collapse to one space. A golden row (T-170) has it at the top."""
    return " ".join(str((rec.get("input") or {}).get("context") or rec.get("context") or "").split())


def train_contexts(path: Path) -> set[str]:
    return {c for rec in _records(path) if (c := _context(rec))}


TRAIN_FILE = "qwen3_sft_train.jsonl"
OLD_RATE_KEYS = ("json_valid_rate", "entity_preservation_avg", "citation_hit_rate")
NEW_RATE_KEYS = ("quote_grounded_rate", "answer_value_recall_avg")
RATE_KEYS = OLD_RATE_KEYS + NEW_RATE_KEYS
AUX_RATE_KEYS = ("quote_grounded_norm_rate", "answer_value_recall_clean_avg")  # T-134: shown beside the main metrics, not in SFT−Base


def selection_point(doc_id: str, question: str) -> float:
    """Where the item sits in [0, 1), from its content, not its file position: a ratio r keeps the overlap items below r,
    so runs and data versions keep the same items, and a larger ratio keeps every item a smaller one kept. Each item is
    drawn on its own, so every domain keeps about the same share without a per-domain quota that would move items when
    the data changes."""
    return int.from_bytes(hashlib.sha256(f"{doc_id}\n{question}".encode()).digest()[:8], "big") / 2**64


def parse_ratio(value: str) -> float:
    ratio = float(value)
    if not (math.isfinite(ratio) and 0.0 <= ratio <= 1.0):
        raise ValueError(f"{value!r} is outside 0..1")
    return ratio


def _question(rec: dict, train: set[str]) -> Question:
    q = rec.get("question") or rec["input"]["question"]
    return Question("", rec["doc_id"], rec["domain_tag"], q, rec.get("output") or rec.get("answer") or rec.get("gold_answer"),
                    bool(train) and _context(rec) in train, selection_point(rec["doc_id"], q))


def _kept(q: Question, ratio: float) -> bool:
    return not q.train_context_overlap or q.selection_point < ratio


def train_context_counts(path: Path, train: set[str], ratio: float, run_ratio: float) -> dict:
    """Per domain, before --limit: items, overlap items, items kept at the ratio, items run, documents, documents with an item
    kept, and documents with no overlap item at all."""
    out: dict[str, dict] = {}
    for q in (_question(rec, train) for rec in _records(path)):
        d = out.setdefault(q.domain_tag, {"items": 0, "overlap": 0, "kept": 0, "run": 0, "docs": set(), "docs_kept": set(), "docs_overlap": set()})
        d["items"] += 1
        d["overlap"] += q.train_context_overlap
        d["kept"] += _kept(q, ratio)
        d["run"] += _kept(q, run_ratio)
        d["docs"].add(q.doc_id)
        if q.train_context_overlap:
            d["docs_overlap"].add(q.doc_id)
        if _kept(q, ratio):
            d["docs_kept"].add(q.doc_id)
    return {k: {"items": d["items"], "overlap": d["overlap"], "kept": d["kept"], "run": d["run"], "docs": len(d["docs"]), "docs_kept": len(d["docs_kept"]),
                "docs_clean": len(d["docs"] - d["docs_overlap"])} for k, d in sorted(out.items())}


def load_questions(path: Path, limit: int = 0, *, train: set[str] | None = None, ratio: float = 0.0) -> list[Question]:
    """Reads qwen3_sft_final.jsonl (question under input.question) or flat {question, doc_id, ...} lines.

    input.context never reaches a prompt; it is only compared with `train` (Train passages). Overlap items outside the
    ratio are dropped before the stratified limit is drawn.
    """
    raw = [q for rec in _records(path) if _kept(q := _question(rec, train or set()), ratio)]
    if limit and limit > 0 and len(raw) > limit:
        buckets: dict[str, list[Question]] = {}
        for q in raw:
            buckets.setdefault(q.domain_tag, []).append(q)
        picked: list[Question] = []
        keys = list(buckets.keys())
        while len(picked) < limit and any(buckets.values()):
            for k in keys:
                if buckets[k] and len(picked) < limit:
                    picked.append(buckets[k].pop(0))
        raw = picked
    return [replace(q, qid=f"q{i:03d}") for i, q in enumerate(raw)]


def train_context_views(items: list[dict], versions: dict[str, str], ratio: float, run_ratio: float) -> dict:
    """The four ADR-019 views, all from the per-item results of this one run (never a re-run per ratio)."""
    views = {}
    for name, keep, full in (("clean", lambda i: not i["train_context_overlap"], True),
                                 ("overlap", lambda i: i["train_context_overlap"], run_ratio == 1.0),
                                 ("mixed", lambda i: not i["train_context_overlap"] or i["selection_point"] < ratio, True),
                                 ("all", lambda i: True, run_ratio == 1.0)):
        chosen = [i for i in items if keep(i)]
        views[name] = {"n": len(chosen), "complete": full, "metrics": {m: _aggregate_metrics(chosen, m, v) for m, v in versions.items()}}
    clean, overlap = views["clean"]["metrics"], views["overlap"]["metrics"]
    views["overlap_minus_clean"] = {
        m: {k: round(overlap[m][k] - clean[m][k], 4) if overlap[m][k] is not None and clean[m][k] is not None and overlap[m]["evaluated"] and clean[m]["evaluated"] else None
            for k in RATE_KEYS} for m in versions}
    return views


async def freeze_retrievals(client: httpx.AsyncClient, questions: list[Question], top_k: int, path: Path) -> dict:
    frozen = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for q in questions:
        if q.qid in frozen:
            if frozen[q.qid]["question"] != q.question:
                raise ValueError(f"{q.qid}: frozen retrieval belongs to a different question; use a new --out directory")
            continue
        # STEP 5 is pinned to the search base-01 ran (local BM25, no Qdrant; ADR-043 ②), whatever LIVE_RETRIEVAL/QDRANT say
        got = await rag.hybrid_retrieve(client, q.question, None, top_k, qdrant=None)
        frozen[q.qid] = {"question": q.question, "source": got.source, "fallback": got.fallback, "passages": [asdict(p) for p in got.passages]}
        path.write_text(json.dumps(sanitize(frozen), ensure_ascii=False, indent=1), encoding="utf-8")  # saved per item so a crash keeps what was searched
    return frozen


def input_counts(items: list[dict]) -> dict[str, int]:
    """input_truncated: items with a passage cut to the per-passage cap; input_dropped: items with a passage left out because the
    input budget was full. Before T-094 input_truncated counted both; no stored run has a dropped passage."""
    return {"input_truncated": sum(1 for i in items if i["retrieval"]["truncated"]), "input_dropped": sum(1 for i in items if i["retrieval"]["dropped"])}


async def run_model(client: httpx.AsyncClient, config: EndpointConfig | None, messages: list[dict], trace_id: str) -> dict:
    outcome = await complete(client, config, messages, max_tokens=GENERATION["max_tokens"], trace_id=trace_id)
    if not isinstance(outcome, Completion):
        if outcome.kind == "bad_response":  # T-134: kept whole like a parse_template error below
            return {"status": "template_invalid", "error": f"{outcome.kind}: {outcome.detail}", "error_detail": outcome.parse_error, "raw": outcome.raw,
                    "latency_ms": outcome.latency_ms}
        return {"status": "call_failed", "error": f"{outcome.kind}: {outcome.detail}", "latency_ms": outcome.latency_ms}
    try:
        answer = parse_template(outcome.text).model_dump()
    except ValueError as exc:
        # H-010: the whole reply and the parser message, so a failure can be traced to its cause without calling the model again
        return {"status": "template_invalid", "error": type(exc).__name__, "error_detail": str(exc), "raw": outcome.text, "latency_ms": outcome.latency_ms}
    return {"status": "success", "answer": answer, "latency_ms": outcome.latency_ms, "completion_tokens": outcome.completion_tokens}


async def run_eval(
    client: httpx.AsyncClient,
    questions: list[Question],
    models: dict[str, EndpointConfig | None],
    out_dir: Path,
    top_k: int = 3,
    *,
    tracer: Any | None = None,
    train_context: dict | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = out_dir.name
    active_tracer = tracer if tracer is not None else NoOpTracer()
    frozen = await freeze_retrievals(client, questions, top_k, out_dir / "retrievals.json")
    budget = min((c.budget for c in models.values() if c), key=lambda b: b.context_window, default=DEFAULT_BUDGET)  # the smaller window holds both
    versions = {name: c.model_version if c else "not_configured" for name, c in models.items()}
    items = []
    for q in questions:
        passages = [Passage(**p) for p in frozen[q.qid]["passages"]]
        gold_hit = q.doc_id in {p.doc_id for p in passages}
        retrieval = {**frozen[q.qid], "gold_hit": gold_hit, "dropped": [], "truncated": []}
        results = {}
        if passages:
            built = build_prompt(q.question, passages, budget)  # built once: both models get byte-identical messages
            retrieval |= {"dropped": built.dropped, "truncated": [p.doc_id for p in built.passages if p.truncated]}
            for name, config in models.items():
                trace_id = f"step5-{run_id}-{q.qid}-{name}"
                res = await run_model(client, config, built.messages, trace_id)
                res["scores"] = score_result(res, q.reference, gold_hit, [p.text for p in built.passages])
                results[name] = res
                model_ver = config.model_version if config else "not_configured"
                meta = {
                    "run_id": run_id,
                    "qid": q.qid,
                    "doc_id": q.doc_id,
                    "domain_tag": q.domain_tag,
                    "model_role": name,
                    "model_version": model_ver,
                    "gold_hit": gold_hit,
                    "retrieval_source": retrieval["source"],
                    "status": res["status"],
                    **res["scores"],
                }
                err = res.get("error") if res["status"] != "success" else None
                await active_tracer.trace(
                    trace_id,
                    f"step5_eval:{run_id}",
                    {"qid": q.qid, "question": q.question, "model_role": name, "model_version": model_ver},
                    res.get("answer") or {"status": res["status"], "error": err},
                    metadata=meta,
                    duration_ms=float(res.get("latency_ms", 0.0)),
                    error=err,
                )
                await active_tracer.generation(
                    trace_id,
                    f"step5_{name}",
                    model=model_ver,
                    input=built.messages,
                    output=res.get("answer") or res.get("raw") or "",
                    completion_tokens=int(res.get("completion_tokens", 0)),
                    metadata=meta,
                    duration_ms=float(res.get("latency_ms", 0.0)),
                    error=err,
                )
        else:
            results = {name: {"status": "skipped_no_evidence", "scores": dict(ZERO_SCORES)} for name in models}
        retrieval["passages"] = [citation(p) for p in passages]
        items.append({"qid": q.qid, "doc_id": q.doc_id, "domain_tag": q.domain_tag, "question": q.question, "reference": q.reference,
                      "train_context_overlap": q.train_context_overlap, "selection_point": round(q.selection_point, 6), "retrieval": retrieval, "results": results})

    summary = {
        "total_questions": len(items),
        "retrieval_failed": sum(1 for i in items if not i["retrieval"]["gold_hit"]),  # nothing found, or the gold document not among the hits
        **input_counts(items),
        "models": {name: {s: sum(1 for i in items if i["results"][name]["status"] == s) for s in STATUSES} for name in models},
        "metrics": {name: _aggregate_metrics(items, name, v) for name, v in versions.items()},
    } | ({"train_context_views": train_context_views(items, versions, train_context["ratio"], train_context["run_ratio"])} if train_context else {})
    report = sanitize({
        "generated_at": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "conditions": {
            "retrieval": "raw single question, searched once, frozen in retrievals.json, same order for every model",
            "top_k": top_k,
            "retrieval_sources": sorted({i["retrieval"]["source"] for i in items}),
            "generation": GENERATION,
            "models": versions,
            "fixed_retry": "off", "relevance_floor": "off",  # ADR-015: STEP 5 keeps the single raw-question search
            "corpus_version": place_index.corpus_version(),
            "context_budget": asdict(budget), "token_estimate": TOKEN_ESTIMATE,
        } | ({"train_context": train_context} if train_context else {}),
        "summary": summary,
        "items": items,
    })
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "report.md").write_text(markdown(report), encoding="utf-8")
    return report


# H-010: what each number measures. Keys and formulas of the first three are unchanged since T-017.
METRIC_LABELS = {
    "json_valid_rate": "JSON 통과율",
    "citation_hit_rate": "정답 문서 검색 + 인용문 작성(대리 지표)",
    "entity_preservation_avg": "정답 숫자 문자열 포함률",
    "quote_grounded_rate": "인용문 원문 일치율(quote_grounded)",
    "answer_value_recall_avg": "정답 수치 재현율(answer_value_recall)",
}
AUX_LABELS = {
    "quote_grounded_norm_rate": "보조: 인용문 원문 일치율(목록 기호 정규화)",
    "answer_value_recall_clean_avg": "보조: 정답 수치 재현율(계산 상수·잘린 수 제외)",
}
METRIC_NOTES = [
    "- 정답 문서 검색 + 인용문 작성(대리 지표, `citation_hit`): 정답 doc_id가 검색 지문에 있고 evidence_quote가 비어 있지 않으면 1. 인용문이 지문에 있는지는 보지 않는다.",
    "- 정답 숫자 문자열 포함률(`entity_preservation`): 정답 객체 전체(조건·인용·출처 포함)에서 뽑은 숫자 문자열이 답에 부분 문자열로 있는 비율. 고유명사·무관한 추가 수치는 보지 않는다.",
    "- 인용문 원문 일치율(`quote_grounded`): evidence_quote가 모델에 실제로 준(잘린 뒤) 검색 지문 중 하나에 공백 정규화 후 그대로 있으면 1, 비었거나 없으면 0.",
    "- 정답 수치 재현율(`answer_value_recall`): 정답 answer_summary에서만 숫자·단위 토큰을 뽑아(쉼표·단위 앞 공백 제거, 목록 번호와 doc_id 같은 식별 숫자 제외)"
    " 답의 요약·단계·조건에 같은 토큰이 있는 비율. 부분 문자열은 일치로 보지 않고, 양쪽에 단위가 있으면 단위도 같아야 한다. 정답에 수치가 없는 문항은 평균에서 빼고 n으로 표시한다.",
    "- 보조 지표(T-134)는 주 지표 정의를 바꾸지 않고 옆에 둔다(과거 실행과 같은 정의로 비교).",
    "- 보조: 인용문 원문 일치율(`quote_grounded_norm`): 인용문과 지문 양쪽에서 공백 뒤에 홀로 선 목록 기호(-, •, ·, 1., 1))를 지운 뒤 같은 방식으로 비교한다."
    " 인용문에서만 지우면 지문의 기호를 그대로 옮긴 인용이 깨지므로 양쪽에 같이 적용한다.",
    f"- 보조: 정답 수치 재현율(`answer_value_recall_clean`): 정답 토큰에서 × ÷ / 바로 옆의 단위 없는 수(계산식 상수)와, 정답이 {REFERENCE_CUT}자에서 잘렸을 때"
    " 끝에 걸린 수(잘린 수)를 뺀 분모로 계산한다. 뺄 토큰만 남는 문항은 평균에서 뺀다.",
]


def fmt_rate(m: dict, key: str) -> str:
    value = m.get(key)
    if value is None:
        return "-"
    n = m.get(key.removesuffix("_avg") + "_n")  # the recall averages count only items whose reference states a value
    return f"{value * 100:.1f}% (n={n})" if n is not None else f"{value * 100:.1f}%"


def budget_lines(budget: dict, s: dict) -> list[str]:
    limit = budget["context_window"] - budget["max_output_tokens"]
    return [
        f"- 지문 {budget['max_passage_tokens']} 추정 토큰 상한 적용 문항 수: {s['input_truncated']}",
        f"- 입력 예산 {limit} 추정 토큰 초과로 지문을 뺀 문항 수: {s['input_dropped']}",
        f"- 토큰 수는 Qwen tokenizer 실측이 아니라 추정식 ceil(UTF-8 바이트 / 3)로 계산했다: context window {budget['context_window']} − 출력 예약"
        f" {budget['max_output_tokens']} = 입력 예산 {limit}, 지문마다 앞에서부터 {budget['max_passage_tokens']} 추정 토큰까지만 넣는다.",
    ]


def markdown(report: dict) -> str:
    s, c = report["summary"], report["conditions"]
    metrics = s.get("metrics") or {}
    lines = [
        "# STEP 5 최종 평가 리포트",
        "",
        f"- 생성 시각: {report['generated_at']}",
        f"- 통제 조건: {c['retrieval']} (top_k={c['top_k']}, 검색원={', '.join(c['retrieval_sources']) or '-'})",
        f"- 생성 설정: {json.dumps(c['generation'])}",
        f"- 모델: {', '.join(f'{k}={v}' for k, v in c['models'].items())}",
        f"- 코퍼스 버전(corpus_version): {c.get('corpus_version') or '-'}",
        *(_train_context_lines(c["train_context"], s["train_context_views"]) if "train_context" in c else []),
        "",
        "## 집계",
        "",
        f"- 전체 문항 수: {s['total_questions']}",
        f"- 검색 실패(근거 없음 또는 정답 문서 미검색): {s['retrieval_failed']}",
        *budget_lines(c["context_budget"], s),
        "",
        "| 모델 | 성공 | 호출 실패 | 템플릿 오류 | 근거 없음 건너뜀 |",
        "|---|---|---|---|---|",
        *(f"| {name} | {m['success']} | {m['call_failed']} | {m['template_invalid']} | {m['skipped_no_evidence']} |" for name, m in s["models"].items()),
        "",
        "## 정량 성능 비교 (Base vs SFT)",
        "",
        "| 모델 | 버전 | " + " | ".join([*METRIC_LABELS.values(), *AUX_LABELS.values()]) + " | p50 지연(ms) | p95 지연(ms) |",
        "|---|---|" + "---:|" * (len(METRIC_LABELS) + len(AUX_LABELS) + 2),
        *(f"| {name} | {mt['model_version']} | " + " | ".join(fmt_rate(mt, k) for k in [*METRIC_LABELS, *AUX_LABELS]) + f" | {mt['latency_p50_ms']} | {mt['latency_p95_ms']} |"
          for name, mt in metrics.items()),
        "",
        *METRIC_NOTES,
        "",
        "## 문항별 결과 (원문 직접 대조용)",
        "",
        "| qid | 정답 문서 | 검색 적중 | Train 동일 지문 | " + " | ".join(s["models"]) + " |",
        "|---|---|---|---|" + "---|" * len(s["models"]),
    ]
    for i in report["items"]:
        cells = [i["results"][name].get("answer", {}).get("answer_summary") or i["results"][name]["status"] for name in s["models"]]
        lines.append(f"| {i['qid']} | {i['doc_id']} | {'O' if i['retrieval']['gold_hit'] else 'X'} | {'O' if i.get('train_context_overlap') else 'X'} | " + " | ".join(str(x).replace("|", "/") for x in cells) + " |")
    return "\n".join(lines) + "\n"


VIEW_LABELS = {"clean": "① 깨끗한 문항", "overlap": "② 중복 문항", "mixed": "③ 설정 비율 혼합", "all": "④ 전체 포함"}


def _train_context_lines(tc: dict, views: dict) -> list[str]:
    def pct(v: float | None) -> str:
        return "-" if v is None else f"{v * 100:+.1f}%p"

    domains = ", ".join(f"{k} 문항 {d['items']}·중복 {d['overlap']}·포함 {d['kept']}·문서 {d['docs']}→{d['docs_kept']}(중복 없는 문서 {d['docs_clean']})" for k, d in tc["domains"].items())
    lines = [f"- Train 동일 지문({tc['train_file']}, 공백 정규화 후 완전 일치, 문항별 train_context_overlap): 비율 {tc['ratio']} (실행 {tc['run_ratio']}),"
             f" 선택 {tc['selection']} — {domains}", "", "## Train 동일 지문 문항 지표 (ADR-019, 같은 문항별 결과에서 집계)", "",
             "| 집계 | 문항 수 | 모델 | " + " | ".join(METRIC_LABELS.values()) + " | 비고 |", "|---|---:|---|" + "---:|" * len(METRIC_LABELS) + "---|"]
    for key, label in VIEW_LABELS.items():
        v = views[key]
        name = f"{label} ({tc['ratio']})" if key == "mixed" else label
        for model, m in v["metrics"].items():
            lines.append(f"| {name} | {v['n']} | {model} | " + " | ".join(fmt_rate(m, k) for k in METRIC_LABELS) +
                         f" | {'' if v['complete'] else '일부만 실행(--run-train-context-ratio 1로 전부)'} |")
    lines += [f"| 차이(중복−깨끗) | - | {model} | " + " | ".join(pct(d[k]) for k in METRIC_LABELS) + " | |" for model, d in views["overlap_minus_clean"].items()]
    return lines


def make_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=10.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qa.step5_eval", description="STEP 5: one frozen retrieval per question, Base vs SFT on identical prompts")
    ap.add_argument("--questions", required=True, type=Path, help="qwen3_sft_final.jsonl from dataset-extract")
    ap.add_argument("--out", required=True, type=Path, help="output directory; reusing it reuses its frozen retrievals")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="stratified question limit across domains (0 = all)")
    ap.add_argument("--no-trace", action="store_true", help="disable OTLP (Langfuse/Tempo) span export during eval")
    ap.add_argument("--train-file", type=Path, help=f"Train SFT JSONL whose passages mark overlap items (default: {TRAIN_FILE} next to --questions)")
    ap.add_argument("--train-context-ratio", help="share of Train-passage items to keep, 0..1 (default EVAL_TRAIN_CONTEXT_RATIO or 0)")
    ap.add_argument("--run-train-context-ratio", help="share of Train-passage items to run, >= the ratio (default: the ratio); 1 fills every view")
    args = ap.parse_args(argv)
    load_dotenv()
    try:
        ratio = parse_ratio(args.train_context_ratio if args.train_context_ratio is not None else os.getenv("EVAL_TRAIN_CONTEXT_RATIO") or "0")
        run_ratio = parse_ratio(args.run_train_context_ratio) if args.run_train_context_ratio is not None else ratio
    except ValueError as exc:
        ap.error(f"train context ratio: {exc}")
    if run_ratio < ratio:
        ap.error(f"--run-train-context-ratio {run_ratio} is below the ratio {ratio}")
    train_file = args.train_file or args.questions.parent / TRAIN_FILE
    if not train_file.is_file():
        ap.error(f"Train file {train_file} not found: overlap items cannot be marked (pass --train-file)")
    models = {"base": EndpointConfig.from_env("BASE_LLM"), "sft": EndpointConfig.from_env("CENTRAL_LLM")}
    train = train_contexts(train_file)
    train_context = {"ratio": ratio, "run_ratio": run_ratio, "train_file": train_file.name, "selection": "sha256(doc_id\\nquestion) < ratio",
                     "domains": train_context_counts(args.questions, train, ratio, run_ratio)}
    questions = load_questions(args.questions, limit=args.limit, train=train, ratio=run_ratio)

    async def go() -> dict:
        async with make_client() as client:
            tracer = NoOpTracer() if args.no_trace else make_tracer(client)
            return await run_eval(client, questions, models, args.out, args.top_k, tracer=tracer, train_context=train_context)

    report = asyncio.run(go())
    print(json.dumps(report["summary"], ensure_ascii=False, indent=1))
    print(f"report: {os.path.join(args.out, 'report.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
