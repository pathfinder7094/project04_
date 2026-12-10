"""Calibrates the evidence-link criteria (docs/GLOSSARY.md evidence_links, suggestions) and writes qa/evidence_link.json.

Both criteria use support: the share of a text's tokens (rag.tokenize) found in a passage. A template line links to a
citation, and a suggested question is backed by a passage, when support reaches its threshold.

collect: Dev questions on a document-disjoint half (hash of doc_id) are answered by the central LLM from their gold
passage alone (the QA prompt, one passage), so every answer line comes from that passage. The lines are saved.
calibrate: positives are each line (or Dev question) against its gold passage. Line negatives are the same line against the
top BM25 chunks of other documents for that question (the model never saw them; qa cites such chunks beside the source).
Question negatives are the gold passages of other documents in the same domain: a suggestion is searched only inside its
entity/category scope, so what it must reject is content from outside it. BM25 negatives would not do for questions,
because BM25 picks chunks that share the question's words (measured: median support 0.52 vs 0.48 for the gold passage). The threshold maximises Youden's J on
the calibration half (ties go to the lower threshold); precision and recall are re-measured on the other half. Final
questions are refused.

    RAG_DATA_DIR=<output> uv run python -m qa.calibrate_links collect --questions <output>/qwen3_sft_dev.jsonl --n 30
    RAG_DATA_DIR=<output> uv run python -m qa.calibrate_links calibrate --questions <output>/qwen3_sft_dev.jsonl

scope (T-077): how well the question check rejects candidates inside one entity scope. Positives are Dev questions of documents
tagged with the entity; negatives are Dev questions of another entity's documents with that entity's name swapped for the
scope's, so the scope name is always present. Each is checked as a suggestion is (local in-scope BM25 top 3, support >= the
question threshold). Writes a JSON report to --out.

    RAG_DATA_DIR=<output> uv run python -m qa.calibrate_links scope --questions <output>/qwen3_sft_dev.jsonl --out <file>
"""

import argparse
import asyncio
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

import corpus
import rag
from qa.context_prompt import DEFAULT_BUDGET, Passage, _cap, build_prompt, estimate_tokens
from qa.links import missing_terms, support, thresholds
from qa.model_client import Completion, EndpointConfig, complete
from qa.service import parse_template

SAMPLES = Path(__file__).with_name("link_samples.jsonl")
OUT = Path(__file__).with_name("evidence_link.json")
GRID = [i / 100 for i in range(101)]
NEGATIVES_PER_ITEM = 2


def half(doc_id: str) -> str:
    return "calibration" if hashlib.sha256(doc_id.encode()).digest()[0] % 2 == 0 else "holdout"


def load_dev(path: Path) -> list[dict]:
    if "final" in path.name.lower():
        raise SystemExit("Final questions are refused: calibrate on Dev only")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sorted(rows, key=lambda r: (hashlib.sha256(r["doc_id"].encode()).hexdigest(), r["input"]["question"]))


def gold(row: dict) -> str:
    """The gold passage as the gateway would send it: capped to the per-passage budget."""
    p = Passage(row["doc_id"], "", row["domain_tag"], "", "", row["input"]["context"])
    return _cap(p, DEFAULT_BUDGET.max_passage_tokens, estimate_tokens).text


def lines(template: dict) -> list[str]:
    return [t for t in [template["answer_summary"], *template["action_steps"], *template["key_conditions"], template["evidence_quote"]] if t.strip()]


async def collect(questions: Path, n: int) -> int:
    config = EndpointConfig.from_env()
    if config is None:
        raise SystemExit("central LLM not configured")
    done = {json.loads(line)["question"] for line in SAMPLES.read_text(encoding="utf-8").splitlines()} if SAMPLES.exists() else set()
    rows, seen_docs = [], set()
    for r in load_dev(questions):  # one question per document, both halves
        if r["doc_id"] not in seen_docs:
            seen_docs.add(r["doc_id"])
            rows.append(r)
    rows = rows[:n]
    async with httpx.AsyncClient() as client:
        for r in rows:
            if r["input"]["question"] in done:
                continue
            built = build_prompt(r["input"]["question"], [Passage(r["doc_id"], "", r["domain_tag"], "", "", gold(r))], config.budget)
            out = await complete(client, config, built.messages, max_tokens=DEFAULT_BUDGET.max_output_tokens, trace_id=f"calibrate-links-{r['doc_id']}")
            record = {"doc_id": r["doc_id"], "question": r["input"]["question"], "model_version": config.model_version}
            try:
                record["template"] = parse_template(out.text).model_dump() if isinstance(out, Completion) else None
                record["error"] = None if isinstance(out, Completion) else f"{out.kind}: {out.detail}"
            except ValueError as exc:
                record |= {"template": None, "error": f"bad_response: {type(exc).__name__}"}
            with SAMPLES.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(record["doc_id"], record["error"] or "ok", flush=True)
    return 0


def choose(pos: list[float], neg: list[float]) -> dict:
    def rates(t: float) -> tuple[float, float]:
        return sum(p >= t for p in pos) / len(pos), sum(x >= t for x in neg) / len(neg)

    best = max(GRID, key=lambda t: (rates(t)[0] - rates(t)[1], -t))
    tpr, fpr = rates(best)
    return {"threshold": best, "tpr": round(tpr, 4), "fpr": round(fpr, 4), "positives": len(pos), "negatives": len(neg)}


def precision(pos: list[float], neg: list[float], t: float) -> dict:
    tp, fp = sum(p >= t for p in pos), sum(x >= t for x in neg)
    return {"precision": round(tp / (tp + fp), 4) if tp + fp else None, "recall": round(tp / len(pos), 4) if pos else None, "positives": len(pos), "negatives": len(neg)}


def bm25_negatives(r: dict) -> list[str]:
    """Other documents' top BM25 chunks for the question: what qa cites next to the source (lexically close by construction)."""
    return [c["text"] for c, _ in rag.current_index().scored(r["input"]["question"], r["domain_tag"], 10) if c["doc_id"] != r["doc_id"]][:NEGATIVES_PER_ITEM]


def other_document_negatives(dev: list[dict]):
    """Gold passages of the next documents of the same domain: content outside the scope a suggestion must stay in."""
    by_domain: dict[str, list[dict]] = {}
    for r in dev:
        if all(x["doc_id"] != r["doc_id"] for x in by_domain.setdefault(r["domain_tag"], [])):
            by_domain[r["domain_tag"]].append(r)

    def negatives(r: dict) -> list[str]:
        docs = by_domain[r["domain_tag"]]
        i = next(k for k, x in enumerate(docs) if x["doc_id"] == r["doc_id"])
        return [gold(docs[(i + k) % len(docs)]) for k in range(1, NEGATIVES_PER_ITEM + 1) if len(docs) > k]

    return negatives


def pairs(items: list[tuple[dict, list[str]]], negatives_of) -> dict[str, tuple[list[float], list[float]]]:
    """(Dev row, texts) -> per half: support of each text in its gold passage, and in that row's negative passages."""
    out = {"calibration": ([], []), "holdout": ([], [])}
    for r, texts in items:
        negatives = negatives_of(r)
        pos, neg = out[half(r["doc_id"])]
        for text in texts:
            pos.append(support(text, gold(r)))
            neg += [support(text, n) for n in negatives]
    return out


def calibrate(questions: Path) -> dict:
    dev = {r["input"]["question"]: r for r in load_dev(questions)}
    samples = [json.loads(line) for line in SAMPLES.read_text(encoding="utf-8").splitlines() if line.strip()]
    answered = [(s, dev[s["question"]]) for s in samples if s["template"] and s["question"] in dev]
    line_pairs = pairs([(r, lines(s["template"])) for s, r in answered], bm25_negatives)
    quoted = [(s["template"]["evidence_quote"], r) for s, r in answered if s["template"]["evidence_quote"].strip()]
    exact = sum(" ".join(q.split()) in " ".join(gold(r).split()) for q, r in quoted)
    question_pairs = pairs([(r, [r["input"]["question"]]) for r in dev.values()], other_document_negatives(list(dev.values())))
    result = {}
    for name, got in (("line", line_pairs), ("question", question_pairs)):
        chosen = choose(*got["calibration"])
        result[name] = chosen["threshold"]
        result[f"{name}_calibration"] = {**chosen, "holdout": precision(*got["holdout"], chosen["threshold"])}
    result["calibration"] = {
        "generated_at": datetime.now(UTC).isoformat(), "questions": questions.name, "split": "sha256(doc_id)[0] % 2", "negatives_per_item": NEGATIVES_PER_ITEM,
        "negatives": {"line": "top BM25 chunks of other documents for the question (what qa cites beside the source)",
                      "question": "gold passages of other documents in the same domain (outside the entity/category scope)"},
        "answers": len(answered), "failed_answers": len(samples) - len(answered), "model_version": samples[0]["model_version"] if samples else None,
        "evidence_quote_exact_in_gold": f"{exact}/{len(quoted)}",
        "rule": "link a line to a citation, or back a question with a passage, when its support (share of its tokens in the passage) reaches the threshold",
    }
    return result


SCOPE_PER_ENTITY = 10
SCOPE_TOP_K = 3  # as destination.TOP_K


def backed(question: str, entity: str) -> bool:
    t = thresholds().question
    chunks = [c for c, _ in rag.current_index().in_scope(question, entity=entity, category=None, top_k=SCOPE_TOP_K)]
    texts = [f"{c['title_or_file']} {c['text']}" for c in chunks]
    return not missing_terms(question, texts, entity) and any(support(question, c["text"]) >= t for c in chunks)


def scope_check(questions: Path) -> dict:
    index = rag.current_index()
    doc_entities: dict[str, set[str]] = {}
    for c, (_, ents) in zip(index.chunks, index.tags, strict=True):
        doc_entities.setdefault(c["doc_id"], set()).update(ents)
    by_entity: dict[str, list[str]] = {}
    for r in load_dev(questions):
        ents = doc_entities.get(r["doc_id"], set())
        if len(ents) == 1:
            by_entity.setdefault(next(iter(ents)), []).append(r["input"]["question"])
    names = sorted(by_entity)
    rows = []
    for name in names:
        positives = by_entity[name][:SCOPE_PER_ENTITY]
        swapped = [q.replace(other, name) for other in names if other != name for q in by_entity[other] if other in q]
        negatives = sorted(swapped, key=lambda q: hashlib.sha256(q.encode()).hexdigest())[:SCOPE_PER_ENTITY]
        rows.append({"entity": name, "positives": len(positives), "positives_passed": sum(backed(q, name) for q in positives),
                     "negatives": len(negatives), "negatives_rejected": sum(not backed(q, name) for q in negatives)})
    pos, neg = sum(r["positives"] for r in rows), sum(r["negatives"] for r in rows)
    return {
        "generated_at": datetime.now(UTC).isoformat(), "questions": questions.name, "corpus_version": corpus.searched(), "threshold": thresholds().question,
        "positives": pos, "positive_pass_rate": round(sum(r["positives_passed"] for r in rows) / pos, 4) if pos else None,
        "negatives": neg, "negative_reject_rate": round(sum(r["negatives_rejected"] for r in rows) / neg, 4) if neg else None,
        "search": "local in-scope BM25 top 3 (no Qdrant)", "per_entity": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qa.calibrate_links", description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["collect", "calibrate", "scope"])
    ap.add_argument("--questions", required=True, type=Path, help="qwen3_sft_dev.jsonl (Final is refused)")
    ap.add_argument("--n", type=int, default=30, help="collect: Dev documents to answer")
    ap.add_argument("--out", type=Path, help="scope: report file")
    args = ap.parse_args(argv)
    load_dotenv()
    if args.step == "collect":
        return asyncio.run(collect(args.questions, args.n))
    if args.step == "scope":
        report = scope_check(args.questions)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "per_entity"}, ensure_ascii=False, indent=1))
        return 0
    result = calibrate(args.questions)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
