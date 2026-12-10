"""T-213 (contract v2.8.0): which passages a follow-up's current question accepts, measured on Dev (Final is refused).

No follow-up log exists, so each case is built from real Dev rows the way the app builds it: the previous turn is row A's answer_summary S,
query = "<S> <current question>" (RuleQueryRewriter), question = the current question.
- related: another Dev question on A's document
- elliptical: that question without the words S already says, after '그 ' (derived; only when something was removed and something is left)
- unrelated: a Dev question of another domain, after '그럼 '
The search is the live BM25 path with the relevance floor (rag.hybrid_retrieve, no Qdrant); the central-LLM rewrite retry is not run.
A rule keeps the passages it accepts. Rules are compared on one document-hash half and the other half is reported as holdout.

    RAG_DATA_DIR=<output> uv run python -m qa.followup_eval --questions <output>/qwen3_sft_dev.jsonl --out <dir>
"""

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path

import rag
from qa import links
from qa.calibrate_links import load_dev

THRESHOLDS = (0.22, 0.3, 0.4, 0.5, 0.6, 0.7)


def words_found(question: str, passage: str) -> float:
    words = links.core_words(question)
    return sum(w in passage.lower() for w in words) / len(words) if words else 1.0


def core_tokens(question: str, passage: str) -> float:
    words = links.core_words(question)
    return links.support(" ".join(words), passage) if words else 1.0


def idf_tokens(question: str, passage: str) -> float:
    """core_tokens with each token weighted by its BM25 idf in the corpus."""
    index = rag.current_index()
    tokens = set(rag.tokenize(" ".join(links.core_words(question))))
    n = len(index.chunks)
    weight = {t: math.log(1 + (n - len(index.postings.get(t, ())) + 0.5) / (len(index.postings.get(t, ())) + 0.5)) for t in tokens}
    have = set(rag.tokenize(passage))
    return sum(w for t, w in weight.items() if t in have) / sum(weight.values()) if tokens else 1.0


# weighted and idf were added after the first run showed that no raw/core/words setting met the criteria and rejected the bank case
RULES = {"none": None, "raw": links.support, "core": core_tokens, "words": words_found, "weighted": links.word_share, "idf": idf_tokens}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def elliptical(question: str, said: str) -> str | None:
    words = question.split()
    left = [w for w in words if not any(c in said for c in links.core_words(w))]
    return "그 " + " ".join(left) if left and len(left) < len(words) else None


def cases(rows: list[dict]) -> list[dict]:
    by_doc: dict[str, list[dict]] = {}
    for r in rows:
        by_doc.setdefault(r["doc_id"], []).append(r)
    out = []
    for doc, (a, *rest) in by_doc.items():
        said = a["output"]["answer_summary"]
        other = min((r for r in rows if r["domain_tag"] != a["domain_tag"]), key=lambda r: digest(doc + r["input"]["question"]))
        asked = {"unrelated": "그럼 " + other["input"]["question"]}
        if rest:
            asked["related"] = rest[0]["input"]["question"]
            if short := elliptical(rest[0]["input"]["question"], said):
                asked["elliptical"] = short
        half = "calibration" if int(digest(doc)[:2], 16) % 2 == 0 else "holdout"
        out += [{"doc": doc, "half": half, "kind": kind, "query": f"{said} {q}", "question": q} for kind, q in asked.items()]
    return out


async def retrieve(items: list[dict]) -> None:
    floor = rag.relevance_floor()
    for c in items:
        got = await rag.hybrid_retrieve(None, c["query"], None, 3, qdrant=None, floor=floor)
        c["passages"] = got.passages


def accepted(c: dict, rule: str, t: float) -> list:
    if RULES[rule] is None:
        return c["passages"]
    if links.missing_terms(c["question"], [f"{p.title_or_file} {p.text}" for p in c["passages"]], None):
        return []
    return [p for p in c["passages"] if RULES[rule](c["question"], f"{p.title_or_file} {p.text}") >= t]


def measure(items: list[dict], rule: str, t: float) -> dict:
    row = {}
    for half in ("calibration", "holdout"):
        for kind in ("unrelated", "related", "elliptical"):
            of = [c for c in items if c["half"] == half and c["kind"] == kind]
            had = [c for c in of if any(p.doc_id == c["doc"] for p in c["passages"])]  # today the previous document is returned
            kept = sum(any(p.doc_id == c["doc"] for p in accepted(c, rule, t)) for c in had)
            row[f"{half}:{kind}"] = {"n": len(of), "previous_doc_today": len(had), "previous_doc_kept": kept}
    return row


def markdown(report: dict) -> str:
    lines = ["| 규칙 | t | 절반 | 무관: 앞 문서 노출 / n | 관련 유지 | 생략형 유지 |", "| :-- | --: | :-- | --: | --: | --: |"]
    for r in report["rules"]:
        for half in ("calibration", "holdout"):
            u, rel, ell = (r["result"][f"{half}:{k}"] for k in ("unrelated", "related", "elliptical"))
            lines.append(f"| {r['rule']} | {r['t']} | {half} | {u['previous_doc_kept']}/{u['n']} ({u['previous_doc_kept'] / u['n']:.1%}) | "
                         + " | ".join(f"{x['previous_doc_kept']}/{x['previous_doc_today']} ({x['previous_doc_kept'] / x['previous_doc_today']:.1%})" for x in (rel, ell)) + " |")
    return "\n".join(lines)


def build(questions: Path) -> dict:
    items = cases(load_dev(questions))
    asyncio.run(retrieve(items))
    grid = [("none", 0.0)] + [(rule, t) for rule in RULES if RULES[rule] for t in THRESHOLDS]
    return {"questions": questions.name, "floor_bm25": rag.relevance_floor().bm25, "corpus_chunks": len(rag.current_index().chunks),
            "rules": [{"rule": rule, "t": t, "result": measure(items, rule, t)} for rule, t in grid]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, type=Path, help="qwen3_sft_dev.jsonl (Final is refused)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    report = build(args.questions)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "followup.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "followup.md").write_text(markdown(report) + "\n", encoding="utf-8")
    print(markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
