"""T-192 part 2: which real questions the fixed retry sends to TMAP POI (evidence.is_location_query), measured without TMAP or an LLM.

Today `poi_category` alone makes any question a location query, and the TMAP keyword is the question text itself (/qa carries no destination
name). Compared here: that rule (every question when the app sends a category) against the question's own words (evidence.LOCATION).
Populations, all real: Dev questions (qwen3_sft_dev.jsonl), the noised Dev queries, and, of both, those whose first search finds no evidence
(BM25 below the relevance floor), the only ones the retry sees; plus the place and request lines of qa/floor_negatives.txt, which are
what a location query looks like. Dev only (Final is refused).

    RAG_DATA_DIR=<output> uv run python -m qa.location_routing --dev <output>/qwen3_sft_dev.jsonl --noised <output>/ondevice_query_rewrite_dev.jsonl --out <dir>
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import evidence
import rag
from qa.retrieval_compare import load_dev, load_noised
from qa.rewrite_eval import below_floor

NEGATIVES = Path(__file__).parent / "floor_negatives.txt"


def routed(question: str, category: str | None = "x") -> bool:
    return evidence.is_location_query(question, category)


def count(items: list, label: str) -> dict:
    by_domain = Counter(i.domain_tag for i in items)
    hit = Counter(i.domain_tag for i in items if evidence.LOCATION.search(i.question))
    return {"set": label, "n": len(items), "today_with_category": len(items), "question_words": sum(hit.values()),
            "by_domain": {d: {"n": n, "question_words": hit[d]} for d, n in sorted(by_domain.items())}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", required=True, type=Path)
    ap.add_argument("--noised", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    index, floor = rag.current_index(), rag.relevance_floor().bm25
    dev = load_dev(args.dev)
    noised = load_noised(args.noised, dev)
    negatives = [q.strip() for q in NEGATIVES.read_text(encoding="utf-8").splitlines() if q.strip() and not q.startswith("#")]
    report = {"corpus_chunks": len(index.chunks), "floor_bm25": floor,
              "sets": [count(dev, "dev"), count(noised, "noised"), count(below_floor(dev, index, floor), "dev below floor"),
                       count(below_floor(noised, index, floor), "noised below floor")],
              "floor_negatives": {"n": len(negatives), "question_words": [q for q in negatives if evidence.LOCATION.search(q)],
                                  "no_question_words": [q for q in negatives if not evidence.LOCATION.search(q)]},
              "dev_question_words_examples": [i.question for i in dev if evidence.LOCATION.search(i.question)][:15]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "location_routing.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
