"""Calibrates the relevance floor (docs/GLOSSARY.md relevance_floor, DQ-009) and writes qa/relevance_floor.json.

Positives: Dev questions, the document-diverse sample of qa.retrieval_eval (seed 42). Negatives: qa/floor_negatives.txt
(POI names and requests the corpus does not answer). Each query is searched as the service does (no domain filter) and keeps
its best raw scores: BM25 and Qdrant cosine. A query counts as found when either reaches its floor; the floor pair
maximising positive retention minus negative pass-through is chosen (cosine on a 0.01 grid, BM25 over observed scores
rounded to 0.1). A second Dev sample with
other questions (seed 7) re-checks retention. Final questions are refused.
Destination retention (DQ-010, T-077): short destination queries built from the latest place index (each entity name alone
and with each name suffix) are scored the same way; the share passing the floor shows how much the v2.1.0 path (floor on)
keeps, and why the briefing path uses the index match instead. The corpus_version searched is recorded.

    RAG_DATA_DIR=<output> uv run python -m qa.calibrate_floor --questions <output>/qwen3_sft_dev.jsonl
"""

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

import corpus
import place_index
import rag
from qa import retrieval_eval

NEGATIVES = Path(__file__).with_name("floor_negatives.txt")
DENSE_GRID = [i / 100 for i in range(101)]


def load_negatives(path: Path = NEGATIVES) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]


def rate(points: list[dict[str, float]], floor: rag.Floor) -> float:
    return sum(floor.clears(p) for p in points) / len(points)


def choose(positives: list[dict[str, float]], negatives: list[dict[str, float]]) -> tuple[rag.Floor, dict]:
    """Youden's J over the grid; ties go to fewer negatives passing, then to the higher floors."""
    observed = {round(p.get("bm25", 0.0), 1) for p in positives + negatives}
    bm25_grid = sorted(observed | {max(observed) + 1})  # the top value passes nothing: BM25 off
    best = max(((rate(positives, f) - rate(negatives, f), -rate(negatives, f), f.dense, f.bm25, f)
                for f in (rag.Floor(dense=d, bm25=b) for d in DENSE_GRID for b in bm25_grid)), key=lambda t: t[:4])
    floor = best[-1]
    return floor, {"positive_retention": round(rate(positives, floor), 4), "negative_block": round(1 - rate(negatives, floor), 4)}


def destination_queries(index: place_index.PlaceCategoryIndex) -> list[str]:
    return [q for e in index.entities for q in (e.name, *(f"{e.name} {s}" for s in index.name_suffixes))]


async def best_scores(client: httpx.AsyncClient, config: rag.QdrantConfig, query: str) -> dict[str, float]:
    lexical = rag.current_index().scored(query, None, 10)
    dense = await rag.qdrant_search(client, config, query, None, 10)
    return {"bm25": lexical[0][1] if lexical else 0.0, "dense": dense[0][1] if dense else -1.0}


async def run(questions: Path) -> dict:
    config = rag.QdrantConfig.from_env()
    if config is None:
        raise SystemExit("QDRANT_URL/QDRANT_COLLECTION not set: the dense floor needs Qdrant")
    config = rag.QdrantConfig(config.url, config.collection, config.api_key, timeout_s=15.0)
    items = retrieval_eval.load_questions(questions)
    calib = retrieval_eval.sample(items, 42)
    taken = {x.question for x in calib}
    holdout = [x for x in retrieval_eval.sample(items, 7) if x.question not in taken]
    negatives = load_negatives()
    latest = place_index.latest()
    destinations = destination_queries(latest[1]) if latest else []
    previous = rag.relevance_floor()
    async with httpx.AsyncClient() as client:
        pos = [await best_scores(client, config, x.question) for x in calib]
        hold = [await best_scores(client, config, x.question) for x in holdout]
        neg = [await best_scores(client, config, q) for q in negatives]
        dest = [await best_scores(client, config, q) for q in destinations]
    floor, stats = choose(pos, neg)
    alone = {name: choose([{name: p[name]} for p in pos], [{name: n[name]} for n in neg]) for name in ("bm25", "dense")}
    return {
        "dense": floor.dense, "bm25": floor.bm25,
        "rule": "evidence when Qdrant cosine >= dense or raw BM25 >= bm25 (per chunk)",
        "calibration": {
            "generated_at": datetime.now(UTC).isoformat(), "questions": questions.name, "seed": 42, "positives": len(pos),
            "negatives": len(neg), "negatives_file": NEGATIVES.name, "collection": config.collection, **stats,
            "holdout_seed": 7, "holdout_positives": len(hold), "holdout_retention": round(rate(hold, floor), 4),
            "single_retriever": {name: {"floor": getattr(f, name), **s} for name, (f, s) in alone.items()},
            "negatives_passing": [q for q, n in zip(negatives, neg, strict=True) if floor.clears(n)],
            "corpus_version": corpus.searched(),
            "destination_retention": {
                "index_version": latest[0].version if latest else None, "queries": len(dest),
                "retention": round(rate(dest, floor), 4) if dest else None,
                "previous_floor": {"dense": previous.dense, "bm25": previous.bm25, "retention": round(rate(dest, previous), 4) if dest else None},
                "passing": [q for q, d in zip(destinations, dest, strict=True) if floor.clears(d)],
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qa.calibrate_floor", description=__doc__.splitlines()[0])
    ap.add_argument("--questions", required=True, type=Path, help="qwen3_sft_dev.jsonl (Final is refused)")
    ap.add_argument("--out", type=Path, default=rag.FLOOR_FILE)
    args = ap.parse_args(argv)
    load_dotenv()
    result = asyncio.run(run(args.questions))
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
