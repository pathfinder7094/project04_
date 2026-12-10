"""T-232: dense search only when BM25 finds nothing above the relevance floor, measured offline before any service change.

The served path today keeps BM25 passages that clear the floor (rag.relevance_floor) and runs the fixed retry when none do.
The fallback arm keeps those passages untouched and, only for a query with no BM25 passage above the floor, takes the top 3
chunks of a Qdrant collection's dense search whose cosine reaches a dense floor (each dense window mapped to the served
chunk's full text by doc_id and page_or_row, as scoped_retrieve does).

Reported:
- Dev golden (gold_dev_v1.1, no domain, top 3 cut by the v2 rule as STEP 5 froze it): BM25 without a floor (the STEP 5 number),
  BM25 with the floor (the service), and the fallback arm; each golden question's group: above the floor with or without its
  evidence, below the floor inside or outside BM25's no-floor hits; the ceiling (dense top 3 with no dense floor).
- The dense floor, chosen on Dev only: the queries that reach the fallback, Dev questions (qa.retrieval_eval sample, seed 42)
  whose gold document the dense top 3 holds as positives and the out-of-corpus queries of qa/floor_negatives.txt as negatives;
  Youden's J on a 0.01 cosine grid as qa.calibrate_floor does, ties to fewer negatives passing, then to the higher floor.
- Latency of the dense step (query embedding through the gateway's own embedder + Qdrant) for the queries that reach it.
Final questions are refused. Nothing here changes a serving setting.

    RAG_DATA_DIR=<served output> uv run python -m qa.dense_fallback_eval --gold <output>/gold_dev_v1.1.jsonl \\
        --eval-dir evaluation/dev/gold-dev-v1 --dev <output>/qwen3_sft_dev.jsonl --collection NAME=EMBEDDER --out <dir>
"""

import argparse
import asyncio
import dataclasses
import json
import pickle
import time
from pathlib import Path

import httpx
import numpy as np

import corpus
import rag
from qa import calibrate_floor, retrieval_compare, retrieval_eval

TOP_K = 3
DEPTH = max(TOP_K * 3, 10)  # the service's search depth for top_k 3 (hybrid_retrieve)


async def observe(queries: list[str], config: rag.QdrantConfig) -> list[dict]:
    """Per query: BM25 at the service depth with raw scores, and the dense windows of the collection with the call's seconds."""
    index, out = rag.current_index(), []
    async with httpx.AsyncClient() as client:
        for q in queries:
            started = time.perf_counter()
            dense = await rag.qdrant_search(client, config, q, None, DEPTH)
            out.append({"bm25": index.scored(q, None, DEPTH), "dense": dense, "seconds": time.perf_counter() - started})
    return out


def above_floor(o: dict, floor: rag.Floor) -> list[dict]:
    return [c for c, s in o["bm25"] if s >= floor.bm25][:TOP_K]


def dense_hits(o: dict, chunks: dict, dense_floor: float) -> list[dict]:
    """The dense top 3 chunks reaching the floor, each once at its best window, with the served chunk's full text."""
    out: dict[tuple[str, str], dict] = {}
    for c, s in o["dense"]:
        key = (c["doc_id"], c["page_or_row"])
        if s >= dense_floor and key not in out:
            out[key] = chunks.get(key, c)
    return list(out.values())[:TOP_K]


def best_cosine(o: dict) -> float:
    return max((s for _, s in o["dense"]), default=-1.0)


def choose_dense_floor(pos: list[dict], neg: list[dict]) -> tuple[float, dict]:
    """pos: below-floor Dev queries {cos, correct} (correct = gold doc in the dense top 3); neg: below-floor negatives {cos}."""
    def rates(f: float) -> tuple[float, float]:
        return (sum(p["correct"] and p["cos"] >= f for p in pos) / max(len(pos), 1), sum(n["cos"] >= f for n in neg) / max(len(neg), 1))

    best = max(((r - n, -n, f) for f in calibrate_floor.DENSE_GRID for r, n in [rates(f)]))
    f = best[2]
    r, n = rates(f)
    return f, {"rescued_share": round(r, 4), "negative_pass": round(n, 4), "positives": len(pos), "negatives": len(neg)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qa.dense_fallback_eval", description=__doc__.splitlines()[0])
    ap.add_argument("--gold", required=True, type=Path)
    ap.add_argument("--eval-dir", required=True, type=Path)
    ap.add_argument("--dev", required=True, type=Path, help="qwen3_sft_dev.jsonl (Final is refused)")
    ap.add_argument("--collection", required=True, metavar="NAME=EMBEDDER")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    from dotenv import load_dotenv
    load_dotenv()
    config = retrieval_compare.collection_config(args.collection)
    golden = retrieval_compare.load_golden(args.eval_dir, args.gold)
    dev = retrieval_eval.sample(retrieval_eval.load_questions(args.dev), 42)
    negatives = calibrate_floor.load_negatives()
    floor, chunks = rag.relevance_floor(), {(c["doc_id"], c["page_or_row"]): c for c in rag.current_index().chunks}

    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "observed.pkl"  # one real fetch per query; reruns score the same results
    if cache.exists():
        obs = pickle.loads(cache.read_bytes())
    else:
        obs = {name: asyncio.run(observe(qs, config)) for name, qs in
               (("golden", [g.question for g in golden]), ("dev", [d.question for d in dev]), ("negatives", negatives))}
        cache.write_bytes(pickle.dumps(obs))

    # dense floor: Dev only, the queries that reach the fallback
    pos = [{"cos": best_cosine(o), "correct": d.doc_id in {c["doc_id"] for c in dense_hits(o, chunks, -1.0)}}
           for d, o in zip(dev, obs["dev"], strict=True) if not above_floor(o, floor)]
    neg = [{"cos": best_cosine(o), "query": q} for q, o in zip(negatives, obs["negatives"], strict=True) if not above_floor(o, floor)]
    dense_floor, calib = choose_dense_floor(pos, neg)
    calib |= {"dev_questions": len(dev), "dev_below_floor": len(pos), "negatives_total": len(negatives),
              "negatives_above_bm25_floor": len(negatives) - len(neg),
              "negatives_passing_dense": [n["query"] for n in neg if n["cos"] >= dense_floor]}

    def scored(item, passages: list[dict]) -> bool:
        return bool(passages) and bool(retrieval_compare.golden_ranks(item, passages)["evidence_in_prompt"])

    rows = []
    for g, o in zip(golden, obs["golden"], strict=True):
        kept = above_floor(o, floor)
        rows.append({"gold_id": g.gold_id, "bm25_no_floor": scored(g, [c for c, _ in o["bm25"]]), "above_floor": bool(kept),
                     "bm25_floor": scored(g, kept), "ceiling": None if kept else scored(g, dense_hits(o, chunks, -1.0)),
                     "fallback": scored(g, kept or dense_hits(o, chunks, dense_floor)), "best_cosine": round(best_cosine(o), 4),
                     "dense_seconds": round(o["seconds"], 4)})
    count = lambda key: sum(bool(r[key]) for r in rows)  # noqa: E731
    base = {r["gold_id"] for r in rows if r["bm25_no_floor"]}
    groups = {"above_floor_kept": [r["gold_id"] for r in rows if r["above_floor"] and r["bm25_floor"]],
              "above_floor_lost": [r["gold_id"] for r in rows if r["above_floor"] and r["bm25_no_floor"] and not r["bm25_floor"]],
              "below_floor_at_risk": [r["gold_id"] for r in rows if not r["above_floor"] and r["bm25_no_floor"]],
              "below_floor_rescuable": [r["gold_id"] for r in rows if not r["above_floor"] and not r["bm25_no_floor"]]}
    reached = [o["seconds"] for o in obs["golden"] + obs["dev"] + obs["negatives"] if not above_floor(o, floor)]
    result = {
        "corpus_version": corpus.searched(), "collection": config.collection, "embedder": config.embedder,
        "relevance_floor": dataclasses.asdict(floor), "dense_floor": dense_floor, "dense_floor_calibration": calib,
        "golden": {"n": len(rows), "bm25_no_floor": count("bm25_no_floor"), "bm25_floor": count("bm25_floor"),
                   "fallback": count("fallback"), "ceiling_below_floor": count("ceiling"),
                   "gained_vs_no_floor": sorted({r["gold_id"] for r in rows if r["fallback"]} - base),
                   "lost_vs_no_floor": sorted(base - {r["gold_id"] for r in rows if r["fallback"]}), "groups": groups},
        "dense_step_seconds": {"n": len(reached), "p50": round(float(np.percentile(reached, 50)), 4),
                               "p95": round(float(np.percentile(reached, 95)), 4)} if reached else None,
        "rows": rows}
    (args.out / "dense_fallback.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
