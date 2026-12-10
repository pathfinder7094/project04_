"""T-235: BM25 candidates re-ordered by the dense cosine of a real collection, measured offline before any serving setting changes.

One real fetch per query, cached in <out>/observed.pkl (delete it when the inputs or code change): BM25 at depth 50 with raw scores, and
rag.candidate_cosines (a read by point id from Qdrant Cloud plus the gateway's own query embedding) for those 50 chunks.
Everything else is computed from that file with the serving code's own rag.apply_rerank:
- ceiling: for each golden question BM25 misses, whether a chunk holding the golden span sits in BM25's top N, above or below the floor;
- grid: N x mode (cos, rrf, blend alpha) x floor order, on two paths: STEP 5 (no floor, whole pool) and the service (BM25 floor);
- selection: by document@3 on the Dev retrieval sample (qa.retrieval_eval.sample, seed 42, with its domain filter), never by the golden;
  the golden 55 only judges the chosen setting; the whole grid is printed;
- latency of the dense step (embedding + Qdrant) per pool size, cold calls (the first two) apart from the warm ones.
Final questions are refused.

    RAG_DATA_DIR=<served output> python -m qa.rerank_eval --gold <output>/gold_dev_v1.1.jsonl --eval-dir evaluation/dev/gold-dev-v1 \\
        --dev <output>/qwen3_sft_dev.jsonl --collection NAME=EMBEDDER --out <dir>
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
from qa import retrieval_compare, retrieval_eval

DEPTH = 50
POOLS = (5, 10, 20, 50)
MODES = [("cos", 0.5), ("rrf", 0.5), ("blend", 0.25), ("blend", 0.5), ("blend", 0.75)]
COLD = 2  # calls counted as cold in the latency table


async def observe(queries: list[tuple[str, str | None]], config: rag.QdrantConfig) -> list[dict]:
    index, out = rag.current_index(), []
    async with httpx.AsyncClient() as client:
        for question, domain in queries:
            ranked = index.scored(question, domain, DEPTH)
            cosines, info = await rag.candidate_cosines(client, config, question, [c for c, _ in ranked])
            out.append({"bm25": ranked, "cos": cosines, "info": info})
    return out


async def latency(queries: list[tuple[str, str | None]], config: rag.QdrantConfig, pool: int) -> list[float]:
    """Seconds of the dense step alone for the first `pool` BM25 candidates, as the service calls it."""
    index, out = rag.current_index(), []
    async with httpx.AsyncClient() as client:
        for question, domain in queries:
            head = [c for c, _ in index.scored(question, domain, pool)]
            started = time.perf_counter()
            await rag.candidate_cosines(client, config, question, head)
            out.append(time.perf_counter() - started)
    return out


def percentiles(seconds: list[float]) -> dict:
    warm = seconds[COLD:]
    return {"n": len(warm), "p50": round(float(np.percentile(warm, 50)), 4), "p95": round(float(np.percentile(warm, 95)), 4),
            "cold": [round(x, 3) for x in seconds[:COLD]]}


def arm(o: dict, cfg: rag.RerankConfig | None, floor: rag.Floor | None) -> list[dict]:
    """The chunks a query keeps: BM25 order or its reorder, then the floor when one applies (a rerank needs every pool chunk covered)."""
    ranked = o["bm25"]
    if cfg and all((c["doc_id"], c["page_or_row"]) in o["cos"] for c, _ in ranked[: cfg.pool]):
        ranked = rag.apply_rerank(ranked, o["cos"], cfg, floor)
    return [c for c, s in ranked if floor is None or s >= floor.bm25]


def ceiling(golden: list, obs: list[dict], floor: rag.Floor) -> dict:
    """Of the golden questions BM25 (no floor, top 3 v2) misses: how many have a span-holding chunk in BM25's top N, above/below the floor."""
    missed = [(g, o) for g, o in zip(golden, obs, strict=True) if not retrieval_compare.golden_ranks(g, arm(o, None, None))["evidence_in_prompt"]]
    out: dict = {"missed": len(missed), "by_pool": {}}
    for n in POOLS:
        above = below = 0
        for g, o in missed:
            pool = [(c, s) for c, s in o["bm25"][:n]]
            at = retrieval_compare.golden_ranks(g, [c for c, _ in pool])["evidence"]
            if at is not None:
                above, below = above + (pool[at - 1][1] >= floor.bm25), below + (pool[at - 1][1] < floor.bm25)
        out["by_pool"][n] = {"above_floor": above, "below_floor": below}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qa.rerank_eval", description=__doc__.splitlines()[0])
    ap.add_argument("--gold", required=True, type=Path)
    ap.add_argument("--eval-dir", required=True, type=Path)
    ap.add_argument("--dev", required=True, type=Path, help="qwen3_sft_dev.jsonl (Final is refused)")
    ap.add_argument("--collection", required=True, metavar="NAME=EMBEDDER")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--latency-pool", type=int, action="append", default=[], help="also time the dense step at this pool size (repeatable)")
    args = ap.parse_args(argv)
    from dotenv import load_dotenv
    load_dotenv()
    config = retrieval_compare.collection_config(args.collection)
    golden = retrieval_compare.load_golden(args.eval_dir, args.gold)
    dev = retrieval_eval.sample(retrieval_eval.load_questions(args.dev), 42)
    floor = rag.relevance_floor()
    sets = {"golden": [(g.question, None) for g in golden], "dev": [(d.question, d.domain_tag) for d in dev]}

    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "observed.pkl"
    if cache.exists():
        obs = pickle.loads(cache.read_bytes())
    else:
        obs = {name: asyncio.run(observe(qs, config)) for name, qs in sets.items()}
        cache.write_bytes(pickle.dumps(obs))

    seen: dict[tuple, bool] = {}  # the prompt only depends on the top 3, which most grid cells share

    def golden_hit(g, o, cfg, use_floor) -> bool:
        kept = arm(o, cfg, floor if use_floor else None)
        key = (g.gold_id, *((c["doc_id"], c["page_or_row"]) for c in kept[:3]))
        if key not in seen:
            seen[key] = bool(kept) and bool(retrieval_compare.golden_ranks(g, kept)["evidence_in_prompt"])
        return seen[key]

    def run(cfg, use_floor):
        return {g.gold_id: golden_hit(g, o, cfg, use_floor) for g, o in zip(golden, obs["golden"], strict=True)}

    base = {"step5": run(None, False), "service": run(None, True)}
    coverage = {name: sum(all((c["doc_id"], c["page_or_row"]) in o["cos"] for c, _ in o["bm25"]) for o in obs[name]) for name in obs}
    grid = []
    for n in POOLS:
        for mode, alpha in MODES:
            for floor_first in (True, False):
                cfg = rag.RerankConfig(qdrant=config, pool=n, mode=mode, alpha=alpha, floor_first=floor_first)
                row = {"pool": n, "mode": mode, "alpha": alpha if mode == "blend" else None, "floor_first": floor_first,
                       "dev_doc_at_3": sum(d.doc_id in {c["doc_id"] for c in arm(o, cfg, None)[:3]} for d, o in zip(dev, obs["dev"], strict=True)),
                       "dev_doc_at_3_service": sum(d.doc_id in {c["doc_id"] for c in arm(o, cfg, floor)[:3]} for d, o in zip(dev, obs["dev"], strict=True))}
                for path, use_floor in (("step5", False), ("service", True)):
                    got = run(cfg, use_floor)
                    row[path] = {"count": sum(got.values()), "gained": sorted(k for k, v in got.items() if v and not base[path][k]),
                                 "lost": sorted(k for k, v in got.items() if not v and base[path][k])}
                grid.append(row)
    dev_base = {"dev_doc_at_3": sum(d.doc_id in {c["doc_id"] for c in arm(o, None, None)[:3]} for d, o in zip(dev, obs["dev"], strict=True)),
                "dev_doc_at_3_service": sum(d.doc_id in {c["doc_id"] for c in arm(o, None, floor)[:3]} for d, o in zip(dev, obs["dev"], strict=True))}
    # selection rule (fixed before any run): highest Dev document@3 without the floor; ties to the smaller pool, then cos < rrf < blend, then floor_first
    order = {m: i for i, (m, _) in enumerate(MODES)}
    chosen = min(grid, key=lambda r: (-r["dev_doc_at_3"], r["pool"], order[r["mode"]], r["alpha"] or 0, not r["floor_first"]))
    timing = {}
    for pool in args.latency_pool:
        timing[pool] = percentiles(asyncio.run(latency(sets["golden"] + sets["dev"], config, pool)))
    result = {"corpus_version": corpus.searched(), "collection": config.collection, "embedder": config.embedder,
              "relevance_floor": dataclasses.asdict(floor), "golden_n": len(golden), "dev_sample_n": len(dev),
              "full_coverage_queries": coverage, "fetch_info": {name: [o["info"] for o in v][:2] for name, v in obs.items()},
              "baseline": {"step5": sum(base["step5"].values()), "service": sum(base["service"].values()), **dev_base},
              "ceiling": ceiling(golden, obs["golden"], floor), "grid": grid, "chosen": chosen, "latency_by_pool": timing}
    (args.out / "rerank_eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "grid"}, ensure_ascii=False, indent=1))
    lines = ["| pool | mode | alpha | floor_first | dev doc@3 | dev doc@3 (floor) | STEP5 골든 (얻음/잃음) | 서비스 골든 (얻음/잃음) |", "|---|---|---|---|---|---|---|---|"]
    for r in grid:
        lines.append(f"| {r['pool']} | {r['mode']} | {r['alpha']} | {r['floor_first']} | {r['dev_doc_at_3']} | {r['dev_doc_at_3_service']} | "
                     f"{r['step5']['count']} (+{len(r['step5']['gained'])}/−{len(r['step5']['lost'])}) | {r['service']['count']} (+{len(r['service']['gained'])}/−{len(r['service']['lost'])}) |")
    (args.out / "grid.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
