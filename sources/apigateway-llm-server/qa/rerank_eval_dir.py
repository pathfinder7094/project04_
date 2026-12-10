"""T-243: a STEP 5 eval directory whose frozen retrieval is the BM25 search with the dense rerank on (T-235), everything else the BM25 set's own.

Same questions (each qid's raw question as frozen in the BM25 eval dir), top_k 3, no floor, no domain filter (STEP 5's conditions); the search is
rag.hybrid_retrieve with a RerankConfig, i.e. the serving code. The result (questions.jsonl, retrievals.json, report.json) goes through
`qa.step5_offline export --passage-rule fill-question` like step5-gold-dev-v2. Before reranking, the same call without it must give back the BM25 set's
frozen passages exactly (else the corpus or code differs and nothing is written). A per-question record of what the rerank changed is written next to it.
Dev only (a Final eval directory is refused).

    RAG_DATA_DIR=<served output> python -m qa.rerank_eval_dir --eval-dir <.../evaluation/dev/gold-dev-v1> --out <.../evaluation/dev/gold-dev-v2-rerank> \\
        --collection NAME=EMBEDDER [--pool 20 --mode blend --alpha 0.5] --changes <diagnostics json>
"""

import argparse
import asyncio
import dataclasses
import json
import shutil
from pathlib import Path

import httpx

import rag
from qa import retrieval_compare
from tracing import sanitize


async def search(questions: dict[str, str], cfg: rag.RerankConfig | None) -> dict[str, rag.Retrieval]:
    async with httpx.AsyncClient() as client:
        return {qid: await rag.hybrid_retrieve(client, q, None, 3, qdrant=None, rerank=cfg) for qid, q in questions.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qa.rerank_eval_dir", description=__doc__.splitlines()[0])
    ap.add_argument("--eval-dir", required=True, type=Path, help="the BM25 eval dir (evaluation/dev/gold-dev-v1)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--collection", required=True, metavar="NAME=EMBEDDER")
    ap.add_argument("--pool", type=int, default=20)
    ap.add_argument("--mode", default="blend")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--changes", required=True, type=Path, help="where to write the per-question rerank record")
    args = ap.parse_args(argv)
    if "final" in args.eval_dir.parts:
        raise SystemExit("Dev golden only: a Final eval directory is refused")
    from dotenv import load_dotenv
    load_dotenv()
    cfg = rag.RerankConfig(qdrant=retrieval_compare.collection_config(args.collection), pool=args.pool, mode=args.mode, alpha=args.alpha)
    report = json.loads((args.eval_dir / "report.json").read_text(encoding="utf-8"))
    frozen = json.loads((args.eval_dir / "retrievals.json").read_text(encoding="utf-8"))
    questions = {qid: f["question"] for qid, f in frozen.items()}

    plain = asyncio.run(search(questions, None))
    for qid, got in plain.items():
        if sanitize([dataclasses.asdict(p) for p in got.passages]) != frozen[qid]["passages"]:  # the frozen file is stored sanitized
            raise SystemExit(f"{qid}: BM25 without rerank differs from the frozen passages; wrong corpus or code, nothing written")
    ranked = asyncio.run(search(questions, cfg))
    bad = {qid: got.rerank.get("fallback") for qid, got in ranked.items() if not got.rerank.get("applied")}
    if bad:
        raise SystemExit(f"rerank not applied for {len(bad)} questions ({set(bad.values())}); nothing written")

    out = sanitize({qid: {"question": q, "source": got.source, "fallback": got.fallback, "passages": [dataclasses.asdict(p) for p in got.passages]}
                    for (qid, q), got in zip(questions.items(), ranked.values(), strict=True)})
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.eval_dir / "questions.jsonl", args.out / "questions.jsonl")
    (args.out / "retrievals.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    report["run_id"] = args.out.name
    report["conditions"]["retrieval"] = (f"raw single question, BM25 top {cfg.pool} reordered by dense cosine (collection {cfg.qdrant.collection}, mode {cfg.mode} alpha {cfg.alpha}), "
                                         "top 3, searched once, frozen in retrievals.json, same order for every model")
    before = sum(i["gold_hit"] for i in report["items"])
    for it in report["items"]:
        it["gold_hit"] = it["doc_id"] in {p["doc_id"] for p in out[it["qid"]]["passages"]}
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    label = lambda p: f"{p['doc_id']}#{p['page_or_row']}"  # noqa: E731
    changes = {qid: {"gold_doc": next(i["doc_id"] for i in report["items"] if i["qid"] == qid),
                     "bm25_top3": [label(p) for p in frozen[qid]["passages"]], "rerank_top3": [label(p) for p in out[qid]["passages"]],
                     "changed": ranked[qid].rerank["changed"], "moved": ranked[qid].rerank["moved"], "rows": ranked[qid].rerank["rows"],
                     "embed_ms": ranked[qid].rerank["embed_ms"], "qdrant_ms": ranked[qid].rerank["qdrant_ms"]} for qid in out}
    args.changes.parent.mkdir(parents=True, exist_ok=True)
    args.changes.write_text(json.dumps({"config": {"collection": cfg.qdrant.collection, "embedder": cfg.qdrant.embedder, "pool": cfg.pool, "mode": cfg.mode, "alpha": cfg.alpha},
                                        "questions": changes}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    same = sum(c["bm25_top3"] == c["rerank_top3"] for c in changes.values())
    print(f"{len(out)} questions, gold_hit (doc in top 3) {before}->{sum(i['gold_hit'] for i in report['items'])}, same ordered top 3 {same}, "
          f"same chunk set {sum(set(c['bm25_top3']) == set(c['rerank_top3']) for c in changes.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
