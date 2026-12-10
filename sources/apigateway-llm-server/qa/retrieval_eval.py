"""Dense vs BM25 vs hybrid (RRF) recall@k on the document-diverse Dev sample (H-T046R, DQ-001 method).

Sample: Dev questions, one per corporate_dart / finance_legal_proc document and up to five per legal_statute document
(only 10 legal documents), seed 42, domain filter. A hit means the gold doc_id is among the top k results.
Final questions are refused: retrieval settings are chosen on Dev only.

    uv run python -m qa.retrieval_eval --questions <output>/qwen3_sft_dev.jsonl --out <dir>
"""

import argparse
import asyncio
import dataclasses
import json
import random
from collections import Counter
from collections.abc import Awaitable, Callable
from math import comb
from pathlib import Path

import httpx
from dotenv import load_dotenv

import corpus
import rag

PER_DOC = {"legal_statute": 5}


@dataclasses.dataclass(frozen=True)
class Item:
    doc_id: str
    domain_tag: str
    question: str


Retriever = Callable[[Item], Awaitable[list[str]]]  # ranked doc_ids


def load_questions(path: Path) -> list[Item]:
    if "final" in path.name.lower():
        raise ValueError(f"Final questions must not choose retrieval settings: {path.name}")
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return [Item(r["doc_id"], r["domain_tag"], r["input"]["question"]) for r in rows]


def sample(items: list[Item], seed: int = 42) -> list[Item]:
    by_doc: dict[str, list[Item]] = {}
    for item in sorted(set(items), key=lambda x: (x.doc_id, x.question)):
        by_doc.setdefault(item.doc_id, []).append(item)
    rng = random.Random(seed)
    return [x for qs in by_doc.values() for x in rng.sample(qs, min(PER_DOC.get(qs[0].domain_tag, 1), len(qs)))]


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial (p=0.5) on discordant pairs."""
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n) if n else 1.0


def _summary(rows: list[dict], names: list[str]) -> dict:
    base = names[0]
    out = {"n": len(rows), "gold_docs": len({r["doc_id"] for r in rows}), "recall": {m: sum(r["hits"][m] for r in rows) for m in names}}
    paired = {}
    for m in names[1:]:
        wins = sum(r["hits"][m] and not r["hits"][base] for r in rows)
        losses = sum(r["hits"][base] and not r["hits"][m] for r in rows)
        paired[m] = {"wins": wins, "losses": losses, "p": sign_test(wins, losses)}
    out[f"vs_{base}"] = paired
    return out


async def measure(items: list[Item], retrievers: dict[str, Retriever], k: int = 5) -> dict:
    """The first retriever is the baseline the others are paired against."""
    names = list(retrievers)
    rows = []
    for item in items:
        hits = {m: item.doc_id in (await retrievers[m](item))[:k] for m in names}
        rows.append({**dataclasses.asdict(item), "hits": hits})
    domains = sorted({r["domain_tag"] for r in rows})
    return {"k": k, "domains": {d: _summary([r for r in rows if r["domain_tag"] == d], names) for d in domains},
            "total": _summary(rows, names), "items": rows}


def markdown(report: dict) -> str:
    names = list(report["total"]["recall"])
    head = "| domain | n (gold docs) | " + " | ".join(names) + " | " + " | ".join(f"{m} vs {names[0]} (+/−, p)" for m in names[1:]) + " |"
    lines = [head, "|" + " --- |" * (2 + 2 * len(names) - 1)]
    for d, s in [*report["domains"].items(), ("total", report["total"])]:
        cells = [f"{s['recall'][m]} ({s['recall'][m] / s['n']:.1%})" for m in names]
        pairs = [f"+{v['wins']} / −{v['losses']}, p={v['p']:.3f}" for v in s[f"vs_{names[0]}"].values()]
        lines.append(f"| {d} | {s['n']} ({s['gold_docs']}) | " + " | ".join(cells + pairs) + " |")
    return "\n".join(lines)


async def run(items: list[Item], k: int) -> dict:
    config = rag.QdrantConfig.from_env()
    if config is None:
        raise SystemExit("QDRANT_URL/QDRANT_COLLECTION not set: dense and hybrid need Qdrant")
    dense_config = dataclasses.replace(config, timeout_s=15.0)
    fallbacks: Counter = Counter()
    async with httpx.AsyncClient() as client:
        async def dense(item: Item) -> list[str]:
            return [c["doc_id"] for c, _ in await rag.qdrant_search(client, dense_config, item.question, item.domain_tag, k)]

        async def bm25(item: Item) -> list[str]:
            return [c["doc_id"] for c in rag.current_index().search(item.question, item.domain_tag, k)]

        async def hybrid(item: Item) -> list[str]:  # the gateway's real /api/v1/qa path, including its 3s Qdrant timeout
            got = await rag.hybrid_retrieve(client, item.question, item.domain_tag, k, qdrant=config)
            if got.source != "hybrid":
                fallbacks[(got.fallback or "").split(":", 1)[0]] += 1
            return [p.doc_id for p in got.passages]

        report = await measure(items, {"dense": dense, "bm25": bm25, "hybrid": hybrid}, k)
    report["hybrid_fallbacks"] = dict(fallbacks)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qa.retrieval_eval", description=__doc__.splitlines()[0])
    ap.add_argument("--questions", required=True, type=Path, help="qwen3_sft_dev.jsonl (Final is refused)")
    ap.add_argument("--out", type=Path, help="directory for report.json and report.md")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    load_dotenv()
    items = sample(load_questions(args.questions), args.seed)
    report = asyncio.run(run(items, args.k))
    report |= {"seed": args.seed, "questions": args.questions.name, "collection": rag.QdrantConfig.from_env().collection, "corpus_version": corpus.searched()}
    table = markdown(report)
    print(table, f"\nhybrid fallbacks: {report['hybrid_fallbacks']}", sep="")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        (args.out / "report.md").write_text(table + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
