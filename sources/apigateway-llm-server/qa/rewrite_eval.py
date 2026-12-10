"""T-063: quality of the fixed retry's query rewrite (evidence.rewrite, the serving prompt and parsing), on Dev queries whose
first search finds no evidence (no BM25 score reaches the relevance floor), which are the only queries the rewrite sees.

Per query: one central-LLM call, then the serving search (hybrid, relevance floor, top_k 3) on the original and on the
rewrite. Reported: foreign letters in the rewrite (T-071 saw Cyrillic 'долго'), whether a statute's name is in the query
and in the rewrite (T-071: '제178조와 제178조의2' had none), found after the retry, gold chunk / document in the top 3.

    RAG_DATA_DIR=<output> CENTRAL_LLM_URL=... CENTRAL_LLM_MODEL=... uv run python -m qa.rewrite_eval --dev <output>/qwen3_sft_dev.jsonl \\
        --noised <output>/ondevice_query_rewrite_dev.jsonl --per-set 12 --query "<extra query>" --out <dir>
"""

import argparse
import asyncio
import json
import random
import re
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path

import httpx

import evidence
import rag
from qa.retrieval_compare import Item, load_dev, load_noised
from qa.retrieval_eval import sample
from tracing import Store

SCRIPTS = {"cyrillic": "Ѐ-ӿ", "greek": "Ͱ-Ͽ", "arabic": "؀-ۿ", "thai": "฀-๿", "kana": "぀-ヿ",
           "han": "一-鿿"}  # Latin is left out: DART, IFRS and the like are real search terms
Search = Callable[[httpx.AsyncClient, str, str | None], Awaitable[list[dict]]]


def scripts(text: str) -> dict[str, int]:
    """Runs of letters from a script other than Hangul or Latin, per script."""
    found = {name: len(re.findall(f"[{span}]+", text)) for name, span in SCRIPTS.items()}
    return {name: n for name, n in found.items() if n}


def law_name(doc_id: str) -> str | None:
    if not doc_id.startswith("korag:"):
        return None
    return doc_id.removeprefix("korag:").removesuffix(".pdf").replace("_", " ")


def mentions(text: str, name: str) -> bool:
    return name.replace(" ", "") in text.replace(" ", "")


def below_floor(items: list[Item], index, floor: float, depth: int = 10) -> list[Item]:
    return [i for i in items if max((s for _, s in index.scored(i.question, i.domain_tag, depth)), default=0.0) < floor]


def pick(items: list, n: int, seed: int = 42) -> list:
    return items if len(items) <= n else random.Random(seed).sample(items, n)


def _hits(item: Item, passages: list[dict]) -> dict:
    return {"passages": len(passages), "chunk_hit": any((p["doc_id"], p["page_or_row"]) == (item.doc_id, item.page_or_row) for p in passages),
            "doc_hit": any(p["doc_id"] == item.doc_id for p in passages)}


async def serving_search(client: httpx.AsyncClient, query: str, domain_tag: str | None) -> list[dict]:
    got = await rag.hybrid_retrieve(client, query, domain_tag, 3, qdrant=rag.live_qdrant(), floor=rag.relevance_floor())
    return [asdict(p) for p in got.passages]


async def measure(client: httpx.AsyncClient, items: list[Item], search: Search = serving_search) -> dict:
    rows = []
    for n, item in enumerate(items):
        store = Store()
        rewritten = await evidence.rewrite(client, store, f"t063-rewrite-{n}", item.question)
        call = next(r for r in store.records if r.get("purpose") == "query_rewrite")
        output = call.get("output") or ""
        law = law_name(item.doc_id)
        rows.append(asdict(item) | {
            "raw_output": call.get("raw_output"), "rewritten": rewritten, "failed": call.get("source") != "central_llm",
            "same_query": any(s["step"] == "same_query" for s in call.get("steps", [])), "scripts": scripts(output),
            "law_name": law, "law_name_in_query": mentions(item.question, law) if law else None,
            "law_name_in_rewrite": mentions(rewritten, law) if law and rewritten else (False if law else None),
            "latency_ms": call.get("latency_ms"), "completion_tokens": (call.get("usage") or {}).get("completion_tokens"),
            "before": _hits(item, await search(client, item.question, item.domain_tag)),
            "after": _hits(item, await search(client, rewritten, item.domain_tag)) if rewritten else None,
        })
    after = [r["after"] for r in rows if r["after"]]
    legal = [r for r in rows if r["law_name"] and not r["law_name_in_query"]]
    total = {"n": len(rows), "rewritten": sum(1 for r in rows if r["rewritten"]), "same_query": sum(1 for r in rows if r["same_query"]),
             "failed": sum(1 for r in rows if r["failed"]), "foreign_script": sum(1 for r in rows if r["scripts"]),
             "found_after": sum(1 for a in after if a["passages"]), "chunk_hit_after": sum(1 for a in after if a["chunk_hit"]),
             "doc_hit_after": sum(1 for a in after if a["doc_hit"]), "legal_without_law_name": len(legal),
             "law_name_added": sum(1 for r in legal if r["law_name_in_rewrite"])}
    return {"total": total, "items": rows}


def markdown(report: dict) -> str:
    t = report["total"]
    lines = ["| 항목 | 값 |", "|---|---:|", *(f"| {k} | {v} |" for k, v in t.items()), "",
             "| 원 질의 | 재작성 | 외국 문자 | 법률명(질의/재작성) | 재검색 지문·적중(지문/문서) |", "|---|---|---|---|---|"]
    for r in report["items"]:
        a = r["after"]
        lines.append(f"| {r['question']} | {r['rewritten'] or ('같음' if r['same_query'] else '실패')} | {r['scripts'] or '-'} | "
                     f"{r['law_name_in_query']}/{r['law_name_in_rewrite']} | {f'{a['passages']}, {a['chunk_hit']}/{a['doc_hit']}' if a else '-'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    ap = argparse.ArgumentParser(prog="qa.rewrite_eval", description=__doc__.splitlines()[0])
    ap.add_argument("--dev", required=True, type=Path)
    ap.add_argument("--noised", type=Path)
    ap.add_argument("--per-set", type=int, default=12, help="below-floor queries drawn from each set (one LLM call each)")
    ap.add_argument("--query", action="append", default=[], help="an extra query without a gold chunk (repeatable)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    load_dotenv()
    index, floor = rag.current_index(), rag.relevance_floor().bm25
    dev = load_dev(args.dev)
    items = pick(below_floor(sample(dev, args.seed), index, floor), args.per_set, args.seed)
    if args.noised:
        items += pick(below_floor(load_noised(args.noised, dev), index, floor), args.per_set, args.seed)
    items += [Item("-", "-", None, q) for q in args.query]

    async def go() -> dict:
        async with httpx.AsyncClient() as client:
            return await measure(client, items)

    report = asyncio.run(go())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "report.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
