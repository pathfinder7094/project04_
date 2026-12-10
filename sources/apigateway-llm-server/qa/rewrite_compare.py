"""T-192 part 1: the fixed retry's query rewrite, serving prompt (`current`) against one that expands the question with its own words (`expand`,
no fact added; ADR-046 ④), on the same Dev items in the same session with the real central LLM (temperature 0, the endpoint's setting).

Items: Dev and noised Dev questions whose first search finds no evidence (BM25 below the relevance floor), the only ones the rewrite sees,
plus the T-112 case. Each item goes through both arms, alternating which arm goes first. Per arm and item: same_query, failure, truncation
(completion tokens at the 64-token limit), facts added (a digit, a Latin term or a statute name in the rewrite that the question lacks), the
serving search (hybrid, floor, top 3) on the rewrite, gold document in the top 3. The gate is the negatives arm: qa/floor_negatives.txt
(off-corpus queries) rewritten, then searched with each domain; a rewrite that makes them pass the floor is worse than none. The prompt is fixed
before the run, so there is no tuning half. Dev only (Final is refused).

    RAG_DATA_DIR=<output> CENTRAL_LLM_URL=... CENTRAL_LLM_MODEL=... uv run python -m qa.rewrite_compare --dev <output>/qwen3_sft_dev.jsonl \\
        --noised <output>/ondevice_query_rewrite_dev.jsonl --out <dir> [--limit N]
"""

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import httpx

import evidence
import rag
from qa.retrieval_compare import Item, load_dev, load_noised
from qa.rewrite_eval import below_floor, mentions
from qa.rewrite_eval import measure as measure_rewrite
from tracing import Store

DOMAINS = ("finance_legal_proc", "legal_statute", "corporate_dart")
NEGATIVES = Path(__file__).parent / "floor_negatives.txt"
T112 = Item("flmrc:c7b4941f14c2", "span_extraction_how.test:3632", "finance_legal_proc", "예금자보호 한도는 1인당 얼마인가요?")  # trace trip-d9c2302390784840
MAX_TOKENS = 64  # evidence.rewrite's limit
EXPAND = ("당신은 금융·법률·공시 문서 검색용 질의 재작성기입니다. 사용자의 질문을 같은 뜻의 한국어 검색 질의 한 줄로 바꾸세요. "
          "질문에 나온 핵심 단어는 그대로 두고, 그 뒤에 같은 뜻의 동의어나 다른 표기를 덧붙이세요. 의문사는 그것이 묻는 대상을 가리키는 명사로 바꾸세요. "
          "질문에 없는 사실·숫자·고유명사·법령명은 더하지 말고, 답하지 말고, 질의만 한 줄로 출력하세요.")
ARMS = {"current": evidence.REWRITE_PROMPT,
        "expand": evidence.ChatPromptTemplate.from_messages([("system", EXPAND), ("human", "{question}")])}
TERMS = re.compile(r"[0-9A-Za-z]+")


def added_facts(question: str, rewritten: str | None) -> list[str]:
    """Digits and Latin terms in the rewrite that the question does not have (a statute name is counted by rewrite_eval's law_name)."""
    return sorted(set(TERMS.findall((rewritten or "").lower())) - set(TERMS.findall(question.lower())))


def note(row: dict) -> dict:
    out = row["after"]
    return {"question": row["question"], "rewritten": row["rewritten"], "same_query": row["same_query"], "failed": row["failed"],
            "truncated": (row["completion_tokens"] or 0) >= MAX_TOKENS, "foreign": bool(row["scripts"]), "latency_ms": row["latency_ms"],
            "added": added_facts(row["question"], row["rewritten"]), "law_added": bool(row["law_name"] and not mentions(row["question"], row["law_name"]) and row["law_name_in_rewrite"]),
            "found_after": bool(out and out["passages"]), "doc_hit": bool(out and out["doc_hit"]), "chunk_hit": bool(out and out["chunk_hit"]),
            "found_before": bool(row["before"]["passages"])}


async def dev_item(client: httpx.AsyncClient, item: Item, order: tuple[str, str]) -> dict:
    got = {}
    for arm in order:
        evidence.REWRITE_PROMPT = ARMS[arm]
        got[arm] = note((await measure_rewrite(client, [item]))["items"][0])
    return {"domain_tag": item.domain_tag, "doc_id": item.doc_id, **{arm: got[arm] for arm in ARMS}}


async def negative(client: httpx.AsyncClient, query: str, order: tuple[str, str]) -> dict:
    row = {"query": query}
    floor = rag.relevance_floor()
    for arm in order:
        evidence.REWRITE_PROMPT = ARMS[arm]
        rewritten = await evidence.rewrite(client, Store(), "t192-neg", query)
        row[arm] = {"rewritten": rewritten, "added": added_facts(query, rewritten), "pass": {}}
        for d in DOMAINS:
            before = await rag.hybrid_retrieve(client, query, d, 3, qdrant=rag.live_qdrant(), floor=floor)
            after = await rag.hybrid_retrieve(client, rewritten, d, 3, qdrant=rag.live_qdrant(), floor=floor) if rewritten else None
            row[arm]["pass"][d] = {"before": bool(before.passages), "after": bool(after and after.passages)}
    return row


async def run(items: list[Item], negatives: list[str], out: Path) -> dict:
    rows, negs = [], []
    async with httpx.AsyncClient() as client:
        for n, item in enumerate(items):
            order = ("current", "expand") if n % 2 == 0 else ("expand", "current")
            rows.append(await dev_item(client, item, order))
            if n % 10 == 0:
                print(f"dev {n}/{len(items)} {time.strftime('%H:%M:%S')}", flush=True)
        for n, q in enumerate(negatives):
            negs.append(await negative(client, q, ("current", "expand") if n % 2 == 0 else ("expand", "current")))
            if n % 10 == 0:
                print(f"neg {n}/{len(negatives)} {time.strftime('%H:%M:%S')}", flush=True)
    report = {"items": rows, "negatives": negs}
    out.mkdir(parents=True, exist_ok=True)
    (out / "rewrite_compare.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", required=True, type=Path)
    ap.add_argument("--noised", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, help="first N Dev items and first N negatives (a trial)")
    args = ap.parse_args(argv)
    load_dotenv()
    index, floor = rag.current_index(), rag.relevance_floor().bm25
    dev = load_dev(args.dev)
    items = [T112, *below_floor(dev, index, floor), *below_floor(load_noised(args.noised, dev), index, floor)]
    negatives = [q.strip() for q in NEGATIVES.read_text(encoding="utf-8").splitlines() if q.strip() and not q.startswith("#")]
    if args.limit:
        items, negatives = items[: args.limit], negatives[: args.limit]
    asyncio.run(run(items, negatives, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
