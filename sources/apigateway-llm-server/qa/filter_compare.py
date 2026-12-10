"""T-149: the request-domain filter modes of rag.py (must | tags | boost, plus none = no domain, STEP 5's condition) on Dev, BM25 side.

Dev's own question rows cannot separate the modes: each row's domain is its gold chunk's primary tag, which `must` never excludes,
so a wider filter can only add competitors there. The sets that can:
- primary: every Dev question asked with its gold chunk's primary tag (precision side: does tags/boost push the gold out of the top 3?)
- cross: a Dev question whose gold chunk carries more domain_tags, asked once per non-primary tag (the T-112 shape: the request domain
  is not the primary tag of the chunk that answers it; `must` cannot find it)
- wrong: the same question asked with a domain none of the gold chunk's tags names (a wrong POI-to-domain mapping, T-112's 국민은행 지점 sent
  to corporate_dart): `must` and `tags` cannot find it by construction; the set measures what `boost` and no filter gain, and at what cost
- negatives: qa/floor_negatives.txt asked with each domain (floor side: does a wider filter let off-corpus queries pass the relevance floor?)
Hit = the gold chunk in the top 3 of rag.hybrid_retrieve without Qdrant and without a floor (STEP 5's setting); no_evidence = the top 3
is empty once the relevance floor applies. Dev only: a Final file is refused.

    RAG_DATA_DIR=<output> DOMAIN_TAGS_FILE=<domain_tags.json> uv run python -m qa.filter_compare --dev <output>/qwen3_sft_dev.jsonl --out <dir>
"""

import argparse
import asyncio
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import rag
from qa.retrieval_compare import load_dev

MODES = ("must", "tags", "boost", "none")
NEGATIVES = Path(__file__).parent / "floor_negatives.txt"


class Row(NamedTuple):
    kind: str  # primary | cross | wrong | negative
    question: str
    domain: str
    gold: tuple[str, str] | None  # (doc_id, page_or_row); None for a negative


@contextmanager
def mode_env(mode: str) -> Iterator[None]:
    old = os.environ.get("DOMAIN_FILTER")
    os.environ["DOMAIN_FILTER"] = "must" if mode == "none" else mode
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("DOMAIN_FILTER", None)
        else:
            os.environ["DOMAIN_FILTER"] = old


def build_rows(index: rag.Bm25Index, dev: list, negatives: list[str], domains: tuple[str, ...]) -> list[Row]:
    rows = []
    for item in dev:
        gold = (item.doc_id, item.page_or_row)
        rows.append(Row("primary", item.question, item.domain_tag, gold))
        tags = index.domain_sets[index.position[gold]]
        rows += [Row("cross", item.question, tag, gold) for tag in sorted(tags - {item.domain_tag})]
        rows += [Row("wrong", item.question, tag, gold) for tag in domains if tag not in tags]
    return rows + [Row("negative", q, d, None) for q in negatives for d in domains]


async def search(question: str, domain: str | None, floor: rag.Floor | None) -> list[dict]:
    got = await rag.hybrid_retrieve(None, question, domain, 3, qdrant=None, floor=floor)  # type: ignore[arg-type]  # no Qdrant: the client is unused
    return [{"doc_id": p.doc_id, "page_or_row": p.page_or_row, "domain_tag": p.domain_tag} for p in got.passages]


async def measure(rows: list[Row], modes: tuple[str, ...], floor: rag.Floor) -> dict:
    out: dict = {}
    for mode in modes:
        per_kind: dict[str, dict[str, int]] = {}
        with mode_env(mode):
            for row in rows:
                domain = None if mode == "none" else row.domain
                top = await search(row.question, domain, None)
                kept = await search(row.question, domain, floor)
                cell = per_kind.setdefault(row.kind, {"n": 0, "chunk@3": 0, "doc@3": 0, "no_evidence": 0, "hit_after_floor": 0})
                cell["n"] += 1
                cell["no_evidence"] += not kept
                if row.gold:
                    cell["chunk@3"] += any((c["doc_id"], c["page_or_row"]) == row.gold for c in top)
                    cell["doc@3"] += any(c["doc_id"] == row.gold[0] for c in top)
                    cell["hit_after_floor"] += any((c["doc_id"], c["page_or_row"]) == row.gold for c in kept)
        out[mode] = per_kind
    return out


def markdown(report: dict) -> str:
    lines = ["| mode | set | n | chunk@3 | doc@3 | no_evidence | hit after floor |", "| :-- | :-- | --: | --: | --: | --: | --: |"]
    for mode, kinds in report["modes"].items():
        for kind, c in kinds.items():
            lines.append(f"| {mode} | {kind} | {c['n']} | {c['chunk@3'] if kind != 'negative' else '-'} | {c['doc@3'] if kind != 'negative' else '-'} | {c['no_evidence']} | {c['hit_after_floor'] if kind != 'negative' else '-'} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", required=True, type=Path, help="qwen3_sft_dev.jsonl (Final is refused)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--probe", nargs="*", default=[], metavar="QUESTION::DOMAIN", help="print the top 3 of each mode for these questions (the T-112 shape)")
    args = ap.parse_args(argv)
    index = rag.current_index()
    dev = load_dev(args.dev)
    negatives = [q.strip() for q in NEGATIVES.read_text(encoding="utf-8").splitlines() if q.strip() and not q.startswith("#")]
    rows = build_rows(index, dev, negatives, tuple(sorted({i.domain_tag for i in dev})))
    floor = rag.relevance_floor()
    report = {"corpus_chunks": len(index.chunks), "floor": {"dense": floor.dense, "bm25": floor.bm25},
              "sets": {k: sum(1 for r in rows if r.kind == k) for k in ("primary", "cross", "wrong", "negative")},
              "modes": asyncio.run(measure(rows, MODES, floor)), "probes": []}
    for spec in args.probe:
        question, _, domain = spec.partition("::")
        row = {"question": question, "domain": domain, "top3": {}}
        for mode in MODES:
            with mode_env(mode):
                row["top3"][mode] = asyncio.run(search(question, None if mode == "none" else domain, None))
        report["probes"].append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "filter_compare.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "filter_compare.md").write_text(markdown(report) + "\n", encoding="utf-8")
    print(markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
