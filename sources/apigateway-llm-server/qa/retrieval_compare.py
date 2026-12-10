"""T-063: BM25 alone vs dense embedder candidates vs hybrid RRF (bm25 weight grid), measured offline on Dev at the chunk level.

Two question sets, both Dev only (Final is refused, retrieval settings are chosen on Dev):
- dev: the document-diverse Dev sample of qa.retrieval_eval (one question per document, five per legal document, seed 42).
  Its questions were written from the passage, so they share its words (T-019H: biased towards BM25).
- noised: the paraphrased Dev questions of ondevice_query_rewrite_dev.jsonl (noised_query), the closest stand-in for the
  de-identified queries Step 1 sends; each takes the gold chunk of the Dev question it paraphrases.

A hit is the gold chunk (doc_id, page_or_row from the Dev row's citation) in the top k; doc hits are reported beside it.
Dense search runs locally the way the Qdrant collection does it: the uploader's 500-char windows (50 overlap), cosine,
domain_tag filtered before the limit, depth counted in windows, each chunk kept once at its best window. Fusion uses the
serving depth (max(top_k * 3, 10) = 10 for /qa's default top_k 3) and RRF k = 60. The first ranker is the serving
setting (BM25 + MiniLM, equal weights); every other ranker is paired against it on chunk@3 (sign test).
Nothing here changes a serving or STEP 5 setting.

T-180 adds the Dev golden questions (gold_dev_v1.1, --gold with --eval-dir): searched without a domain filter as STEP 5 froze them,
each ranker's top 3 cut by the T-186 v2 passage rule (qa.context_prompt.fill_question_prompt) and checked for a golden evidence
span (qa.step5_offline.observe), plus cross-encoder rerankers over candidate pools of 20 and 50 (--rerankers, pinned HF revisions).

    RAG_DATA_DIR=<dataset-extract/output> uv run python -m qa.retrieval_compare --dev <output>/qwen3_sft_dev.jsonl \\
        --noised <output>/ondevice_query_rewrite_dev.jsonl --models minilm mpnet e5-large potion --out <dir> [--qdrant-parity 30]
"""

import argparse
import asyncio
import dataclasses
import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

import corpus
import rag
from qa.context_prompt import Budget, Passage, fill_question_prompt, question_window
from qa.retrieval_eval import sample, sign_test
from qa.step5_offline import CAUSES, observe, squash

WINDOW_CHARS, WINDOW_OVERLAP = 500, 50  # dataset_extract.uploaders.qdrant_uploader
DEPTH = 10  # rag.hybrid_retrieve depth for /qa's default top_k 3
KS = (1, 3, 5)
PAIRED_ON = "chunk@3"
WEIGHTS = (0.5, 1.0, 2.0)  # bm25 weight against dense weight 1
MODELS = {
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",  # rag.EMBEDDER, the collection's vectors
    "mpnet": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "e5-large": "intfloat/multilingual-e5-large",
    "potion": "minishlab/potion-multilingual-128M",
}
PREFIXES = {"intfloat/multilingual-e5-large": {"query": "query: ", "passage": "passage: "}}  # e5 is trained with them; fastembed adds none

RERANK_CAP = 512  # estimated tokens of a chunk a reranker reads: its question window (qa.context_prompt), fixed before any score
POOLS = (20, 50)
GOLDEN_DEPTH = 50
RERANKERS = {  # fastembed name -> the ONNX repo it loads (not the original model's repo), its file, and the revision to pin
    "bge-m3": {"fastembed": "BAAI/bge-reranker-v2-m3", "original": "BAAI/bge-reranker-v2-m3", "repo": "onnx-community/bge-reranker-v2-m3-ONNX",
               "file": "onnx/model.onnx"},
    "jina-v2": {"fastembed": "jinaai/jina-reranker-v2-base-multilingual", "original": "jinaai/jina-reranker-v2-base-multilingual",
                "repo": "jinaai/jina-reranker-v2-base-multilingual", "file": "onnx/model.onnx"},
}

Embed = Callable[[list[str], str], np.ndarray]  # (texts, "query" | "passage") -> vectors
Ranker = Callable[["Item", int], list[dict]]
V2_BUDGET = Budget(context_window=4096, max_output_tokens=1024, max_passage_tokens=512)  # step5-gold-dev-v2 manifest passage_rule


@dataclasses.dataclass(frozen=True)
class Item:
    doc_id: str
    page_or_row: str
    domain_tag: str
    question: str


def windows(text: str) -> list[str]:
    out, i = [], 0
    while True:
        out.append(text[i:i + WINDOW_CHARS])
        if i + WINDOW_CHARS >= len(text):
            return out
        i += WINDOW_CHARS - WINDOW_OVERLAP


def weighted_rrf(rankings: list[list[dict]], weights: list[float], k: int = 60) -> list[dict]:
    """rag.rrf with a weight per ranking: a chunk counts once per ranking at its best rank, ties keep first-seen order."""
    scores: dict[tuple[str, str], float] = defaultdict(float)
    chunks: dict[tuple[str, str], dict] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        seen: set[tuple[str, str]] = set()
        for chunk in ranking:
            key = (chunk["doc_id"], chunk["page_or_row"])
            if key in seen:
                continue
            seen.add(key)
            chunks.setdefault(key, chunk)
            scores[key] += weight / (k + len(seen))
    return [chunks[key] for key in sorted(chunks, key=lambda key: -scores[key])]


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


class DenseIndex:
    """Every chunk's windows embedded once (cached on disk by model and window texts), searched by cosine."""

    def __init__(self, model: str, chunks: list[dict], embed: Embed, cache_dir: Path) -> None:
        self.chunks, self.embed, self.queries = chunks, embed, {}
        texts, owner = [], []
        for i, chunk in enumerate(chunks):
            for window in windows(chunk["text"]):
                texts.append(window)
                owner.append(i)
        self.owner = np.array(owner)
        self.tags = np.array([chunks[i]["domain_tag"] for i in owner])
        key = hashlib.sha256(json.dumps([model, texts], ensure_ascii=False).encode()).hexdigest()[:16]
        path = Path(cache_dir) / f"{model.replace('/', '__')}-{key}.npy"
        if path.exists():
            self.vectors = np.load(path)
        else:
            self.vectors = _unit(np.asarray(embed(texts, "passage"), dtype=np.float32))
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.vectors)

    def prepare(self, queries: list[str]) -> None:
        todo = sorted(set(queries) - set(self.queries))
        if todo:
            self.queries |= dict(zip(todo, _unit(np.asarray(self.embed(todo, "query"), dtype=np.float32)), strict=True))

    def rank(self, query: str, domain_tag: str | None, depth: int) -> list[tuple[dict, float]]:
        self.prepare([query])
        scores = self.vectors @ self.queries[query]
        pool = np.flatnonzero(self.tags == domain_tag) if domain_tag else np.arange(len(scores))
        top = pool[np.argsort(-scores[pool], kind="stable")[:depth]]
        seen: set[int] = set()
        out = []
        for w in top:
            c = int(self.owner[w])
            if c not in seen:
                seen.add(c)
                out.append((self.chunks[c], float(scores[w])))
        return out


def fastembed_embed(model: str, cache_dir: str | None) -> Embed:
    from fastembed import TextEmbedding  # heavy import, only for real runs

    encoder = TextEmbedding(model, cache_dir=cache_dir)
    prefix = PREFIXES.get(model, {"query": "", "passage": ""})

    def embed(texts: list[str], kind: str) -> np.ndarray:
        return np.array(list(encoder.embed([prefix[kind] + t for t in texts], batch_size=64)), dtype=np.float32)

    return embed


# --- question sets ---------------------------------------------------------------------------------------------------

def _refuse_final(path: Path) -> None:
    if "final" in Path(path).name.lower():
        raise ValueError(f"Final questions must not choose retrieval settings: {Path(path).name}")


def load_dev(path: Path) -> list[Item]:
    _refuse_final(path)
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold = next(c for c in r["input"]["citations"] if c["doc_id"] == r["doc_id"])
            items.append(Item(r["doc_id"], gold["page_or_row"], r["domain_tag"], r["input"]["question"]))
    return items


def load_noised(path: Path, dev: list[Item]) -> list[Item]:
    _refuse_final(path)
    by_question = {}
    for item in dev:
        by_question.setdefault(item.question, item)
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold = by_question.get(r["output"])
            if gold is None:
                raise ValueError(f"noised query paraphrases a question not in Dev: {r['output']}")
            items.append(dataclasses.replace(gold, question=r["input"]["noised_query"]))
    return items


# --- measurement -----------------------------------------------------------------------------------------------------

def _summary(rows: list[dict], names: list[str], ks: tuple[int, ...]) -> dict:
    def metrics(name: str) -> dict:
        ranks = [r["ranks"][name] for r in rows]
        out = {f"{level}@{k}": sum(1 for x in ranks if x[level] is not None and x[level] <= k) for level in ("chunk", "doc") for k in ks}
        return out | {"mrr": round(sum(1 / x["chunk"] for x in ranks if x["chunk"]) / len(ranks), 4)}

    def hit(row: dict, name: str) -> bool:
        k = int(PAIRED_ON.split("@")[1])
        return row["ranks"][name]["chunk"] is not None and row["ranks"][name]["chunk"] <= k

    base = names[0]
    paired = {}
    for name in names[1:]:
        wins = sum(1 for r in rows if hit(r, name) and not hit(r, base))
        losses = sum(1 for r in rows if hit(r, base) and not hit(r, name))
        paired[name] = {"metric": PAIRED_ON, "wins": wins, "losses": losses, "p": round(sign_test(wins, losses), 4)}
    return {"n": len(rows), "gold_docs": len({r["doc_id"] for r in rows}), "metrics": {m: metrics(m) for m in names}, "paired": paired}


def measure(items: list[Item], rankers: dict[str, Ranker], ks: tuple[int, ...] = KS, depth: int = DEPTH) -> dict:
    names = list(rankers)
    rows = []
    for item in items:
        gold = (item.doc_id, item.page_or_row)
        ranks = {}
        for name in names:
            keys = [(c["doc_id"], c["page_or_row"]) for c in rankers[name](item, depth)[:depth]]
            ranks[name] = {"chunk": next((i for i, k in enumerate(keys, 1) if k == gold), None),
                           "doc": next((i for i, k in enumerate(keys, 1) if k[0] == gold[0]), None)}
        rows.append(dataclasses.asdict(item) | {"ranks": ranks})
    domains = sorted({r["domain_tag"] for r in rows})
    return {"ks": list(ks), "depth": depth, "domains": {d: _summary([r for r in rows if r["domain_tag"] == d], names, ks) for d in domains},
            "total": _summary(rows, names, ks), "items": rows}


def markdown(reports: dict[str, dict]) -> str:
    lines = []
    for set_name, report in reports.items():
        names = list(report["total"]["metrics"])
        cols = [f"chunk@{k}" for k in report["ks"]] + ["mrr"] + [f"doc@{k}" for k in report["ks"]]
        lines += [f"## {set_name}", ""]
        for scope, s in [("total", report["total"]), *report["domains"].items()]:
            lines += [f"### {scope} (n={s['n']}, gold docs {s['gold_docs']})", "",
                      "| ranker | " + " | ".join(cols) + f" | vs {names[0]} on {PAIRED_ON} (+/−, p) |", "|---|" + "---:|" * (len(cols) + 1)]
            for name in names:
                m = s["metrics"][name]
                cells = [f"{m[c]:.4f}" if c == "mrr" else f"{m[c]} ({m[c] / s['n']:.1%})" for c in cols]
                pair = s["paired"].get(name)
                cells.append(f"+{pair['wins']} / −{pair['losses']}, p={pair['p']:.4f}" if pair else "(기준)")
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)


def rankers_for(index: rag.Bm25Index, dense: dict[str, DenseIndex], weights: tuple[float, ...] = WEIGHTS) -> dict[str, Ranker]:
    def lexical(item: Item, depth: int) -> list[dict]:
        return [c for c, _ in index.scored(item.question, item.domain_tag, depth)]

    def vector(name: str) -> Ranker:
        return lambda item, depth: [c for c, _ in dense[name].rank(item.question, item.domain_tag, depth)]

    def fused(name: str, weight: float) -> Ranker:
        return lambda item, depth: weighted_rrf([lexical(item, depth), vector(name)(item, depth)], [weight, 1.0])

    first = "minilm" if "minilm" in dense else next(iter(dense))
    out: dict[str, Ranker] = {"bm25 (live, ADR-043)": lexical, f"hybrid:{first}:w1.0": fused(first, 1.0)}
    for name in dense:
        out[f"dense:{name}"] = vector(name)
        for weight in weights:
            out.setdefault(f"hybrid:{name}:w{weight}", fused(name, weight))
    return out


async def qdrant_parity(items: list[Item], local: DenseIndex, depth: int) -> dict:
    """The collection's MiniLM search vs the local one on the same questions: top-depth chunk lists and their overlap."""
    import httpx

    config = rag.QdrantConfig.from_env()
    if config is None:
        return {"skipped": "QDRANT_URL/QDRANT_COLLECTION not set"}
    config = dataclasses.replace(config, timeout_s=15.0)
    same_top1, overlap, n = 0, 0.0, 0
    async with httpx.AsyncClient() as client:
        for item in items:
            remote = []
            for chunk, _ in await rag.qdrant_search(client, config, item.question, item.domain_tag, depth):
                if (chunk["doc_id"], chunk["page_or_row"]) not in remote:
                    remote.append((chunk["doc_id"], chunk["page_or_row"]))
            mine = [(c["doc_id"], c["page_or_row"]) for c, _ in local.rank(item.question, item.domain_tag, depth)]
            n += 1
            same_top1 += bool(remote and mine and remote[0] == mine[0])
            overlap += len(set(remote) & set(mine)) / max(len(set(remote) | set(mine)), 1)
    return {"n": n, "same_top1": same_top1, "mean_jaccard": round(overlap / n, 4) if n else None, "collection": config.collection}


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    ap = argparse.ArgumentParser(prog="qa.retrieval_compare", description=__doc__.splitlines()[0])
    ap.add_argument("--dev", type=Path, help="qwen3_sft_dev.jsonl (Final is refused)")
    ap.add_argument("--gold", type=Path, help="gold_dev_v1.1.jsonl: the Dev golden questions (T-180), with --eval-dir")
    ap.add_argument("--eval-dir", type=Path, help="the golden STEP 5 eval directory with its frozen retrievals (evaluation/dev/gold-dev-v1)")
    ap.add_argument("--rerankers", nargs="*", default=[], metavar="KEY=REVISION", help=f"cross-encoders to rerank the golden pools, of {list(RERANKERS)}")
    ap.add_argument("--rerank-sample", type=int, default=0, metavar="N", help="also rerank (pool 20) a seeded sample of N --noised queries per domain")
    ap.add_argument("--repeat", type=int, default=0, metavar="N", help="run the first N golden questions again and record whether every ranker returns the same top 3")
    ap.add_argument("--noised", type=Path, help="ondevice_query_rewrite_dev.jsonl")
    ap.add_argument("--models", nargs="*", default=["minilm"], choices=list(MODELS))
    ap.add_argument("--collections", nargs="*", default=[], metavar="NAME[=EMBEDDER]",
                    help="real Qdrant collections (QDRANT_URL/QDRANT_API_KEY) for the golden set: dense alone and the live hybrid path; "
                         "EMBEDDER is the payloads' embedder (default MiniLM). BM25 reads RAG_DATA_DIR, so give each collection its own corpus run")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cache", type=Path, help="vector cache directory (default: <out>/vectors)")
    ap.add_argument("--model-cache", help="fastembed model download directory (default: fastembed's own)")
    ap.add_argument("--qdrant-parity", type=int, default=0, help="also compare N dev questions with the Qdrant collection's MiniLM search")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if not args.dev and not args.gold:
        ap.error("give --dev and/or --gold")
    if bool(args.gold) != bool(args.eval_dir):
        ap.error("--gold and --eval-dir go together")
    load_dotenv()
    index = rag.current_index()
    sets = {}
    if args.dev:
        dev_all = load_dev(args.dev)
        sets["dev"] = sample(dev_all, args.seed)
        if args.noised:
            sets["noised"] = load_noised(args.noised, dev_all)
    golden = load_golden(args.eval_dir, args.gold) if args.gold else []
    dense, timing = {}, {}
    for name in args.models:
        started = time.monotonic()
        dense[name] = DenseIndex(MODELS[name], index.chunks, fastembed_embed(MODELS[name], args.model_cache or str(args.out / "models")), args.cache or args.out / "vectors")
        dense[name].prepare([i.question for items in sets.values() for i in items] + [i.question for i in golden])
        timing[name] = round(time.monotonic() - started, 1)
        print(f"{name}: {len(dense[name].owner)} windows ready in {timing[name]}s", flush=True)
    reports = {set_name: measure(items, rankers_for(index, dense)) for set_name, items in sets.items()}
    meta = {"corpus_version": corpus.searched(), "chunks": len(index.chunks), "models": {n: MODELS[n] for n in args.models}, "index_seconds": timing,
            "seed": args.seed, "dev": args.dev.name if args.dev else None, "noised": args.noised.name if args.noised else None, "depth": DEPTH, "rrf_k": 60, "weights": list(WEIGHTS)}
    if args.qdrant_parity and "minilm" in dense:
        meta["qdrant_parity"] = asyncio.run(qdrant_parity(sets["dev"][: args.qdrant_parity], dense["minilm"], DEPTH))
    table = markdown(reports)
    args.out.mkdir(parents=True, exist_ok=True)
    scorers = [FastembedReranker(key, rev, Path(args.model_cache) if args.model_cache else args.out / "models") for key, rev in (r.split("=", 1) for r in args.rerankers)]
    if args.rerank_sample and "noised" in sets:
        picked = stratified(sets["noised"], args.rerank_sample, args.seed)
        reports["noised_rerank_sample"] = measure(picked, rerank_rankers(index, scorers, POOLS[0]))
        meta["rerank_sample"] = {"per_domain": args.rerank_sample, "n": len(picked), "pool": POOLS[0]}
    if golden:
        meta["rerankers"] = {s.key: s.record() for s in scorers}
        rankers = golden_rankers(index, dense, scorers) | collection_rankers(index, [collection_config(c) for c in args.collections])
        reports["golden"] = measure_golden(golden, rankers)
        if args.repeat:
            again = measure_golden(golden[: args.repeat], rankers)
            meta["repeat"] = {"n": len(again["items"]), "identical": {n: all(a["ranks"][n]["top3"] == b["ranks"][n]["top3"]
                                                                               for a, b in zip(reports["golden"]["items"], again["items"], strict=False))
                                                                       for n in rankers}}
        table = golden_markdown(reports["golden"]) + "\n" + table
        meta |= {"gold": args.gold.name, "eval_dir": args.eval_dir.name, "collections": args.collections}
    (args.out / "report.json").write_text(json.dumps({"meta": meta, "sets": reports}, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "report.md").write_text(f"# 검색 비교 (T-063, T-180)\n\n```\n{json.dumps(meta, ensure_ascii=False, indent=1)}\n```\n\n{table}\n", encoding="utf-8")
    print(table)
    return 0


def stratified(items: list, per_domain: int, seed: int) -> list:
    """per_domain items of each domain_tag, drawn with the seed, in their file order."""
    import random
    out = []
    for tag in sorted({i.domain_tag for i in items}):
        mine = [i for i in items if i.domain_tag == tag]
        keep = set(random.Random(f"{seed}:{tag}").sample(range(len(mine)), min(per_domain, len(mine))))
        out += [i for n, i in enumerate(mine) if n in keep]
    return out


def rerank_rankers(index: rag.Bm25Index, scorers: list, pool: int) -> dict[str, Ranker]:
    """For the Dev query sets (their domain filter): live BM25 and each scorer over BM25's first pool chunks."""
    def lexical(item: Item, depth: int) -> list[dict]:
        return [c for c, _ in index.scored(item.question, item.domain_tag, depth)]

    def over(scorer) -> Ranker:
        search = reranked(lambda q: [c for c, _ in index.scored(q.question, q.domain_tag, pool)], scorer, pool)
        return lambda item, depth: search(Query(item.question, item.domain_tag))
    return {"bm25 (live, ADR-043)": lexical, **{f"rerank:{s.key}:bm25@{pool}": over(s) for s in scorers}}


def golden_markdown(report: dict) -> str:
    names = list(report["total"]["metrics"])
    cols = ["evidence_in_prompt", "evidence@1", "evidence@3", "evidence@5", "mrr", "doc@3", "pool_evidence", "seconds_p50", "seconds_p95"]
    lines = ["## golden (Dev 골든 v1.1, domain 필터 없음, 상위 3을 v2 규칙으로 자름)", ""]
    for scope, s in [("total", report["total"]), *report["domains"].items()]:
        lines += [f"### {scope} (n={s['n']})", "", "| ranker | " + " | ".join(cols) + f" | vs {names[0]} 근거 포함 (얻음/잃음, p) |", "|---|" + "---:|" * (len(cols) + 1)]
        for name in names:
            m, pair = s["metrics"][name], s["paired"].get(name)
            cells = [str(m[c]) for c in cols]
            cells.append(f"+{len(pair['gained'])} {pair['gained']} / −{len(pair['lost'])} {pair['lost']}, p={pair['p']:.4f}" if pair else "(기준)")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


# --- T-180: Dev golden questions, v2 passage rule, rerankers -----------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Query:
    """What a ranker searches: the question and the domain filter (None: STEP 5 searches the whole corpus)."""
    question: str
    domain_tag: str | None


Search = Callable[[Query], list[dict]]


class Scorer(Protocol):
    def scores(self, question: str, texts: list[str]) -> list[float]: ...


def reranked(base: Search, scorer: Scorer, pool: int) -> Search:
    """The first pool chunks of base, ordered by the scorer on each chunk's question window; ties keep retrieval order."""
    def search(query: Query) -> list[dict]:
        candidates = base(query)[:pool]
        scores = scorer.scores(query.question, [question_window(c["text"], query.question, RERANK_CAP) for c in candidates])
        return [c for _, c in sorted(zip(scores, candidates, strict=True), key=lambda sc: -sc[0])]
    return search


class FastembedReranker:
    """A fastembed cross-encoder loaded from a revision downloaded by hash, so the file that runs is the one recorded."""

    def __init__(self, key: str, revision: str, cache_dir: Path, threads: int | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        from huggingface_hub import snapshot_download

        spec = RERANKERS[key]
        path = Path(snapshot_download(spec["repo"], revision=revision, cache_dir=str(cache_dir),
                                      allow_patterns=[spec["file"], spec["file"] + "_data", "*.json", "*.txt", "*.model"]))
        self.key, self.revision, self.path = key, revision, path
        self.file_sha256 = hashlib.sha256((path / spec["file"]).read_bytes()).hexdigest()
        self.encoder = TextCrossEncoder(spec["fastembed"], cache_dir=str(cache_dir), specific_model_path=str(path), threads=threads)
        self.max_length = self.encoder.model.tokenizer.truncation["max_length"] if self.encoder.model.tokenizer.truncation else None

    def scores(self, question: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.encoder.rerank(question, texts, batch_size=16)]

    def record(self) -> dict:
        spec = RERANKERS[self.key]
        return {"fastembed": spec["fastembed"], "original": spec["original"], "repo": spec["repo"], "revision": self.revision,
                "file": spec["file"], "file_sha256": self.file_sha256, "max_length": self.max_length, "window_cap": RERANK_CAP}


def load_golden(eval_dir: Path, gold_file: Path) -> list:
    """qa.evidence_reach items (Dev only): question, golden spans, frozen STEP 5 passages."""
    from qa.evidence_reach import load
    _refuse_final(gold_file)
    return load(eval_dir, gold_file)


def golden_rankers(index: rag.Bm25Index, dense: dict[str, DenseIndex], scorers: list[Scorer]) -> dict[str, Search]:
    """bm25 (live), the serving hybrid at its depth 10, hybrid pools, and every scorer over the bm25 and hybrid pools."""
    def lexical(depth: int) -> Search:
        return lambda q: [c for c, _ in index.scored(q.question, q.domain_tag, depth)]

    def fused(name: str, depth: int) -> Search:
        return lambda q: weighted_rrf([lexical(depth)(q), [c for c, _ in dense[name].rank(q.question, q.domain_tag, depth)]], [1.0, 1.0])

    out: dict[str, Search] = {"bm25": lexical(GOLDEN_DEPTH)}
    for name in dense:
        out[f"hybrid:{name}@{DEPTH}"] = fused(name, DEPTH)  # /qa's fusion depth when hybrid is on; live is BM25 alone (ADR-043)
        out[f"hybrid:{name}@{GOLDEN_DEPTH}"] = fused(name, GOLDEN_DEPTH)
    for scorer in scorers:
        for pool in POOLS:
            out[f"rerank:{scorer.key}:bm25@{pool}"] = reranked(lexical(pool), scorer, pool)
            for name in dense:
                out[f"rerank:{scorer.key}:hybrid:{name}@{pool}"] = reranked(fused(name, pool), scorer, pool)
    return out


def collection_config(spec: str) -> rag.QdrantConfig:
    """NAME[=EMBEDDER] -> the gateway's own Qdrant config for that collection (the key stays in the environment)."""
    name, _, embedder = spec.partition("=")
    base = rag.QdrantConfig.from_env()
    if base is None:
        raise SystemExit("--collections needs QDRANT_URL and QDRANT_COLLECTION in the environment")
    return dataclasses.replace(base, collection=name, embedder=embedder or rag.EMBEDDER, timeout_s=30.0)


def collection_rankers(index: rag.Bm25Index, configs: list[rag.QdrantConfig]) -> dict[str, Search]:
    """Per real collection: its dense search alone (depth GOLDEN_DEPTH, one entry per chunk) and the live /qa path,
    rag.hybrid_retrieve at top 3 without a floor (STEP 5 passes none)."""
    def call(coro_of):
        async def go():
            async with httpx.AsyncClient() as client:
                return await coro_of(client)
        return asyncio.run(go())

    def dense(config: rag.QdrantConfig) -> Search:
        def search(q: Query) -> list[dict]:
            hits = call(lambda client: rag.qdrant_search(client, config, q.question, q.domain_tag, GOLDEN_DEPTH))
            return list({(c["doc_id"], c["page_or_row"]): chunks.get((c["doc_id"], c["page_or_row"]), c) for c, _ in hits}.values())
        return search

    def live(config: rag.QdrantConfig) -> Search:
        def search(q: Query) -> list[dict]:
            got = call(lambda client: rag.hybrid_retrieve(client, q.question, q.domain_tag, 3, qdrant=config))
            if got.source != "hybrid":
                raise RuntimeError(f"{config.collection}: dense search failed ({got.fallback})")  # a BM25 fallback must not pass as the collection
            return [dataclasses.asdict(p) for p in got.passages]
        return search

    chunks = {(c["doc_id"], c["page_or_row"]): c for c in index.chunks}  # a dense hit carries a 500-char window of its chunk
    out: dict[str, Search] = {}
    for config in configs:
        out[f"dense:{config.collection}@{GOLDEN_DEPTH}"] = dense(config)
        out[f"hybrid:{config.collection} (live path, top 3)"] = live(config)
    return out


def _passage(c: dict) -> Passage:
    return Passage(**{f: c[f] for f in ("doc_id", "dataset_source", "domain_tag", "title_or_file", "page_or_row", "text")})


def golden_ranks(item, ranked: list[dict]) -> dict:
    """Where the golden document and the first chunk holding a golden span sit, and whether the top 3 cut by the v2 rule keeps a span."""
    passages = [_passage(c) for c in ranked[:3]]
    built = fill_question_prompt(item.question, passages, V2_BUDGET)
    obs = observe(item.qid, item.domain, item.gold_doc, item.quotes, passages, built, V2_BUDGET.context_window - V2_BUDGET.max_output_tokens)
    holds = lambda c: any(squash(q) in squash(c["text"]) for q in item.quotes)  # noqa: E731
    return {"doc": next((i for i, c in enumerate(ranked, 1) if c["doc_id"] == item.gold_doc), None),
            "evidence": next((i for i, c in enumerate(ranked, 1) if holds(c)), None),
            "evidence_in_prompt": obs["evidence_in_prompt"], "cause": obs["cause"], "prompt_tokens": obs["prompt_tokens"],
            "top3": [[c["doc_id"], c["page_or_row"]] for c in ranked[:3]]}


def _golden_summary(rows: list[dict], names: list[str]) -> dict:
    def metrics(name: str) -> dict:
        ranks = [r["ranks"][name] for r in rows]
        within = lambda level, k: sum(1 for x in ranks if x[level] is not None and x[level] <= k)  # noqa: E731
        times = sorted(r["seconds"][name] for r in rows)
        return ({f"{level}@{k}": within(level, k) for level in ("doc", "evidence") for k in KS}
                | {"mrr": round(sum(1 / x["evidence"] for x in ranks if x["evidence"]) / len(ranks), 4),
                   "pool_evidence": sum(1 for x in ranks if x["evidence"] is not None),
                   "evidence_in_prompt": sum(bool(x["evidence_in_prompt"]) for x in ranks),
                   "causes": {c: n for c in CAUSES if (n := sum(x["cause"] == c for x in ranks))},
                   "seconds_p50": round(float(np.percentile(times, 50)), 4), "seconds_p95": round(float(np.percentile(times, 95)), 4)})

    base, paired = names[0], {}
    for name in names[1:]:
        gained = [r["gold_id"] for r in rows if r["ranks"][name]["evidence_in_prompt"] and not r["ranks"][base]["evidence_in_prompt"]]
        lost = [r["gold_id"] for r in rows if r["ranks"][base]["evidence_in_prompt"] and not r["ranks"][name]["evidence_in_prompt"]]
        paired[name] = {"metric": "evidence_in_prompt", "gained": gained, "lost": lost, "p": round(sign_test(len(gained), len(lost)), 4)}
    return {"n": len(rows), "metrics": {m: metrics(m) for m in names}, "paired": paired}


def measure_golden(items: list, rankers: dict[str, Search]) -> dict:
    """Every golden question through every ranker, without a domain filter as STEP 5 searched; paired against the first ranker."""
    names, rows = list(rankers), []
    for item in items:
        ranks, seconds = {}, {}
        for name in names:
            started = time.perf_counter()
            ranked = rankers[name](Query(item.question, None))
            seconds[name] = time.perf_counter() - started
            ranks[name] = golden_ranks(item, ranked)
        rows.append({"qid": item.qid, "gold_id": item.gold_id, "domain_tag": item.domain, "question": item.question, "ranks": ranks, "seconds": seconds})
    domains = sorted({r["domain_tag"] for r in rows})
    return {"domain_filter": None, "passage_rule": "fill-question", "domains": {d: _golden_summary([r for r in rows if r["domain_tag"] == d], names) for d in domains},
            "total": _golden_summary(rows, names), "items": rows}


if __name__ == "__main__":
    raise SystemExit(main())
