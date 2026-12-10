"""T-186: does a Dev golden item's evidence reach its STEP 5 prompt, why not, and which passage window brings it in.

Offline and CPU only: the run's frozen retrievals (top 3 rag chunks of the original question, retriever order) are rebuilt into
prompts by context_prompt.build_prompt, the path the frozen sets were made with, under a variant of the per-passage cap and of
where in a long chunk the capped window sits. The STEP 5 conditions stay: one retrieval of the original question, the same
passages in the same order, the same input budget, and once a passage does not fit it and every later one are dropped.

  uv run python -m qa.evidence_reach --eval-dir evaluation/dev/gold-dev-v1 --gold <claude-data output>/gold_dev_v1.1.jsonl \\
      --out evaluation/dev/t186/evidence_reach.json --items-out ../../training-runs/diagnostics/t186_evidence_reach_gold_dev_v1.1.jsonl

T-242 adds, per variant, how many golden R-1 elements reach the prompt and how many the passage cut keeps out, and a grid of
first-passage shares judged against a Dev sample (its answers' evidence_quote, retrieved here from RAG_DATA_DIR):

  RAG_DATA_DIR=<corpus> uv run python -m qa.evidence_reach --grid t242 --eval-dir evaluation/dev/gold-dev-v1 \\
      --gold gold_dev_v1.2.jsonl --dev-sample qwen3_sft_dev.jsonl --out evaluation/dev/t242/passage_share.json
"""

import argparse
import json
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import rag
from qa import step5_eval
from qa.context_prompt import (
    Budget,
    BuiltPrompt,
    Passage,
    _prefix,
    build_prompt,
    estimate_tokens,
    question_window,
    qwen3_prompt_tokens,
)
from qa.retrieval_eval import load_questions, sample
from qa.step5_offline import (  # one place for span matching and the observation (T-186 13)
    gold_quotes,
    observe,
    squash,
)
from tracing import sanitize


@dataclass(frozen=True)
class Variant:
    """window 4096: the estimated-token budget the 4096 set was built with; 2048: the real Qwen3 count the ctx2048 set fits with.
    The cap is always measured in estimated tokens, as both sets measured it."""

    window: int
    cap: int | str  # estimated tokens per passage, or "fill": the largest one cap that keeps every retrieved passage in the budget
    select: str  # head: the first cap tokens (the sets' rule) · question: the cap-sized span sharing the most question terms
    collapse: bool = False  # whitespace runs to one space per line, blank lines dropped (PDF page furniture), before the cut
    fit: str = "qwen3"  # what the budget is fitted with: real Qwen3 prompt tokens, or the bytes/3 estimate the 4096 set used
    lead: float = 1.0  # the first passage's cap as a multiple of the others' (T-242)
    top: int = 3  # retrieved passages offered to the prompt; STEP 5 uses 3
    dedup: bool = False  # chunks with the same body count once: the top 3 are three different bodies (T-242)
    keep: bool = False  # lead only where every retrieved passage still fits; else as lead 1 (T-242, added after the grid)


    @property
    def name(self) -> str:
        return (f"{self.window}/cap{self.cap}/{self.select}" + ("/collapse" if self.collapse else "") + ("/estimate-fit" if self.fit == "estimate" else "")
                + (f"/lead{self.lead:g}" if self.lead != 1 else "") + (f"/top{self.top}" if self.top != 3 else "") + ("/dedup" if self.dedup else "") + ("/keep" if self.keep else ""))


BASELINE_4096 = Variant(4096, 512, "head", fit="estimate")
BASELINE_2048 = Variant(2048, 512, "head")
VARIANTS = [BASELINE_4096] + [Variant(w, c, s) for w in (4096, 2048) for c in (512, 768, 1024, "fill") for s in ("head", "question")]
VARIANTS += [Variant(w, c, s, collapse=True) for w in (4096, 2048) for c in (512, 768) for s in ("head", "question")]
T242_VARIANTS = [Variant(4096, "fill", "question", collapse=c, lead=lead, dedup=d) for d in (False, True) for c in (False, True) for lead in (1.0, 1.5, 2.0, 3.0)]
T242_VARIANTS += [Variant(4096, "fill", "question", collapse=c, top=2) for c in (False, True)]  # changes the STEP 5 passage count
T242_VARIANTS += [Variant(4096, "fill", "question", collapse=True, lead=2.0, dedup=True, keep=True)]  # post-hoc: no passage dropped
OUTPUT_TOKENS = {4096: 1024, 2048: 256}


@dataclass(frozen=True)
class Item:
    qid: str
    gold_id: str
    domain: str
    question: str
    gold_doc: str
    quotes: list[str]
    retrieved: list[Passage]
    split: str
    context: str = ""  # the golden passage
    elements: tuple[tuple[str, object], ...] = ()  # R-1: ("value", (number, unit)) and ("word", word)


def collapse(text: str) -> str:
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


@lru_cache(maxsize=50_000)  # the cap search and the variants ask for the same windows again
def window(text: str, question: str, cap: int, select: str) -> str:
    """The part of a passage that goes into the prompt: the head cut, or the shared question window (qa.context_prompt)."""
    return question_window(text, question, cap) if select == "question" else _prefix(text, cap)


def _built(item: Item, variant: Variant, cap: int) -> BuiltPrompt:
    retrieved = item.retrieved[:variant.top]
    caps = [round(cap * (variant.lead if i == 0 else 1)) for i in range(len(retrieved))]
    texts = [collapse(p.text) if variant.collapse else p.text for p in retrieved]
    passages = [replace(p, text=w, truncated=w != t) for p, t, c in zip(retrieved, texts, caps, strict=True) for w in [window(t, item.question, c, variant.select)]]
    budget = Budget(context_window=variant.window, max_output_tokens=OUTPUT_TOKENS[variant.window], max_passage_tokens=max(caps, default=cap))
    return build_prompt(item.question, passages, budget, estimate_tokens, count_messages=qwen3_prompt_tokens if variant.fit == "qwen3" else None)


def build(item: Item, variant: Variant) -> BuiltPrompt:
    if variant.keep and variant.lead != 1:
        built = build(item, replace(variant, keep=False))
        return built if len(built.passages) == len(item.retrieved[:variant.top]) else build(item, replace(variant, lead=1.0))
    if variant.cap != "fill":
        return _built(item, variant, variant.cap)
    # one cap for all passages, as large as keeps every passage: a passage shorter than the cap stays whole and leaves its share to
    # the longer ones. Never below 512, the sets' cap (then the budget drops later passages as it always did)
    lo, hi = 512, variant.window
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if len(_built(item, variant, mid).passages) == len(item.retrieved[:variant.top]) else (lo, mid - 1)
    return _built(item, variant, lo)


def load(eval_dir: Path, gold_file: Path) -> list[Item]:
    """Run questions joined to golden rows on (doc_id, question); run items the golden file dropped are left out."""
    gold = {(r["doc_id"], r["question"]): r for r in map(json.loads, Path(gold_file).read_text(encoding="utf-8").splitlines()) if r}
    frozen = json.loads((Path(eval_dir) / "retrievals.json").read_text(encoding="utf-8"))
    items = []
    for n, line in enumerate((Path(eval_dir) / "questions.jsonl").read_text(encoding="utf-8").splitlines()):
        q = json.loads(line) | {"qid": f"q{n:03d}"}  # the run's ids, as step5_eval.load_questions numbers the file
        if frozen[q["qid"]]["question"] != q["question"]:
            raise ValueError(f"{q['qid']}: retrievals.json and questions.jsonl disagree")
        row = gold.get((q["doc_id"], q["question"]))
        if row is None:
            continue
        r2 = next(c for c in row["rubric"] if c["id"] == "R-2")
        quotes = gold_quotes(r2)
        fields = Passage.__dataclass_fields__
        retrieved = [Passage(**{k: p[k] for k in fields if k in p}) for p in frozen[q["qid"]]["passages"]]
        r1 = next((c for c in row["rubric"] if c["id"] == "R-1"), {})
        elements = tuple([("value", tuple(v)) for v in r1.get("values") or []] + [("word", w) for w in r1.get("words") or []])
        items.append(Item(q["qid"], row["gold_id"], row["domain_tag"], q["question"], row["doc_id"], quotes, retrieved, row["split"],
                          row.get("context") or "", elements))
    return items


def sample_items(path: Path) -> list[Item]:
    """The Dev retrieval sample (qa.retrieval_eval, seed 42; a Final file is refused) with each answer's evidence_quote as its span and
    the BM25 top 3 of RAG_DATA_DIR: it chooses among variants so that the golden set only judges the chosen one."""
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    quotes = {(r["doc_id"], r["input"]["question"]): (r.get("output") or {}).get("evidence_quote") for r in rows}
    index, items = rag.current_index(), []
    for n, q in enumerate(sample(load_questions(path))):
        if quote := quotes[(q.doc_id, q.question)]:
            retrieved = [corpus_passage(c) for c, _ in index.scored(q.question, None, 3)]
            items.append(Item(f"s{n:03d}", "", q.domain_tag, q.question, q.doc_id, [quote], retrieved, "dev"))
    return items


def corpus_passage(chunk: dict) -> Passage:
    """A rag chunk as qa.step5_eval.freeze_retrievals stores it: through the same sanitize."""
    return Passage(**sanitize(asdict(Passage(**{k: chunk[k] for k in Passage.__dataclass_fields__ if k in chunk}))))


def distinct_top(index: rag.Bm25Index, question: str, top: int = 3, depth: int = 60) -> list[Passage]:
    """The BM25 top chunks of the original question in retriever order, a body already taken skipped (whitespace runs ignored)."""
    bodies, out = set(), []
    for chunk, _ in index.scored(question, None, depth):
        if (body := squash(chunk["text"])) not in bodies:
            bodies.add(body)
            out.append(corpus_passage(chunk))
            if len(out) == top:
                break
    return out


def holds(kind: str, element, text: str) -> bool:
    """qa.gold_score.r1_score's match: a word as a substring, a value by number with the units equal or one of them absent."""
    if kind == "word":
        return element in text
    number, unit = element
    return any(number == n and (not unit or not u or unit == u) for n, u in step5_eval.values(text))


def element_reach(item: Item, built: BuiltPrompt) -> list[dict]:
    """Each golden R-1 element against the prompt: where it is ("prompt"; "window": a retrieved chunk of the golden document holds it
    but the cut left it out; "not_retrieved": none does), and cut = the golden document is in the prompt, the golden passage holds the
    element and the prompt does not (T-224 class 5 without the answer)."""
    shown = squash("\n".join(m["content"] for m in built.messages if m["role"] == "user"))
    gold_in_prompt = any(p.doc_id == item.gold_doc for p in built.passages)
    context = squash(item.context)
    out = []
    for kind, element in item.elements:
        inside = holds(kind, element, shown)
        where = "prompt" if inside else "window" if any(p.doc_id == item.gold_doc and holds(kind, element, squash(p.text)) for p in item.retrieved) else "not_retrieved"
        out.append({"element": "".join(element) if kind == "value" else element, "in_prompt": inside, "where": where,
                    "cut": not inside and gold_in_prompt and holds(kind, element, context)})
    return out


def evaluate(items: list[Item], variant: Variant) -> dict:
    rows, tokens, real, elements = [], [], [], []
    limit = variant.window - OUTPUT_TOKENS[variant.window]
    for item in items:
        if variant.dedup:
            item = replace(item, retrieved=distinct_top(rag.current_index(), item.question))
        built = build(item, variant)
        elements += [{"qid": item.qid, **e} for e in element_reach(item, built)]
        tokens.append(built.prompt_tokens)
        real.append(built.prompt_tokens if variant.fit == "qwen3" else qwen3_prompt_tokens(built.messages))  # what the central LLM counts
        rows.append({"qid": item.qid, "gold_id": item.gold_id, "domain": item.domain,
                     "cause": observe(item.qid, item.domain, item.gold_doc, item.quotes, item.retrieved[:variant.top], built, limit)["cause"],
                     "gold_doc_rank": next((i + 1 for i, p in enumerate(item.retrieved) if p.doc_id == item.gold_doc), None),
                     "kept": len(built.passages), "prompt_tokens": built.prompt_tokens})
    by_domain = {}
    for d in sorted({r["domain"] for r in rows}):
        mine = [r for r in rows if r["domain"] == d]
        by_domain[d] = {"n": len(mine), "in_prompt": sum(r["cause"] == "in_prompt" for r in mine)}
    return {"variant": variant.name, "n": len(rows), "in_prompt": sum(r["cause"] == "in_prompt" for r in rows), "by_domain": by_domain,
            "causes": dict(Counter(r["cause"] for r in rows if r["cause"] != "in_prompt")),
            "prompt_tokens": {"mean": round(statistics.mean(tokens), 1), "max": max(tokens), "limit": limit},
            "qwen3_tokens": {"mean": round(statistics.mean(real), 1), "max": max(real), "over_limit": sum(r > limit for r in real)},
            "passages_kept_mean": round(statistics.mean(r["kept"] for r in rows), 2),
            "elements": {"total": len(elements), "in_prompt": sum(e["in_prompt"] for e in elements), "cut": sum(e["cut"] for e in elements),
                         "cut_items": [f"{e['qid']} {e['element']} ({e['where']})" for e in elements if e["cut"]]},
            "items": rows}


def diagnose(item: Item, depth: int = 50) -> dict:
    """For an item whose evidence missed the prompt (diagnosis only, the STEP 5 conditions keep top 3): where the gold document and the
    chunk holding a gold span rank in this corpus's BM25 at depth, and whether the spans occur anywhere in the corpus, exactly
    (whitespace runs collapsed) or only with all whitespace removed (a spacing difference, e.g. a PDF '임상 적')."""
    index = rag.current_index()
    ranked = [c for c, _ in index.scored(item.question, None, depth)]
    spans = [squash(q) for q in item.quotes]
    holds = lambda c, f: any(f(q) in f(c["text"]) for q in item.quotes)  # noqa: E731
    exact = [c for c in index.chunks if holds(c, squash)]
    loose = [] if exact else [c for c in index.chunks if holds(c, lambda s: "".join(squash(s).split()))]
    return {"top3_as_frozen": [(c["doc_id"], c["page_or_row"]) for c in ranked[:3]] == [(p.doc_id, p.page_or_row) for p in item.retrieved],
            "gold_doc_rank": next((i + 1 for i, c in enumerate(ranked) if c["doc_id"] == item.gold_doc), None),
            "evidence_chunk_rank": next((i + 1 for i, c in enumerate(ranked) if any(s in squash(c["text"]) for s in spans)), None),
            "depth": depth, "span_in_corpus": "exact" if exact else "spacing_only" if loose else "absent",
            "span_chunks": [f"{c['doc_id']}#{c['page_or_row']}" for c in (exact or loose)][:5]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qa.evidence_reach", description="T-186: golden evidence in STEP 5 prompts, per passage window variant")
    ap.add_argument("--eval-dir", required=True, type=Path, help="the Dev golden run (retrievals.json, questions.jsonl)")
    ap.add_argument("--gold", required=True, type=Path, help="gold_dev_v1.1.jsonl (a Final golden file is refused)")
    ap.add_argument("--out", required=True, type=Path, help="every variant's result (evaluation/, not committed)")
    ap.add_argument("--items-out", type=Path, help="one line per golden item, for T-187 (default: evidence_reach_items.jsonl next to --out)")
    ap.add_argument("--grid", choices=("t186", "t242"), default="t186", help="which variants; the first is the baseline")
    ap.add_argument("--dev-sample", type=Path, help="qwen3_sft_dev.jsonl: also evaluate each variant on the Dev retrieval sample")
    args = ap.parse_args(argv)
    items = load(args.eval_dir, args.gold)
    if any(i.split != "dev" for i in items):
        raise SystemExit("qa.evidence_reach: Dev golden only (T-186); Final is scored once, officially")
    variants = T242_VARIANTS if args.grid == "t242" else VARIANTS
    results = [evaluate(items, v) for v in variants]
    if args.dev_sample:
        chosen_from = sample_items(args.dev_sample)
        for variant, r in zip(variants, results, strict=True):
            got = evaluate(chosen_from, variant)
            r["sample"] = {k: got[k] for k in ("n", "in_prompt", "passages_kept_mean")} | {"over_limit": got["qwen3_tokens"]["over_limit"]}
    byq = {i.qid: i for i in items}
    missed = {r["qid"]: r for r in results[0]["items"] if r["cause"] != "in_prompt"}
    # one line per Dev golden item: the baseline cause, every variant's verdict, and for a missed item the deeper diagnosis (T-187 reads it)
    per_item = [{**{k: base[k] for k in ("qid", "gold_id", "domain", "cause", "gold_doc_rank")},
                 "in_prompt": {r["variant"]: next(x["cause"] for x in r["items"] if x["qid"] == base["qid"]) == "in_prompt" for r in results},
                 **({"diagnosis": diagnose(byq[base["qid"]])} if base["qid"] in missed else {})} for base in results[0]["items"]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"eval_dir": str(args.eval_dir), "gold": args.gold.name, "variants": results}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    items_out = args.items_out or args.out.with_name("evidence_reach_items.jsonl")
    items_out.parent.mkdir(parents=True, exist_ok=True)
    items_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in per_item), encoding="utf-8")
    for r in results:
        doms = " ".join(f"{d}={v['in_prompt']}/{v['n']}" for d, v in r["by_domain"].items())
        print(f"{r['variant']:<22} {r['in_prompt']}/{r['n']}  {doms}  qwen3 mean {r['qwen3_tokens']['mean']} max {r['qwen3_tokens']['max']}/{r['prompt_tokens']['limit']} over {r['qwen3_tokens']['over_limit']}  kept {r['passages_kept_mean']}  {r['causes']}  elements {r['elements']['in_prompt']}/{r['elements']['total']} cut {r['elements']['cut']}"
              + (f"  sample {r['sample']['in_prompt']}/{r['sample']['n']}" if "sample" in r else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
