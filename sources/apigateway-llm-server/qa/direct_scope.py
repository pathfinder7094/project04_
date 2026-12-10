"""T-213: the direct-question rule of /qa match (contract v2.7.0) on Dev — the scope is applied today whenever the question's support reaches the
threshold; the new rule also needs the question to name or point at the match (qa.service.direct_out_of_scope). Dev only (Final is refused).

Per entity (and per category) of the place index, with the Dev questions grouped by the tags of their gold document:
- own_named / own_unnamed: the scope's own questions as written, split by whether the gate lets them through on their words (they name the match
  or point at it); for both, how often the gold document is in the top 3 with the scope and without it (domain None), the cost of dropping the scope
- pointing: the same questions with the entity's name replaced by '거기' (entity scopes; 'pointing' words must keep them)
- other: questions of documents without that tag, asked under the match (the T-212 failure: '예금자보호 한도는 얼마인가요?' under HMM)
- negatives: qa/floor_negatives.txt under the match (off-corpus queries)
applied = the scope would be used: support check passed (qa.calibrate_links.backed's check) and, for the new rule, the gate lets it through.

    RAG_DATA_DIR=<output> uv run python -m qa.direct_scope --questions <output>/qwen3_sft_dev.jsonl --out <dir>
"""

import argparse
import hashlib
import json
from pathlib import Path

import place_index
import rag
from qa.calibrate_links import load_dev
from qa.links import missing_terms, support, thresholds
from qa.service import direct_out_of_scope

PER_SCOPE = 30
NEGATIVES = Path(__file__).parent / "floor_negatives.txt"


def backed(question: str, m: place_index.Match) -> bool:
    """qa.evidence.backing's check on the local in-scope BM25 top 3 (no Qdrant)."""
    chunks = [c for c, _ in rag.current_index().in_scope(question, entity=m.entity, category=m.poi_category if m.rule == "category" else None, top_k=3)]
    texts = [f"{c['title_or_file']} {c['text']}" for c in chunks]
    return not missing_terms(question, texts, m.entity) and any(support(question, c["text"]) >= thresholds().question for c in chunks)


def scoped_docs(question: str, m: place_index.Match) -> set[str]:
    chunks = rag.current_index().in_scope(question, entity=m.entity, category=m.poi_category if m.rule == "category" else None, top_k=3)
    return {c["doc_id"] for c, _ in chunks}


def unscoped_docs(question: str) -> set[str]:
    return {c["doc_id"] for c, _ in rag.current_index().scored(question, None, 3)}


def pick(questions: list[str]) -> list[str]:
    return sorted(set(questions), key=lambda q: hashlib.sha256(q.encode()).hexdigest())[:PER_SCOPE]


def build(questions: Path) -> dict:
    index, pidx = rag.current_index(), place_index.latest()[1]
    doc_tags: dict[str, tuple[set[str], set[str]]] = {}
    for c, (cats, ents) in zip(index.chunks, index.tags, strict=True):
        doc_tags.setdefault(c["doc_id"], (set(), set()))[0].update(cats)
        doc_tags[c["doc_id"]][1].update(ents)
    dev = load_dev(questions)
    gold_doc = {r["input"]["question"]: r["doc_id"] for r in dev}
    negatives = [q.strip() for q in NEGATIVES.read_text(encoding="utf-8").splitlines() if q.strip() and not q.startswith("#")]
    scopes = [(place_index.revalidate(pidx, "entity", e.name, None), lambda tags, n=e.name: n in tags[1]) for e in pidx.entities] \
        + [(place_index.revalidate(pidx, "category", None, c.key), lambda tags, k=c.key: k in tags[0]) for c in pidx.categories]
    totals: dict[str, dict[str, int]] = {}
    per_scope = []
    for m, has in scopes:
        own = [r["input"]["question"] for r in dev if has(doc_tags.get(r["doc_id"], (set(), set())))]
        other = [r["input"]["question"] for r in dev if not has(doc_tags.get(r["doc_id"], (set(), set())))]
        named = [q for q in own if direct_out_of_scope(pidx, m, q) is None]
        sets = {"own_named": pick(named), "own_unnamed": pick([q for q in own if q not in set(named)]), "other": pick(other), "negatives": negatives}
        if m.rule == "entity":
            sets["pointing"] = pick([q.replace(m.entity, "거기") for q in own if m.entity in q])
        row = {"scope": m.entity or m.poi_category, "rule": m.rule}
        for kind, qs in sets.items():
            if not qs:
                continue
            ok = [backed(q, m) for q in qs]
            gated = [b and direct_out_of_scope(pidx, m, q) is None for b, q in zip(ok, qs, strict=True)]
            row[kind] = {"n": len(qs), "applied_now": sum(ok), "applied_new": sum(gated)}
            if kind.startswith("own"):
                row[kind] |= {"gold_top3_scoped": sum(gold_doc[q] in scoped_docs(q, m) for q in qs), "gold_top3_unscoped": sum(gold_doc[q] in unscoped_docs(q) for q in qs)}
            bucket = totals.setdefault(f"{m.rule}:{kind}", dict.fromkeys(row[kind], 0))
            for k, v in row[kind].items():
                bucket[k] += v
        per_scope.append(row)
    return {"questions": questions.name, "threshold": thresholds().question, "per_scope_cap": PER_SCOPE, "totals": totals, "per_scope": per_scope}


def markdown(report: dict) -> str:
    lines = ["| 범위 종류:세트 | n | 지금 규칙 적용 | 새 규칙 적용 | 정답 문서 상위 3 (범위 안) | (범위 없이) |", "| :-- | --: | --: | --: | --: | --: |"]
    lines += [f"| {k} | {v['n']} | {v['applied_now']} ({v['applied_now'] / v['n']:.1%}) | {v['applied_new']} ({v['applied_new'] / v['n']:.1%}) | "
              f"{v.get('gold_top3_scoped', '-')} | {v.get('gold_top3_unscoped', '-')} |" for k, v in sorted(report["totals"].items())]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, type=Path, help="qwen3_sft_dev.jsonl (Final is refused)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    report = build(args.questions)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "direct_scope.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "direct_scope.md").write_text(markdown(report) + "\n", encoding="utf-8")
    print(markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
