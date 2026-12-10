"""T-178: score STEP 5 answers against the golden set's criteria (R-1, R-2) for each model version.

Inputs: an exported STEP 5 set (step5_prompts.jsonl, step5_scoring.json), the VM's step5_answers.jsonl, its eval_items.jsonl
(json_ok and ok_at_256 as the VM computed them with the real tokenizer), and a golden file (gold_*_v1.1.jsonl after the
human overrides, or v1). Per item and model:
  R-1  share of the criterion's values (number, unit; the gateway's value rule) and words that the answer states
  R-2  the answer's evidence_quote lies in the item's passage and overlaps one of the criterion's evidence spans (evidence_quotes,
       else evidence_quote; whitespace runs collapsed); r2_nospace is the same with all whitespace removed (PDF text splits words: '임상 적')
An answer whose JSON did not parse scores 0, so every version keeps the same denominator. A set item missing from the
golden file was dropped by the review and is counted, not scored. Writes the set's entry into golden_scores.json
(H-T177-GOLDFMT), keeping the file's other sets. A Final golden file needs --allow-final (one official run, user's call).

  uv run python -m qa.gold_score --set ../../training-runs/eval-sets/step5-gold-dev-v1 --answers <run>/step5_answers.jsonl \\
      --gold ../dataset-extract/output/gold_dev_v1.1.jsonl --name gold_dev_v1.1 --run-id <run_id> --out <report>/golden_scores.json
"""

import argparse
import json
import sys
from pathlib import Path

from qa import step5_eval
from qa.step5_offline import (
    MANIFEST,
    PROMPTS,
    SCORING,
    check,
    gold_quotes,
    read_answers,
    read_json,
    result,
    sha256_file,
    squash,
)

SCHEMA_VERSION = 1


def nospace(text: object) -> str:
    return "".join(squash(text).split())


def criteria(row: dict) -> tuple[dict, dict]:
    r1, r2 = (next(c for c in row["rubric"] if c["id"] == i) for i in ("R-1", "R-2"))
    return r1, r2


def r1_score(answer: dict | None, r1: dict) -> dict:
    """Found / total over the criterion's values and words; None when the criterion has neither."""
    values, words = [tuple(v) for v in r1.get("values") or []], list(r1.get("words") or [])
    body = step5_eval.answer_body(answer) if answer else ""
    stated = step5_eval.values(body)
    found_values = sum(1 for n, u in values if any(n == an and (not u or not au or u == au) for an, au in stated))
    found_words = sum(1 for w in words if w in body)
    total = len(values) + len(words)
    return {"r1": round((found_values + found_words) / total, 4) if total else None,
            "values_found": found_values, "values": len(values), "words_found": found_words, "words": len(words)}


def _overlaps(passage: str, quote: str, gold: str) -> bool:
    """quote occurs in passage at a place overlapping an occurrence of the gold quote."""
    if not quote or not gold:
        return False
    golds = [(i, i + len(gold)) for i in _starts(passage, gold)]
    return any(s < ge and gs < s + len(quote) for s in _starts(passage, quote) for gs, ge in golds)


def _starts(text: str, part: str) -> list[int]:
    out, i = [], text.find(part)
    while i >= 0:
        out.append(i)
        i = text.find(part, i + 1)
    return out


def r2_score(answer: dict | None, r2: dict, passage: str) -> dict:
    """Passes when the answer's quote overlaps any of the gold spans."""
    quote = (answer or {}).get("evidence_quote") or ""
    golds = gold_quotes(r2)
    return {"r2": float(any(_overlaps(squash(passage), squash(quote), squash(g)) for g in golds)),
            "r2_nospace": float(any(_overlaps(nospace(passage), nospace(quote), nospace(g)) for g in golds))}


def golden_rows(path: Path) -> dict[tuple[str, str], dict]:
    rows: dict[tuple[str, str], dict] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            key = (row["doc_id"], row["question"])
            if key in rows:
                raise ValueError(f"{path.name}: {key} appears twice")
            rows[key] = row
    return rows


def rate(items: list[dict], key: str) -> float | None:
    vals = [i[key] for i in items if i[key] is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def score_set(set_dir: Path, answers_file: Path, gold_file: Path, eval_items: Path | None, *, allow_final: bool = False) -> dict:
    set_dir = Path(set_dir)
    manifest, side = read_json(set_dir / MANIFEST), read_json(set_dir / SCORING)
    check("manifest", manifest, MANIFEST)
    if sha256_file(set_dir / PROMPTS) != manifest["prompts_sha256"] or side["prompts_sha256"] != manifest["prompts_sha256"]:
        raise ValueError(f"{PROMPTS} or {SCORING} does not match the manifest's prompts_sha256")
    golden = golden_rows(gold_file)
    if not allow_final and any(r.get("split") == "final" for r in golden.values()):
        raise ValueError("a Final golden file is scored once, officially: pass --allow-final only after the user's go-ahead")
    prompts = {p["item_id"]: p for p in map(json.loads, (set_dir / PROMPTS).read_text(encoding="utf-8").splitlines())}
    answers, _ = read_answers([Path(answers_file)], prompts)
    versions = sorted({v for _, v in answers})
    vm = {}  # no eval_items: json_ok and ok_at_256 stay None (the 256-token cut needs the VM's tokenizer)
    if eval_items and Path(eval_items).is_file():
        lines = [x for x in Path(eval_items).read_text(encoding="utf-8").splitlines() if x.strip()]
        vm = {(r["item_id"], r["model_version"]): r for r in map(json.loads, lines)}

    in_set = {(e["doc_id"], e["question"]) for e in side["items"]}
    if missing := sorted(set(golden) - in_set):
        raise ValueError(f"{len(missing)} golden item(s) are not in the set (e.g. {missing[0]}): export the set from this golden file")
    per_item, excluded = [], []
    for entry in side["items"]:
        row = golden.get((entry["doc_id"], entry["question"]))
        if row is None:
            excluded.append(entry["item_id"])
            continue
        r1, r2 = criteria(row)
        item = {"item_id": entry["item_id"], "gold_id": row.get("gold_id"), "domain": entry["domain"],
                "evidence_in_prompt": any(squash(g) in squash(p) for g in gold_quotes(r2) for p in entry["passages"]), "by_version": {}}
        for version in versions:
            res = result(answers[(entry["item_id"], version)], "")
            answer = res.get("answer") if res["status"] == "success" else None
            v = vm.get((entry["item_id"], version))
            item["by_version"][version] = {"status": res["status"], **r1_score(answer, r1), **r2_score(answer, r2, row["context"]),
                                           "json_ok": v["json_ok"] if v else None, "ok_at_256": v["ok_at_256"] if v else None}
        per_item.append(item)

    by_version = {}
    for version in versions:
        rows = [i["by_version"][version] | {"evidence_in_prompt": i["evidence_in_prompt"]} for i in per_item]
        seen = [r for r in rows if r["evidence_in_prompt"]]
        flags = {k: [r[k] for r in rows if r[k] is not None] for k in ("json_ok", "ok_at_256")}
        by_version[version] = {
            "r1": rate(rows, "r1"), "r2": rate(rows, "r2"), "n": len(rows),
            "json_ok_rate": round(sum(flags["json_ok"]) / len(flags["json_ok"]), 4) if flags["json_ok"] else None,
            "ok_at_256_rate": round(sum(flags["ok_at_256"]) / len(flags["ok_at_256"]), 4) if flags["ok_at_256"] else None,
            "json_ok": sum(flags["json_ok"]), "ok_at_256": sum(flags["ok_at_256"]),
            "r1_values": round(sum(r["values_found"] for r in rows) / max(1, sum(r["values"] for r in rows)), 4),
            "r1_words": round(sum(r["words_found"] for r in rows) / max(1, sum(r["words"] for r in rows)), 4),
            "r1_items": sum(r["r1"] is not None for r in rows), "r2_nospace": rate(rows, "r2_nospace"),
            "r2_in_prompt": rate(seen, "r2"), "n_in_prompt": len(seen), "template_invalid": sum(r["status"] != "success" for r in rows)}
    return {"gold_file": Path(gold_file).name, "gold_file_sha256": sha256_file(Path(gold_file)), "set": set_dir.name,
            "set_prompts_sha256": manifest["prompts_sha256"], "answers_sha256": sha256_file(Path(answers_file)),
            "items": len(per_item), "excluded": len(excluded), "excluded_items": excluded, "by_version": by_version, "per_item": per_item}


def write(out: Path, run_id: str, name: str, entry: dict) -> dict:
    """golden_scores.json keeps every set scored for the run; this set's entry is replaced."""
    out = Path(out)
    data = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"schema_version": SCHEMA_VERSION, "run_id": run_id, "sets": {}}
    if data.get("run_id") != run_id:
        raise ValueError(f"{out} belongs to run {data.get('run_id')}, not {run_id}")
    data["sets"][name] = entry
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qa.gold_score", description="T-178: R-1/R-2 golden criteria scores of STEP 5 answers, per model version")
    ap.add_argument("--set", required=True, type=Path, help="the exported STEP 5 set the answers were made from")
    ap.add_argument("--answers", required=True, type=Path, help="step5_answers.jsonl")
    ap.add_argument("--eval-items", type=Path, help="the run's eval_items.jsonl (default: next to --answers)")
    ap.add_argument("--gold", required=True, type=Path, help="golden file (gold_*_v1.1.jsonl after overrides, else v1)")
    ap.add_argument("--name", required=True, help="the set's key in golden_scores.json, e.g. gold_dev_v1.1")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True, type=Path, help="golden_scores.json of the run's report folder")
    ap.add_argument("--allow-final", action="store_true", help="score a Final golden file (only after the user's go-ahead)")
    args = ap.parse_args(argv)
    try:
        entry = score_set(args.set, args.answers, args.gold, args.eval_items or args.answers.parent / "eval_items.jsonl", allow_final=args.allow_final)
        write(args.out, args.run_id, args.name, entry)
    except (OSError, ValueError, KeyError) as exc:
        print(f"qa.gold_score: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: entry[k] for k in ("set", "gold_file", "items", "excluded", "by_version")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
