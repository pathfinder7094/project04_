"""T-102 (ADR-038): STEP 5 offline eval, so a training run on the Colab VM ends with a Base vs SFT report.

export: from an eval directory's frozen retrievals (report.json items + retrievals.json), the exact chat messages an online
        qa.step5_eval run sends (same build_prompt, same budget, same order) -> step5_prompts.jsonl + manifest, plus
        step5_scoring.json (what scoring needs: references, the passages as given, base-01's answers) so a set scores alone.
freeze: a golden set (dataset-extract gold_{final,dev}_v1.jsonl, T-170) -> an eval directory export reads: each original question
        searched once (local BM25, as qa.step5_eval) and frozen, items without any model result (T-171, ADR-076).
score:  the VM's step5_answers.jsonl files (contracts/step5-offline-eval.schema.json), checked line by line, scored with the
        online parser and score_result -> report.json / report.md. Raw answer files are copied whole next to the report.

The VM only generates; it never retrieves, edits messages or scores. Output bytes depend only on the input, except created_at.

Run (from sources/apigateway-llm-server):
  uv run python -m qa.step5_offline export --eval-dir <main>/sources/apigateway-llm-server/evaluation/dev/dq007-20261203-base-01 \\
      --context-window 4096 --out ../../training-runs/eval-sets/step5-base01
  # the same questions, retrievals and passage order for another inference budget (T-089A: the tutor endpoint's 2048 = 1792 in + 256 out),
  # fitted with the real Qwen3 tokenizer on the prompt as the VM renders it:
  uv run --with transformers==5.17.0 --with jinja2 python -m qa.step5_offline export --eval-dir <...base-01> --context-window 4096 \
      --infer-window 2048 --infer-output-tokens 256 --tokenizer Qwen/Qwen3-14B --out ../../training-runs/eval-sets/step5-base01-ctx2048
  uv run python -m qa.step5_offline freeze --questions ../dataset-extract/output/gold_final_v1.jsonl --out evaluation/final/gold-v1 \
      --golden-manifest ../dataset-extract/splits/gold_v1.manifest.json
  uv run python -m qa.step5_offline observe --eval-dir evaluation/dev/gold-dev-v1 --set ../../training-runs/eval-sets/step5-gold-dev-v1 \\
      --gold ../dataset-extract/output/gold_dev_v1.1.jsonl
  uv run python -m qa.step5_offline score --set ../../training-runs/eval-sets/step5-base01 --answers step5_answers.jsonl --out <dir>
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import statistics
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import jsonschema

import place_index
from evidence import citation
from qa.context_prompt import (
    DEFAULT_BUDGET,
    QWEN3_TOKENIZER,
    Budget,
    BuiltPrompt,
    Passage,
    _cap,
    _render,
    build_prompt,
    estimate_tokens,
    fill_question_prompt,
    qwen3_prompt_tokens,
)
from qa.service import parse_template
from qa.step5_eval import (
    AUX_LABELS,
    GENERATION,
    METRIC_LABELS,
    METRIC_NOTES,
    RATE_KEYS,
    STATUSES,
    TRAIN_FILE,
    ZERO_SCORES,
    _aggregate_metrics,
    fmt_rate,
    freeze_retrievals,
    load_questions,
    make_client,
    score_result,
    train_contexts,
)
from tracing import sanitize

SERVICE_DIR = Path(__file__).resolve().parents[1]
PROMPTS, MANIFEST, SCORING = "step5_prompts.jsonl", "step5_prompts.manifest.json", "step5_scoring.json"
RETRIEVAL = "raw single question, searched once, frozen in retrievals.json, same order for every model"


def schema() -> dict:
    path = Path(os.getenv("CONTRACTS_DIR") or SERVICE_DIR.parent.parent / "contracts") / "step5-offline-eval.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def check(kind: str, data: dict, where: str) -> None:
    s = schema()
    errors = list(jsonschema.Draft202012Validator({"$ref": f"#/$defs/{kind}", "$defs": s["$defs"]}).iter_errors(data))
    if errors:
        raise ValueError(f"{where}: schema ({kind}): {errors[0].message}")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt_sha256(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


# --- freeze ---------------------------------------------------------------------------------------------------------

def freeze(questions_file: Path, out: Path, *, train_file: Path, golden_manifest: Path | None, created_at: datetime) -> dict:
    """The golden set's questions searched once and frozen, as qa.step5_eval would (same qids, same retrieval), with no model
    result: report.json items carry the reference and gold_hit only. A golden item with a Train passage is refused, not dropped."""
    questions_file, out = Path(questions_file), Path(out)
    questions = load_questions(questions_file, train=train_contexts(train_file))
    total = sum(1 for line in questions_file.read_text(encoding="utf-8").splitlines() if line.strip())
    if len(questions) != total:
        raise ValueError(f"{total - len(questions)} item(s) of {questions_file.name} have a Train passage: the golden set must exclude them")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(questions_file, out / "questions.jsonl")

    async def search() -> dict:
        async with make_client() as client:
            return await freeze_retrievals(client, questions, 3, out / "retrievals.json")

    frozen = asyncio.run(search())
    golden = {"questions_file": questions_file.name, "questions_sha256": sha256_file(questions_file),
              "manifest_file": golden_manifest.name if golden_manifest else None, "manifest_sha256": sha256_file(golden_manifest) if golden_manifest else None}
    report = {"generated_at": stamp(created_at), "run_id": out.name, "summary": {},
              "conditions": {"retrieval": RETRIEVAL, "top_k": 3, "models": {}, "corpus_version": place_index.corpus_version(),
                             "context_budget": asdict(replace(DEFAULT_BUDGET, context_window=4096)), "golden": golden},
              "items": [{"qid": q.qid, "doc_id": q.doc_id, "domain_tag": q.domain_tag, "question": q.question, "reference": q.reference,
                         "gold_hit": q.doc_id in {p["doc_id"] for p in frozen[q.qid]["passages"]}, "results": {}} for q in questions]}
    (out / "report.json").write_text(json.dumps(sanitize(report), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


# --- export ---------------------------------------------------------------------------------------------------------

def run_budget(conditions: dict, context_window: int | None) -> Budget:
    """The budget the online run built its prompts with: recorded in report.json since T-094; older runs (base-01) need the
    endpoint's context window, as run_eval took it from the model config."""
    recorded = conditions.get("context_budget")
    if recorded:
        budget = Budget(**recorded)
        if context_window is not None and context_window != budget.context_window:
            raise ValueError(f"--context-window {context_window} differs from the run's recorded context_budget {recorded}")
        return budget
    if context_window is None:
        raise ValueError("this run's report.json has no context_budget: pass the context window its model endpoint used (--context-window)")
    return replace(DEFAULT_BUDGET, context_window=context_window)


@dataclass(frozen=True)
class Refit:
    """Another inference budget for the same set. count is the real token count of a prompt as the VM renders it."""

    budget: Budget
    count: Callable[[list[dict]], int]
    tokenizer: dict


def vm_token_counter(tokenizer_id: str) -> tuple[Callable[[list[dict]], int], dict]:
    """The prompt as scripts/train_qlora_colab.py feeds it: apply_chat_template(add_generation_prompt=True, enable_thinking=False), no special tokens added."""
    import transformers  # only this path needs it: uv run --with transformers==5.17.0 --with jinja2 (the VM's version)
    from huggingface_hub import try_to_load_from_cache

    tok = transformers.AutoTokenizer.from_pretrained(tokenizer_id)
    local = Path(tokenizer_id) / "tokenizer.json"
    cached = local if local.is_file() else Path(try_to_load_from_cache(tokenizer_id, "tokenizer.json"))

    def count(messages: list[dict]) -> int:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    return count, {"id": tokenizer_id, "revision": None if local.is_file() else cached.parent.name, "tokenizer_json_sha256": sha256_file(cached),
                   "transformers": transformers.__version__, "rendered_as": "apply_chat_template(add_generation_prompt=True, enable_thinking=False)"}


def refit_prompt(question: str, passages: list[Passage], run: Budget, refit: Refit) -> BuiltPrompt:
    """Passages are capped as the run capped them (so a kept passage is the same text as in the run's set), then the longest prefix in
    retriever order whose rendered prompt fits the new input budget is kept. Only how many passages fit changes."""
    limit = refit.budget.context_window - refit.budget.max_output_tokens
    capped = [_cap(p, run.max_passage_tokens, estimate_tokens) for p in passages]
    kept: list[Passage] = []
    for p in capped:
        if refit.count(_render(question, [*kept, p])) > limit:
            break
        kept.append(p)
    messages = _render(question, kept)
    size = refit.count(messages)
    if size > limit:
        raise ValueError(f"the question alone is {size} tokens, over the input budget {limit}")
    return BuiltPrompt(messages=messages, passages=kept, dropped=[p.doc_id for p in capped[len(kept):]], prompt_tokens=size)


def relative_eval_dir(eval_dir: Path) -> str:
    parts = eval_dir.resolve().parts
    if "evaluation" not in parts:
        raise ValueError(f"{eval_dir} is not under an evaluation/ directory")
    return "/".join(parts[len(parts) - 1 - parts[::-1].index("evaluation"):])


def export(eval_dir: Path, out: Path, *, context_window: int | None, created_at: datetime, refit: Refit | None = None,
           passage_rule: str | None = None) -> dict:
    eval_dir = Path(eval_dir)
    report, frozen = read_json(eval_dir / "report.json"), read_json(eval_dir / "retrievals.json")
    budget = run_budget(report.get("conditions") or {}, context_window)
    base01_versions = (report.get("conditions") or {}).get("models") or {}
    prompts, scoring, sizes, seen = [], [], {}, []
    spans = golden_spans(eval_dir / "questions.jsonl")
    if refit and passage_rule:
        raise ValueError("--passage-rule builds for the run's budget; it does not go with --infer-window")
    for it, passages, built in built_items(report, frozen, budget, refit, passage_rule):
        qid = it["qid"]
        entry = {"item_id": qid, "doc_id": it["doc_id"], "domain": it["domain_tag"], "question": it["question"], "reference": it.get("reference"),
                 "gold_hit": it["doc_id"] in {p.doc_id for p in passages}, "prompt_sha256": None, "passages": [], "citations": [], "dropped": [], "truncated": [],
                 "base01": {name: {"model_version": base01_versions.get(name), "status": r.get("status"), "answer_summary": (r.get("answer") or {}).get("answer_summary"),
                                   "scores": r.get("scores"), "latency_ms": r.get("latency_ms"), "completion_tokens": r.get("completion_tokens")}
                            for name, r in (it.get("results") or {}).items()}}
        if built:  # an item with no passage is skipped online (skipped_no_evidence): no prompt, as no model call
            seen.append(observe(qid, it["domain_tag"], it["doc_id"], spans.get((it["doc_id"], it["question"]), []), passages, built, limit_of(refit.budget if refit else budget)))
            sizes[qid] = (built.prompt_tokens, len(passages), len(built.passages))
            line = {"kind": "prompt", "schema_version": 1, "item_id": qid, "domain": it["domain_tag"], "messages": built.messages,
                    "prompt_sha256": prompt_sha256(built.messages)}
            check("prompt", line, f"prompt {qid}")
            prompts.append(line)
            entry |= {"prompt_sha256": line["prompt_sha256"], "passages": [p.text for p in built.passages], "citations": [citation(p) for p in built.passages],
                      "dropped": built.dropped, "truncated": [p.doc_id for p in built.passages if p.truncated]}
        scoring.append(entry)
    text = jsonl(prompts)
    used = refit.budget if refit else budget
    manifest = {"kind": "manifest", "schema_version": 1, "eval_dir": relative_eval_dir(eval_dir), "created_at": stamp(created_at), "count": len(prompts),
                "prompts_sha256": hashlib.sha256(text.encode()).hexdigest(), "questions_sha256": sha256_file(eval_dir / "questions.jsonl"),
                "retrievals_sha256": sha256_file(eval_dir / "retrievals.json"), "corpus_version": (report.get("conditions") or {}).get("corpus_version") or "",
                "generation": {"temperature": GENERATION["temperature"], "max_tokens": used.max_output_tokens, "enable_thinking": False}}
    if passage_rule:
        manifest["passage_rule"] = rule_record(passage_rule, budget)
    if golden := (report.get("conditions") or {}).get("golden"):
        manifest["golden"] = golden
    if refit:
        manifest["refit"] = {
            "context_budget": asdict(refit.budget), "run_context_budget": asdict(budget), "token_counter": refit.tokenizer,
            "prompt_tokens_max": max(s[0] for s in sizes.values()),
            "passages": {"retrieved": sum(s[1] for s in sizes.values()), "kept": sum(s[2] for s in sizes.values()),
                         "dropped": sum(s[1] - s[2] for s in sizes.values())},
            "items_with_dropped_passages": sorted(q for q, s in sizes.items() if s[2] < s[1]),
            "items_with_no_passage_kept": sorted(q for q, s in sizes.items() if s[2] == 0),
            "items_whose_gold_passage_was_dropped": sorted(e["item_id"] for e in scoring if e["gold_hit"] and e["prompt_sha256"]
                                                           and e["doc_id"] not in {c["doc_id"] for c in e["citations"]}),
        }
    check("manifest", manifest, "manifest")
    side = {"prompts_sha256": manifest["prompts_sha256"], "context_budget": asdict(used), "base01_reference": (report.get("summary") or {}).get("metrics"),
            "items": scoring}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / PROMPTS).write_text(text, encoding="utf-8")
    clean = sanitize(side)  # hashes are not personal data, but a 13-digit run in one looks like an RRN to the masker (T-178)
    clean["prompts_sha256"] = side["prompts_sha256"]
    for kept, entry in zip(clean["items"], scoring, strict=True):
        kept["prompt_sha256"] = entry["prompt_sha256"]
    (out / SCORING).write_text(json.dumps(clean, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_observations(out, observations(seen, manifest["prompts_sha256"], (eval_dir / "questions.jsonl").name))
    return manifest


# --- observations (T-186): what each prompt kept of its retrieval, beside the set, never in it ----------------------

OBSERVATIONS = "step5_prompts.observations.json"
ESCAPE = re.compile(r"\\(?=[^\w\s])")  # markdown escapes: DART chunks read '(\\*)' and '3\\)' where golden passages read '(*)' and '3)' (DQ-034)
CAUSES = ("a_gold_doc_not_in_top_k", "b_other_chunk_of_gold_doc", "c_cut_by_cap", "d_dropped_by_budget", "d_other")


def squash(text: object) -> str:
    """Whitespace runs to one space and markdown escapes dropped: how a golden span is matched in a passage or an answer quote."""
    return " ".join(ESCAPE.sub("", str(text or "")).split())


def gold_quotes(r2: dict) -> list[str]:
    """The R-2 criterion's evidence spans: several separate sentences (evidence_quotes, ADR-077 supplement) or the one evidence_quote."""
    return [q for q in (r2.get("evidence_quotes") or [r2.get("evidence_quote")]) if q]


def golden_spans(path: Path) -> dict[tuple[str, str], list[str]]:
    """(doc_id, question) -> R-2 spans of a golden file or a golden eval directory's questions.jsonl; empty for a set without rubrics."""
    spans = {}
    for row in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines()):
        r2 = next((c for c in row.get("rubric") or [] if c.get("id") == "R-2"), None)
        if r2:
            spans[(row["doc_id"], row["question"])] = gold_quotes(r2)
    return spans


def limit_of(budget: Budget) -> int:
    return budget.context_window - budget.max_output_tokens


PASSAGE_RULES = {"fill-question": fill_question_prompt}  # ADR-078: step5-gold-dev-v2


def rule_record(name: str, budget: Budget) -> dict:
    """What the manifest says about the rule: enough to rebuild the prompts and for training (T-184) to cut passages the same way."""
    repo, revision = QWEN3_TOKENIZER
    return {"name": name, "function": f"qa.context_prompt.{PASSAGE_RULES[name].__name__}", "min_cap": budget.max_passage_tokens,
            "select": "question", "token_counter": f"{repo}@{revision}", "context_budget": asdict(budget)}


def built_items(report: dict, frozen: dict, budget: Budget, refit: "Refit | None", passage_rule: str | None = None):
    """(report item, its frozen passages, its prompt or None when nothing was retrieved), in report order: the one way a set is built."""
    for it in report["items"]:
        retrieval = frozen.get(it["qid"])
        if retrieval is None or retrieval["question"] != it["question"]:
            raise ValueError(f"{it['qid']}: retrievals.json has no frozen retrieval for this question")
        passages = [Passage(**p) for p in retrieval["passages"]]
        built = None
        if passages:
            if passage_rule:
                built = PASSAGE_RULES[passage_rule](it["question"], passages, budget)
            else:
                built = refit_prompt(it["question"], passages, budget, refit) if refit else build_prompt(it["question"], passages, budget)
        yield it, passages, built


def classify(quotes: list[str], gold_doc: str, retrieved: list[Passage], kept: list[Passage]) -> str:
    """The first cause, in pipeline order, that explains why no golden span is in the prompt ('in_prompt' when one is)."""
    has = lambda ps: any(squash(q) in squash(p.text) for q in quotes for p in ps)  # noqa: E731
    if has(kept):
        return "in_prompt"
    for i, p in enumerate(retrieved):
        if has([p]):
            return "c_cut_by_cap" if i < len(kept) else "d_dropped_by_budget"
    if any(p.doc_id == gold_doc for p in retrieved):
        return "b_other_chunk_of_gold_doc"
    return "a_gold_doc_not_in_top_k" if retrieved else "d_other"


def observe(item_id: str, domain: str, gold_doc: str, quotes: list[str], retrieved: list[Passage], built: BuiltPrompt, limit: int) -> dict:
    """One prompt's observation: each retrieved passage's estimated tokens before and after the cut (the cap is measured in them),
    whether it was kept whole, cut or dropped by the budget, the prompt's tokens as the set fitted them, and with golden spans whether
    one reached the prompt and, if not, why."""
    passages = []
    for i, p in enumerate(retrieved):
        kept = built.passages[i] if i < len(built.passages) else None
        passages.append({"doc_id": p.doc_id, "page_or_row": p.page_or_row, "tokens_original": estimate_tokens(p.text),
                         "tokens_kept": estimate_tokens(kept.text) if kept else 0,
                         "status": "dropped" if kept is None else "cut" if kept.truncated else "whole"})
    cause = classify(quotes, gold_doc, retrieved, built.passages) if quotes else None
    return {"item_id": item_id, "domain": domain, "passages": passages, "prompt_tokens": built.prompt_tokens, "input_limit": limit,
            "budget_used": round(built.prompt_tokens / limit, 4), "evidence_in_prompt": cause == "in_prompt" if quotes else None, "cause": cause}


def _aggregate(items: list[dict]) -> dict:
    passages = [p for i in items for p in i["passages"]]
    judged = [i for i in items if i["evidence_in_prompt"] is not None]
    return {"items": len(items), "passages": len(passages),
            "passages_cut_rate": round(sum(p["status"] == "cut" for p in passages) / len(passages), 4) if passages else None,
            "passages_dropped_rate": round(sum(p["status"] == "dropped" for p in passages) / len(passages), 4) if passages else None,
            "budget_used_mean": round(statistics.mean(i["budget_used"] for i in items), 4) if items else None,
            "evidence_in_prompt": {"n": len(judged), "in_prompt": sum(i["evidence_in_prompt"] for i in judged)} if judged else None,
            "causes": {c: n for c in CAUSES if (n := sum(i["cause"] == c for i in judged))}}


def observations(items: list[dict], prompts_sha256: str, gold_name: str) -> dict:
    return {"kind": "observations", "schema_version": 1, "prompts_sha256": prompts_sha256, "golden_spans_from": gold_name,
            "summary": _aggregate(items), "by_domain": {d: _aggregate([i for i in items if i["domain"] == d]) for d in sorted({i["domain"] for i in items})},
            "items": items}


def write_observations(set_dir: Path, obs: dict) -> None:
    (Path(set_dir) / OBSERVATIONS).write_text(json.dumps(obs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def observe_set(eval_dir: Path, set_dir: Path, *, gold_file: Path | None = None, write: bool = True) -> dict:
    """Observations of an exported set, written beside it without touching it: the prompts are rebuilt the way export built them
    (budget from its step5_scoring.json, or its manifest's refit with the Qwen3 tokenizer) and must hash to the manifest's
    prompts_sha256. Golden spans come from gold_file (e.g. gold_dev_v1.1 after the review) or the eval directory's questions; an item the
    golden file does not hold (dropped by the review) is observed but not judged."""
    eval_dir, set_dir = Path(eval_dir), Path(set_dir)
    manifest, side = read_json(set_dir / MANIFEST), read_json(set_dir / SCORING)
    report, frozen = read_json(eval_dir / "report.json"), read_json(eval_dir / "retrievals.json")
    if fit := manifest.get("refit"):
        budget, refit = Budget(**fit["run_context_budget"]), Refit(Budget(**fit["context_budget"]), qwen3_prompt_tokens, fit["token_counter"])
    else:
        budget, refit = Budget(**side["context_budget"]), None
    rule = (manifest.get("passage_rule") or {}).get("name")
    if rule:
        budget = Budget(**manifest["passage_rule"]["context_budget"])
    gold = Path(gold_file) if gold_file else eval_dir / "questions.jsonl"
    spans = golden_spans(gold)
    seen, lines = [], []
    for it, passages, built in built_items(report, frozen, budget, refit, rule):
        if built:
            lines.append({"kind": "prompt", "schema_version": 1, "item_id": it["qid"], "domain": it["domain_tag"], "messages": built.messages,
                          "prompt_sha256": prompt_sha256(built.messages)})
            seen.append(observe(it["qid"], it["domain_tag"], it["doc_id"], spans.get((it["doc_id"], it["question"]), []), passages, built,
                                limit_of(refit.budget if refit else budget)))
    if hashlib.sha256(jsonl(lines).encode()).hexdigest() != manifest["prompts_sha256"]:
        raise ValueError(f"{set_dir.name}: the rebuilt prompts differ from the manifest's prompts_sha256; not observing a set this run did not make")
    obs = observations(seen, manifest["prompts_sha256"], gold.name)
    if write:
        write_observations(set_dir, obs)
    return obs



# --- score ----------------------------------------------------------------------------------------------------------

def result(answer: dict, raw_path: str) -> dict:
    """An answer line as run_model would have returned it online, plus where its raw text is kept."""
    common = {"finish_reason": answer["finish_reason"], "prompt_tokens": answer["prompt_tokens"], "completion_tokens": answer["output_tokens"],
              "latency_ms": round(answer["seconds"] * 1000, 2), "adapter": answer["adapter"], "raw_path": raw_path}
    if answer["error"] is not None or answer["finish_reason"] == "error":
        return {"status": "call_failed", "error": answer["error"] or "finish_reason error", "raw": answer["text"], **common}
    try:
        return {"status": "success", "answer": parse_template(answer["text"]).model_dump(), **common}
    except ValueError as exc:
        return {"status": "template_invalid", "error": type(exc).__name__, "error_detail": str(exc), "raw": answer["text"], **common}


def read_answers(files: list[Path], prompts: dict[str, dict]) -> tuple[dict[tuple[str, str], dict], list[dict]]:
    """Every line checked before anything is written: schema, a known item, its prompt_sha256, once per model version, no item missing."""
    answers: dict[tuple[str, str], dict] = {}
    sources = []
    for n, path in enumerate(files, 1):
        kept = f"answers/{n:02d}-{path.name}"
        lines = path.read_text(encoding="utf-8").splitlines()
        sources.append({"file": kept, "from": path.name, "sha256": sha256_file(path), "lines": len(lines)})
        for number, raw in enumerate(lines, 1):
            where = f"{path.name}:{number}"
            try:
                answer = json.loads(raw)
            except ValueError:
                raise ValueError(f"{where}: schema (answer): not a JSON object") from None
            check("answer", answer, where)
            prompt = prompts.get(answer["item_id"])
            if prompt is None:
                raise ValueError(f"{where}: unknown item_id {answer['item_id']}")
            if answer["prompt_sha256"] != prompt["prompt_sha256"]:
                raise ValueError(f"{where}: prompt_sha256 differs from the exported prompt of {answer['item_id']}")
            key = (answer["item_id"], answer["model_version"])
            if key in answers:
                raise ValueError(f"{where}: {key[1]} answers {key[0]} twice")
            answers[key] = answer | {"raw_path": f"{kept}:{number}"}
    for version in sorted({v for _, v in answers}):
        if missing := [i for i in prompts if (i, version) not in answers]:
            raise ValueError(f"{version}: missing answers for {', '.join(missing)}")
    return answers, sources


def gap(sft: dict, base: dict) -> dict:
    return {k: round(sft[k] - base[k], 4) if sft[k] is not None and base[k] is not None and sft["evaluated"] and base["evaluated"] else None for k in RATE_KEYS}


def score(set_dir: Path, files: list[Path], out: Path, *, created_at: datetime) -> dict:
    set_dir, out = Path(set_dir), Path(out)
    manifest, side = read_json(set_dir / MANIFEST), read_json(set_dir / SCORING)
    check("manifest", manifest, MANIFEST)
    if sha256_file(set_dir / PROMPTS) != manifest["prompts_sha256"] or side["prompts_sha256"] != manifest["prompts_sha256"]:
        raise ValueError(f"{PROMPTS} or {SCORING} does not match the manifest's prompts_sha256: export the set again")
    prompts = {p["item_id"]: p for p in map(json.loads, (set_dir / PROMPTS).read_text(encoding="utf-8").splitlines())}
    answers, sources = read_answers([Path(f) for f in files], prompts)
    versions = sorted({v for _, v in answers})  # base sorts before every sft:<tag>

    items = []
    for entry in side["items"]:
        results = {}
        for version in versions:
            answer = answers.get((entry["item_id"], version))
            if answer is None:  # no prompt: skipped online too
                results[version] = {"status": "skipped_no_evidence", "scores": dict(ZERO_SCORES)}
                continue
            res = result(answer, answer["raw_path"])
            res["scores"] = score_result(res, entry["reference"], entry["gold_hit"], entry["passages"])
            results[version] = res
        items.append({k: entry[k] for k in ("item_id", "doc_id", "domain", "question", "reference", "gold_hit", "prompt_sha256", "citations", "dropped", "truncated")}
                     | {"results": results, "base01": entry["base01"]})

    metrics = {v: _aggregate_metrics(items, v, v) for v in versions}
    domains = sorted({i["domain"] for i in items})
    summary = {
        "total_questions": len(items), "prompted": len(prompts), "retrieval_failed": sum(1 for i in items if not i["gold_hit"]),
        "models": {v: {s: sum(1 for i in items if i["results"][v]["status"] == s) for s in STATUSES} for v in versions},
        "metrics": metrics,
        "by_domain": {d: {v: _aggregate_metrics([i for i in items if i["domain"] == d], v, v) for v in versions} for d in domains},
        "sft_minus_base": {v: gap(metrics[v], metrics["base"]) for v in versions if v != "base" and "base" in metrics},
        "base01_reference": side.get("base01_reference"),
    }
    report = sanitize({
        "created_at": stamp(created_at), "kind": "step5_offline",
        "set": {k: manifest[k] for k in ("eval_dir", "count", "prompts_sha256", "questions_sha256", "retrievals_sha256", "corpus_version")},
        "conditions": {"retrieval": RETRIEVAL, "generation": manifest["generation"], "context_budget": side["context_budget"],
                       "models": {v: next(a["adapter"] for (_, mv), a in sorted(answers.items()) if mv == v) for v in versions},
                       "answers": sources, "scoring": "qa.service.parse_template + qa.step5_eval.score_result (same as an online run)"},
        "summary": summary,
        "items": items,
    })
    out.mkdir(parents=True, exist_ok=True)
    (out / "answers").mkdir(exist_ok=True)
    for path, source in zip(files, sources, strict=True):
        shutil.copyfile(path, out / source["file"])
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(markdown(report), encoding="utf-8")
    return report


def _cell(text: object) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def markdown(report: dict) -> str:
    s, c, st = report["summary"], report["conditions"], report["set"]
    versions = list(s["models"])
    ref = s.get("base01_reference") or {}
    labels = [*METRIC_LABELS, *AUX_LABELS]
    names = [*METRIC_LABELS.values(), *AUX_LABELS.values()]
    lines = [
        "# STEP 5 오프라인 평가 리포트 (학습 VM 답 · 로컬 채점)", "",
        f"- 생성 시각: {report['created_at']}",
        f"- 질문 세트: {st['eval_dir']} 동결 검색, 문항 {s['total_questions']}(프롬프트 {st['count']}), prompts_sha256 {st['prompts_sha256']}",
        f"- 통제 조건: {c['retrieval']} · 생성 {json.dumps(c['generation'])} · 코퍼스 {st['corpus_version'] or '-'}",
        f"- 채점: {c['scoring']}",
        f"- 모델: {', '.join(f'{v}' + (f' ({a['hf_repo']}@{a['hf_commit_sha']})' if a else ' (어댑터 끔)') for v, a in c['models'].items())}",
        f"- 답 파일: {', '.join(f'{a['file']} ({a['lines']}줄, sha256 {a['sha256'][:12]})' for a in c['answers'])}", "",
        "## 상태", "", "| 모델 | 성공 | 호출 실패 | 템플릿 오류 | 근거 없음 건너뜀 |", "|---|---|---|---|---|",
        *(f"| {v} | {m['success']} | {m['call_failed']} | {m['template_invalid']} | {m['skipped_no_evidence']} |" for v, m in s["models"].items()), "",
        "## 정량 비교 (Base vs SFT, base-01 LAN은 참고)", "",
        "| 모델 | " + " | ".join(names) + " | 평균 출력 토큰 | p50(ms) |", "|---|" + "---:|" * (len(labels) + 2),
        *(f"| {v} | " + " | ".join(fmt_rate(m, k) for k in labels) + f" | {m['avg_completion_tokens']} | {m['latency_p50_ms']} |" for v, m in s["metrics"].items()),
        *(f"| 참고: base-01 {name} ({m.get('model_version', '-')}, LAN) | " + " | ".join(fmt_rate(m, k) if k in m else "-" for k in labels) + " | - | - |"
          for name, m in ref.items()), "",
    ]
    if s["sft_minus_base"]:
        lines += ["## SFT − Base 차이", "", "| 모델 | " + " | ".join(METRIC_LABELS[k] for k in RATE_KEYS) + " |", "|---|" + "---:|" * len(RATE_KEYS),
                  *(f"| {v} | " + " | ".join("-" if d[k] is None else f"{d[k] * 100:+.1f}%p" for k in RATE_KEYS) + " |" for v, d in s["sft_minus_base"].items()), ""]
    lines += ["## 도메인별", "", "| 도메인 | 모델 | 문항 | " + " | ".join(names) + " |", "|---|---|---:|" + "---:|" * len(labels),
              *(f"| {d} | {v} | {m['evaluated']} | " + " | ".join(fmt_rate(m, k) for k in labels) + " |" for d, per in s["by_domain"].items() for v, m in per.items()),
              "", *METRIC_NOTES, "", "## 문항별 결과 (원문은 raw_path의 답 파일 줄)", "",
              "| 문항 | 도메인 | 검색 적중 | " + " | ".join(versions) + " | 참고: base-01 |", "|---|---|---|" + "---|" * (len(versions) + 1)]
    for i in report["items"]:
        cells = []
        for v in versions:
            r = i["results"][v]
            head = (r.get("answer") or {}).get("answer_summary") or r["status"]
            cells.append(f"{head} ({r.get('finish_reason', '-')}, {r.get('completion_tokens', '-')}토큰, {r.get('latency_ms', '-')}ms)" if "finish_reason" in r else head)
        base01 = "; ".join(f"{b.get('answer_summary') or b.get('status')}" for b in i["base01"].values()) or "-"
        lines.append(f"| {i['item_id']} | {i['domain']} | {'O' if i['gold_hit'] else 'X'} | " + " | ".join(map(_cell, cells)) + f" | {_cell(base01)} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qa.step5_offline", description="STEP 5 offline eval: export prompts for the training VM, score its answers")
    sub = ap.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export", help="frozen retrievals of an eval directory -> step5_prompts.jsonl + manifest + step5_scoring.json")
    ex.add_argument("--eval-dir", required=True, type=Path)
    ex.add_argument("--out", required=True, type=Path)
    ex.add_argument("--context-window", type=int, help="the run's model context window, for runs whose report.json has no context_budget (base-01: 4096)")
    ex.add_argument("--infer-window", type=int, help="rebuild the prompts for this inference context window (input + output), e.g. 2048")
    ex.add_argument("--infer-output-tokens", type=int, help="output tokens of that window, e.g. 256 (the manifest's max_tokens)")
    ex.add_argument("--passage-rule", choices=["fill-question"], help="cut passages by this rule instead of the head cut (ADR-078: step5-gold-dev-v2)")
    ex.add_argument("--tokenizer", help="tokenizer that counts the rebuilt prompts as the VM renders them, e.g. Qwen/Qwen3-14B")
    fr = sub.add_parser("freeze", help="a golden set's questions -> an eval directory with frozen retrievals and no model result")
    fr.add_argument("--questions", required=True, type=Path, help="gold_final_v1.jsonl or gold_dev_v1.jsonl from dataset-extract")
    fr.add_argument("--out", required=True, type=Path, help="an eval directory under evaluation/")
    fr.add_argument("--train-file", type=Path, help=f"Train SFT JSONL (default: {TRAIN_FILE} next to --questions)")
    fr.add_argument("--golden-manifest", type=Path, help="the golden set's manifest, whose sha256 the set records")
    sc = sub.add_parser("score", help="step5_answers.jsonl files from the VM -> report.json / report.md")
    sc.add_argument("--set", required=True, type=Path, help="directory with the exported set")
    sc.add_argument("--answers", required=True, type=Path, nargs="+")
    sc.add_argument("--out", required=True, type=Path)
    ob = sub.add_parser("observe", help=f"an exported set -> {OBSERVATIONS} beside it (the set's own files untouched)")
    ob.add_argument("--eval-dir", required=True, type=Path, help="the eval directory the set was exported from")
    ob.add_argument("--set", required=True, type=Path, help="directory with the exported set")
    ob.add_argument("--gold", type=Path, help="golden file whose R-2 spans to look for (default: the eval directory's questions.jsonl)")
    args = ap.parse_args(argv)
    now = datetime.now(UTC).replace(microsecond=0)
    try:
        if args.command == "freeze":
            report = freeze(args.questions, args.out, train_file=args.train_file or args.questions.parent / TRAIN_FILE, golden_manifest=args.golden_manifest,
                            created_at=now)
            print(json.dumps({"items": len(report["items"]), "gold_hit": sum(i["gold_hit"] for i in report["items"]),
                              "corpus_version": report["conditions"]["corpus_version"]}, ensure_ascii=False))
        elif args.command == "export":
            refit = None
            if (args.infer_window, args.infer_output_tokens, args.tokenizer) != (None, None, None):
                if None in (args.infer_window, args.infer_output_tokens, args.tokenizer):
                    raise ValueError("--infer-window, --infer-output-tokens and --tokenizer go together")
                count, tokenizer = vm_token_counter(args.tokenizer)
                refit = Refit(Budget(context_window=args.infer_window, max_output_tokens=args.infer_output_tokens), count, tokenizer)
            manifest = export(args.eval_dir, args.out, context_window=args.context_window, created_at=now, refit=refit, passage_rule=args.passage_rule)
            print(json.dumps(manifest, ensure_ascii=False, indent=1))
        elif args.command == "observe":
            obs = observe_set(args.eval_dir, args.set, gold_file=args.gold)
            print(json.dumps({"set": args.set.name, "summary": obs["summary"], "by_domain": obs["by_domain"]}, ensure_ascii=False, indent=1))
        else:
            report = score(args.set, args.answers, args.out, created_at=now)
            print(json.dumps({k: report["summary"][k] for k in ("models", "sft_minus_base")}, ensure_ascii=False, indent=1))
            print(f"report: {args.out / 'report.md'}")
    except (OSError, ValueError) as exc:
        print(f"qa.step5_offline {args.command}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
