"""T-094 / H-010: rescore a stored STEP 5 run without calling a model or searching again.

Reads <run>/report.json and <run>/retrievals.json, rebuilds the passages each model was given (same order, same cut) from the
frozen retrievals and the run's context window, and writes rescore.json and rescore.md (into <run>, or --out): stored scores, the
old formula recomputed (must equal the stored scores), and the new and aux (T-134) scores side by side. report.json is never rewritten.

Run: uv run python -m qa.step5_rescore evaluation/dev/dq007-20261203-base-01 --context-window 4096 [--out <dir>]
"""

import argparse
import json
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

from qa.context_prompt import DEFAULT_BUDGET, Passage, build_prompt
from qa.step5_eval import (
    AUX_LABELS,
    AUX_RATE_KEYS,
    METRIC_LABELS,
    METRIC_NOTES,
    NEW_RATE_KEYS,
    OLD_RATE_KEYS,
    TOKEN_ESTIMATE,
    VIEW_LABELS,
    _aggregate_metrics,
    budget_lines,
    fmt_rate,
    input_counts,
    score_result,
    train_context_views,
)

LOST_DETAIL = "parser 오류 상세가 저장되지 않았고 원응답은 앞 {n}자만 남아 실패 지점과 인용문을 확인할 수 없다(모델 재호출 금지로 보충하지 않음)"


def _rebuilt(item: dict, frozen: dict, budget) -> dict:
    qid = item["qid"]
    if frozen[qid]["question"] != item["question"]:
        raise ValueError(f"{qid}: retrievals.json belongs to a different question")
    passages = [Passage(**p) for p in frozen[qid]["passages"]]
    built = build_prompt(item["question"], passages, budget) if passages else None
    truncated = [p.doc_id for p in built.passages if p.truncated] if built else []
    dropped = built.dropped if built else []
    if (truncated, dropped) != (item["retrieval"]["truncated"], item["retrieval"]["dropped"]):
        raise ValueError(f"{qid}: context window {budget.context_window} does not rebuild the stored truncation (truncated {truncated} vs "
                         f"{item['retrieval']['truncated']}, dropped {dropped} vs {item['retrieval']['dropped']}); pass the run's window")
    texts = [p.text for p in built.passages] if built else []
    results = {name: {**res, "scores": score_result(res, item["reference"], item["retrieval"]["gold_hit"], texts)} for name, res in item["results"].items()}
    return {**item, "results": results}


def rescore(run_dir: Path, context_window: int, *, out: Path | None = None) -> dict:
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    frozen = json.loads((run_dir / "retrievals.json").read_text(encoding="utf-8"))
    budget = replace(DEFAULT_BUDGET, context_window=context_window)
    versions = report["conditions"]["models"]
    items = [_rebuilt(item, frozen, budget) for item in report["items"]]

    tc = report["conditions"].get("train_context")
    stored_views = {"all": report["summary"]["metrics"]} | ({k: v["metrics"] for k, v in report["summary"]["train_context_views"].items() if k in VIEW_LABELS} if tc else {})
    new_views = {"all": {"n": len(items), "metrics": {m: _aggregate_metrics(items, m, v) for m, v in versions.items()}}}
    if tc:
        new_views |= {k: v for k, v in train_context_views(items, versions, tc["ratio"], tc["run_ratio"]).items() if k in VIEW_LABELS}
    views = {
        key: {"n": new_views[key]["n"]} | {m: {"stored": {k: stored_views[key][m][k] for k in OLD_RATE_KEYS},
                                              "recomputed_old": {k: new[k] for k in OLD_RATE_KEYS},
                                              "new": {k: new[k] for k in (*NEW_RATE_KEYS, "answer_value_recall_n", *AUX_RATE_KEYS, "answer_value_recall_clean_n")}}
                                          for m, new in new_views[key]["metrics"].items()}
        for key in stored_views
    }
    for key, v in views.items():
        for m in versions:
            if v[m]["stored"] != v[m]["recomputed_old"]:
                raise ValueError(f"view {key}, {m}: the old formula on the stored results gives {v[m]['recomputed_old']}, the report says {v[m]['stored']}")

    result = {
        "run_id": report["run_id"],
        "rescored_at": datetime.now(UTC).isoformat(),
        "source": "report.json + retrievals.json of this run; no model call, no search",
        "context_budget": asdict(budget),
        "token_estimate": TOKEN_ESTIMATE,
        "input": {**input_counts(items), "stored_input_truncated": report["summary"]["input_truncated"]},
        "views": views,
        "not_recomputable": [
            {"qid": i["qid"], "model": m, "error": r.get("error"), "raw_saved_characters": len(r.get("raw") or ""), "reason": LOST_DETAIL.format(n=len(r.get("raw") or ""))}
            for i in items for m, r in i["results"].items() if r["status"] == "template_invalid" and "error_detail" not in r
        ],
        "items": [{"qid": i["qid"], "train_context_overlap": i.get("train_context_overlap", False), "model": m, "status": r["status"], "scores": r["scores"]}
                  for i in items for m, r in i["results"].items()],
    }
    target = Path(out) if out is not None else run_dir
    target.mkdir(parents=True, exist_ok=True)
    (target / "rescore.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (target / "rescore.md").write_text(markdown(result), encoding="utf-8")
    return result


def markdown(r: dict) -> str:
    def pct(v: float | None) -> str:
        return "-" if v is None else f"{v * 100:.1f}%"

    old_labels = [METRIC_LABELS[k] for k in OLD_RATE_KEYS]
    lines = [
        f"# STEP 5 점수 재계산: {r['run_id']} (T-094, H-010)",
        "",
        f"- 재계산 시각: {r['rescored_at']}",
        "- 입력: 이 실행의 report.json(저장된 모델 응답)과 retrievals.json(고정 검색). 모델 재호출·재검색 없음, 지문 순서 그대로.",
        "- 모델에 준 지문은 retrievals.json과 아래 예산으로 다시 만들었고, 문항마다 잘린 지문·뺀 지문 목록이 저장 기록과 같은지 확인했다.",
        *budget_lines(r["context_budget"], r["input"]),
        f"- 저장된 보고서의 input_truncated: {r['input']['stored_input_truncated']} (T-094 전에는 지문 상한 적용과 예산 초과 제외를 합쳐 셌다)",
        "",
        "## 기존 점수(저장값 / 같은 산식 재계산)와 원문 대조 점수",
        "",
        "| 집계 | 문항 수 | 모델 | " + " | ".join(f"{label} 저장 / 재계산" for label in old_labels) + " | "
        + " | ".join([*(METRIC_LABELS[k] for k in NEW_RATE_KEYS), *AUX_LABELS.values()]) + " |",
        "|---|---:|---|" + "---:|" * (len(old_labels) + len(NEW_RATE_KEYS) + len(AUX_RATE_KEYS)),
    ]
    for key, v in r["views"].items():
        for m, s in ((m, s) for m, s in v.items() if m != "n"):
            lines.append(f"| {VIEW_LABELS[key]} | {v['n']} | {m} | " + " | ".join(f"{pct(s['stored'][k])} / {pct(s['recomputed_old'][k])}" for k in OLD_RATE_KEYS)
                         + " | " + " | ".join(fmt_rate(s["new"], k) for k in (*NEW_RATE_KEYS, *AUX_RATE_KEYS)) + " |")
    lines += ["", *METRIC_NOTES, "", "## 재계산 불가 항목", ""]
    if r["not_recomputable"]:
        lines += ["| qid | 모델 | 저장된 오류 | 저장된 원응답 길이 | 이유 |", "|---|---|---|---:|---|",
                  *(f"| {e['qid']} | {e['model']} | {e['error']} | {e['raw_saved_characters']}자 | 재계산 불가: {e['reason']} |" for e in r["not_recomputable"])]
        lines += ["", "템플릿 오류 문항의 원문 대조 점수는 산식대로 0이다. 오류 원인(parser 메시지)은 위 이유로 다시 확인할 수 없다."]
    else:
        lines.append("- 없음")
    lines += ["", "## 문항별 점수", "", "| qid | Train 동일 지문 | 모델 | 상태 | 대리 지표 | 숫자 문자열 | quote_grounded | answer_value_recall |", "|---|---|---|---|---:|---:|---:|---:|"]
    for i in r["items"]:
        s = i["scores"]
        recall = "-" if s["answer_value_recall"] is None else f"{s['answer_value_recall']:.4f}"
        lines.append(f"| {i['qid']} | {'O' if i['train_context_overlap'] else 'X'} | {i['model']} | {i['status']} | {s['citation_hit']:.0f} | {s['entity_preservation']:.4f} | {s['quote_grounded']:.0f} | {recall} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qa.step5_rescore", description="Rescore a stored STEP 5 run (no model call, no search)")
    ap.add_argument("run_dir", type=Path, help="directory with report.json and retrievals.json")
    ap.add_argument("--context-window", type=int, required=True, help="the context window the run used (the smaller of Base and SFT)")
    ap.add_argument("--out", type=Path, help="write rescore.json/md here instead of into run_dir")
    args = ap.parse_args(argv)
    result = rescore(args.run_dir, args.context_window, out=args.out)
    print(json.dumps({"input": result["input"], "views": result["views"], "not_recomputable": len(result["not_recomputable"])}, ensure_ascii=False, indent=1))
    print(f"report: {(args.out or args.run_dir) / 'rescore.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
