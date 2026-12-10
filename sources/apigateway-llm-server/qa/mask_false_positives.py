"""T-156: how often each trace mask, and each masking candidate, fires on public Dev text the trace carries.

Passages (rag_chunks.jsonl rows with split "dev") reach span payloads (search text_head, prompt messages, Langfuse);
Dev questions stand for what users ask. Both come from public datasets with no personal data, so every hit is a false
positive: text a mask would destroy. The kind of each numeric hit (amount, date, disclosure number...) shows what.

    uv run python -m qa.mask_false_positives --rag-data-dir ../dataset-extract/output --sft-dev ../dataset-extract/output/qwen3_sft_dev.jsonl \
        --out evaluation/dev/t156-20261207/mask_fp.json
"""

import argparse
import ast
import json
import os
import re
from collections import Counter
from pathlib import Path

import pii
from tracing import INFRA_MASKS

PATTERNS = {
    **{f"trace.{kind}": pattern for kind, pattern in pii.PERSON.items()},  # masked in traces today
    "trace.internal_url": INFRA_MASKS[0][0],
    "trace.ip": INFRA_MASKS[1][0],
    "trace.home_path": INFRA_MASKS[2][0],
    "candidate.account_number": pii.QUERY["account_number"],  # removed from queries, not masked in traces
    "candidate.long_number": pii.QUERY["long_number"],
}
DATE = re.compile(r"(?:19|20)[0-9]{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])")


def kind_of(text: str, start: int, end: int) -> str:
    digits = re.sub(r"[^0-9]", "", text[start:end])
    before, after = text[max(0, start - 12) : start], text[end : end + 3]
    if re.match(r"\s?(?:원|천|만|억|조|달러|주|%|명|개|건|톤|백만)", after):
        return "amount_or_count"
    if len(digits) == 14 and DATE.fullmatch(digits[:8]):
        return "disclosure_number"  # DART rcept_no: yyyymmdd + 6
    if len(digits) == 8 and DATE.fullmatch(digits):
        return "date"
    if re.search(r"(?:법인|사업자)\s*(?:등록)?\s*번호", before):
        return "registration_number"
    if re.search(r"(?:전화|팩스|tel|fax|☎)", before, re.I) or (digits.startswith("0") and 9 <= len(digits) <= 11):
        return "phone_like"  # office landlines (042-481-2138) in statute headers, 070 lines in notices
    if "계좌" in before:
        return "account_mention"
    return "other"


def measure(texts: list[str]) -> dict:
    out = {}
    for name, pattern in PATTERNS.items():
        hit, kinds, examples = 0, Counter(), []
        for raw in texts:
            text = pii.ascii_digits(raw)
            found = list(pattern.finditer(text))
            hit += bool(found)
            for m in found:
                kinds[kind_of(text, m.start(), m.end())] += 1
                if len(examples) < 5:
                    examples.append(text[max(0, m.start() - 30) : m.end() + 30].replace("\n", " "))
        out[name] = {"texts_hit": hit, "rate": round(hit / len(texts), 4) if texts else 0.0, "matches": sum(kinds.values()), "kinds": dict(kinds.most_common()),
                     "examples": examples}
    return out


def dev_questions(path: Path) -> list[str]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(r["input"] if isinstance(r["input"], dict) else ast.literal_eval(r["input"]))["question"] for r in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rag-data-dir", type=Path, default=Path(os.getenv("RAG_DATA_DIR", "../dataset-extract/output")))
    parser.add_argument("--sft-dev", type=Path, default=Path("../dataset-extract/output/qwen3_sft_dev.jsonl"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    chunks = [json.loads(line) for line in (args.rag_data_dir / "rag_chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    passages = [c["text"] for c in chunks if c.get("split") == "dev"]
    questions = dev_questions(args.sft_dev)
    result = {"inputs": {"dev_passages": len(passages), "dev_questions": len(questions)},
              "dev_passages": measure(passages), "dev_questions": measure(questions)}
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    for corpus in ("dev_passages", "dev_questions"):
        for name, r in result[corpus].items():
            print(f"{corpus:14} {name:26} texts {r['texts_hit']:5} ({r['rate']:.2%}) matches {r['matches']:5} {r['kinds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
