"""evidence_links (docs/GLOSSARY.md): which citations back each refined_template line, computed by the gateway, never the model.

support(text, passage) is the share of the text's tokens (rag.tokenize, Hangul bigrams) that occur in the passage. A line
links to every excerpt whose support reaches the line threshold; an evidence_quote found verbatim in excerpts links only
to those. The same support, with its own threshold, decides whether a passage backs a suggested question. Both thresholds
are measured on Dev by qa.calibrate_links (qa/evidence_link.json), never hand-set.
"""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import rag

THRESHOLDS_FILE = Path(__file__).with_name("evidence_link.json")


@dataclass(frozen=True)
class Thresholds:
    line: float
    question: float


@lru_cache(maxsize=1)
def thresholds() -> Thresholds:
    data = json.loads(THRESHOLDS_FILE.read_text(encoding="utf-8"))
    return Thresholds(line=float(data["line"]), question=float(data["question"]))


def support(text: str, passage: str) -> float:
    tokens = set(rag.tokenize(text))
    return len(tokens & set(rag.tokenize(passage))) / len(tokens) if tokens else 0.0


def missing_terms(question: str, texts: list[str], name: str | None) -> list[str]:
    """Latin-script words of the question (HBM, LCD) that no text has, except the tokens of the entity name.

    Measured on the DQ-013 scope sample: name-swapped candidates rejected 30/100 (support alone 6/100), own questions lost
    3/91 (18/1,361 uncapped); no threshold."""
    words = sorted(set(re.findall(r"[a-z][a-z0-9]+", question.lower())) - (set(rag.tokenize(name)) if name else set()))
    have = {t for text in texts for t in rag.tokenize(text)}
    return [w for w in words if w not in have]


# Words a follow-up leans on, not what it asks about: pointers, question words and how to answer are grammar, not knowledge (ADR-015)
GRAMMAR = re.compile(r"^(?:그럼|그러면|그리고|그|이|저|그거|그건|이거|이건|거기|거긴|그곳|이곳|여기|좀|더|또|다시|자세히|자세하게|구체적|구체적으로|간단히|간단하게|정확히|정확하게)$|^(?:얼마|무엇|뭐|뭔|어떤|어떻|어떠|어디|언제|누구|왜|몇|알려|설명|말해|궁금|있나|있어|인가|되나|하나요|해줘|주세요)")
PARTICLE_TAIL = re.compile(r"(?:에서|으로|이나|까지|부터|은|는|이|가|을|를|에|의|로|과|와|도|만)$")


def core_words(question: str) -> list[str]:
    """What the question is about (T-213): its words without grammar words and trailing particles."""
    words = [w for w in re.findall(r"[가-힣]+|[a-z0-9]+", question.lower()) if not GRAMMAR.search(w)]
    return [stem if len(stem := PARTICLE_TAIL.sub("", w)) > 1 else w for w in words]


def word_share(question: str, passage: str) -> float:
    """The share of what a follow-up asks about that the passage says (T-213): whole core words, each counting by its length, so '한도' alone
    does not carry '예금자보호 한도'. A question with no core word ('그럼 얼마야?') leaves nothing to judge: 1.0."""
    words = core_words(question)
    weight = [max(len(w) - 1, 1) for w in words]
    return sum(n for w, n in zip(words, weight, strict=True) if w in passage.lower()) / sum(weight) if words else 1.0


def accepted[P](question: str, passages: list[P], name: str | None = None) -> list[P]:
    """The passages that are evidence for a follow-up's current question (contract v2.8.0): word_share reaches the question threshold, and no
    Latin-script term of the question is missing from all of them (T-109). Measured on Dev by qa.followup_eval (IMP-T-213-QUESTION)."""
    texts = [f"{p.title_or_file} {p.text}" for p in passages]
    if missing_terms(question, texts, name):
        return []
    return [p for p, text in zip(passages, texts, strict=True) if word_share(question, text) >= thresholds().question]


def _squash(text: str) -> str:
    return " ".join(text.split())


def linked(line: str, excerpts: list[str]) -> list[int]:
    """1-based numbers of the excerpts backing the line; [] means no backing found."""
    t = thresholds().line
    return [i for i, e in enumerate(excerpts, 1) if line.strip() and support(line, e) >= t]


def evidence_links(template: dict, excerpts: list[str]) -> dict:
    quote = _squash(template["evidence_quote"])
    verbatim = [i for i, e in enumerate(excerpts, 1) if quote and quote in _squash(e)]
    return {
        "answer_summary": linked(template["answer_summary"], excerpts),
        "action_steps": [linked(s, excerpts) for s in template["action_steps"]],
        "key_conditions": [linked(c, excerpts) for c in template["key_conditions"]],
        "evidence_quote": verbatim or linked(template["evidence_quote"], excerpts),
    }
