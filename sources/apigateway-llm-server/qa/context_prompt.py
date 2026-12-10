"""Context Engineering (token budget, output reserve, fixed passage order, length cap) and the LangChain QA prompt."""

import functools
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from langchain_core.prompts import ChatPromptTemplate

TokenCounter = Callable[[str], int]
MessagesCounter = Callable[[list[dict[str, str]]], int]
# T-167: the tokenizer the central LLM uses (the revision T-089A's 2048 set was fitted with); the prompt as Qwen3's chat template
# renders it with enable_thinking false. Checked equal to transformers' apply_chat_template on all 100 STEP 5 prompts.
QWEN3_TOKENIZER = ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18")
ASSISTANT_OPEN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def estimate_tokens(text: str) -> int:
    # shortcut: UTF-8 bytes/3 over-counts English and matches ~1 token per Hangul char; swap in the Qwen3 tokenizer once the endpoint ships.
    return math.ceil(len(text.encode("utf-8")) / 3)


@functools.cache
def qwen3_tokenizer():
    """tokenizer.json of QWEN3_TOKENIZER from the Hugging Face cache (downloaded once). Raises when neither is reachable."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    repo, revision = QWEN3_TOKENIZER
    return Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=revision))


def qwen3_prompt_tokens(messages: list[dict[str, str]]) -> int:
    """Real input tokens of a chat request to the central LLM, its generation prompt included."""
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + ASSISTANT_OPEN
    return len(qwen3_tokenizer().encode(text, add_special_tokens=False).ids)


@dataclass(frozen=True)
class Passage:
    """One rag_chunk (docs/GLOSSARY.md) as retrieved; truncated marks a passage cut to the per-passage cap."""

    doc_id: str
    dataset_source: str
    domain_tag: str
    title_or_file: str
    page_or_row: str
    text: str
    truncated: bool = False


@dataclass(frozen=True)
class Budget:
    context_window: int = 8192
    max_output_tokens: int = 1024
    max_passage_tokens: int = 512


@dataclass(frozen=True)
class BuiltPrompt:
    messages: list[dict[str, str]]
    passages: list[Passage]
    dropped: list[str]
    prompt_tokens: int


class ContextBudgetError(ValueError):
    pass


TUTOR = "당신은 금융·법률·공시 문서 QA 튜터입니다. "
GROUNDED = "[근거 지문]에 있는 내용만 사용해 답하세요. "
FORMAT = "반드시 아래 형식의 JSON 객체 하나만 출력하세요:\n"
FIELDS = '"answer_summary": "...", "action_steps": ["..."], "key_conditions": ["..."], "evidence_quote": "지문 원문 그대로 인용"'
# STEP 5 and the SFT format share RULES byte for byte, model-written citations included (the gateway never reads them)
RULES = (
    GROUNDED + "근거가 없으면 answer_summary에 근거 부족이라고 쓰고 citations는 빈 배열로 두세요.\n" + FORMAT
    + "{{" + FIELDS + ', "citations": [{{"doc_id": "...", "title_or_file": "...", "page_or_row": "...", "dataset_source": "..."}}]}}'
)
# T-097: without citations, which were 41% of a category answer's output tokens and pushed it past the LAN host's 180 s timeout
LIVE_RULES = GROUNDED + "근거가 없으면 answer_summary에 근거 부족이라고 쓰세요.\n" + FORMAT + "{{" + FIELDS + "}}"
SYSTEM = TUTOR + RULES
HUMAN = "[근거 지문]\n{context}\n\n[질문]\n{question}"
QA_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
# T-088: a category-scoped /qa (place index match rule category); fill category_label with .partial()
CATEGORY_QA_PROMPT = ChatPromptTemplate.from_messages([("system", TUTOR + (
    "[근거 지문]은 '{category_label}' 업종의 일반 지문이며 사용자가 가는 특정 장소에 대한 내용이 아닙니다. "
    "지문 내용을 특정 지점이나 장소의 사실처럼 쓰지 말고('이 지점', '이곳' 같은 표현 금지), '{category_label}'을(를) 이용할 때 알아 둘 내용으로 답하세요. "
    "지문이 특정 기관의 사례이면 그 기관의 사례라고 밝히세요. "
    "지문에 기간·대상·조건 한정(특정 기간에만, 특정 대상만 등)이 있으면 그 한정을 빼고 일반화하지 말고 answer_summary 첫 문장과 key_conditions에 그 한정을 그대로 쓰세요. ") + LIVE_RULES), ("human", HUMAN)])
ROLES = {"system": "system", "human": "user"}
DEFAULT_BUDGET = Budget()


def _render(question: str, passages: list[Passage], prompt: ChatPromptTemplate = QA_PROMPT) -> list[dict[str, str]]:
    context = "\n\n".join(
        f"[{i}] doc_id={p.doc_id} | {p.title_or_file} | {p.page_or_row} | {p.dataset_source}\n{p.text}" for i, p in enumerate(passages, 1)
    ) or "(검색된 지문 없음)"
    return [{"role": ROLES[m.type], "content": m.content} for m in prompt.format_messages(context=context, question=question)]


def _prefix(text: str, cap: int, count: TokenCounter = estimate_tokens) -> str:
    """The longest prefix within cap."""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if count(text[:mid]) <= cap else (lo, mid - 1)
    return text[:lo]


def _cap(p: Passage, cap: int, count: TokenCounter) -> Passage:
    return p if count(p.text) <= cap else replace(p, text=_prefix(p.text, cap, count), truncated=True)


def build_prompt(question: str, passages: list[Passage], budget: Budget = DEFAULT_BUDGET, count_tokens: TokenCounter = estimate_tokens,
                 prompt: ChatPromptTemplate = QA_PROMPT, count_messages: MessagesCounter | None = None) -> BuiltPrompt:
    """Keeps passages in retriever order; once one no longer fits, it and every later one are dropped (never reordered).

    prompt is any template with {context} and {question} (the QA prompt by default, the destination prompt for prefetch).
    count_tokens cuts each passage to max_passage_tokens; count_messages, when given, sizes the whole request for the fit
    (the live paths: qwen3_prompt_tokens), else the sum of count_tokens over the messages."""
    limit = budget.context_window - budget.max_output_tokens

    def size(messages: list[dict[str, str]]) -> int:
        return count_messages(messages) if count_messages else sum(count_tokens(m["content"]) for m in messages)

    if size(_render(question, [], prompt)) > limit:
        raise ContextBudgetError(f"질문만으로 입력 예산 {limit} 토큰을 넘습니다.")
    capped = [_cap(p, budget.max_passage_tokens, count_tokens) for p in passages]
    kept: list[Passage] = []
    for p in capped:
        if size(_render(question, [*kept, p], prompt)) > limit:
            break
        kept.append(p)
    messages = _render(question, kept, prompt)
    return BuiltPrompt(messages=messages, passages=kept, dropped=[p.doc_id for p in capped[len(kept):]], prompt_tokens=size(messages))


# --- fill-question passage rule (T-186, ADR-078): step5-gold-dev-v2 and training passages (T-184) cut passages this way ----------

def question_window(text: str, question: str, cap: int) -> str:
    """A passage within cap estimated tokens: whole when it fits, else of the windows starting at a line start the one holding the
    most distinct question terms (rag.tokenize), the earliest on ties, so a passage sharing nothing keeps the head cut."""
    import rag  # rag imports this module for Passage

    if estimate_tokens(text) <= cap:
        return text
    terms = set(rag.tokenize(question))
    best, best_score = _prefix(text, cap), -1
    for start in [0, *(m.end() for m in re.finditer(r"\n", text))]:
        cut = _prefix(text[start:], cap)
        if (score := len(terms & set(rag.tokenize(cut)))) > best_score:
            best, best_score = cut, score
    return best


def _windowed(question: str, passages: list[Passage], budget: Budget, cap: int, count_messages: MessagesCounter) -> BuiltPrompt:
    cut = [replace(p, text=w, truncated=p.truncated or w != p.text) for p in passages for w in [question_window(p.text, question, cap)]]
    return build_prompt(question, cut, replace(budget, max_passage_tokens=cap), estimate_tokens, count_messages=count_messages)


def fill_question_prompt(question: str, passages: list[Passage], budget: Budget, count_messages: MessagesCounter = qwen3_prompt_tokens) -> BuiltPrompt:
    """The prompt under one cap for all passages, the largest (at least budget.max_passage_tokens) that keeps every retrieved passage
    within the input budget as count_messages counts it: a short passage stays whole and leaves its share to the longer ones. Each
    passage longer than the cap is cut by question_window. Retriever order kept; when even the minimum cap does not keep them all,
    later passages are dropped as build_prompt always does."""
    lo, hi = budget.max_passage_tokens, budget.context_window
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if len(_windowed(question, passages, budget, mid, count_messages).passages) == len(passages) else (lo, mid - 1)
    return _windowed(question, passages, budget, lo, count_messages)
