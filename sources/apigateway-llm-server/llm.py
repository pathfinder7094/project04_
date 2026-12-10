"""Central LLM fallback: Ollama briefing from the request context only, forced into <=70-char spoken Korean (ADR-015).

When the model fails the briefing is a sentence quoted from that context (context_extract); with no context there is
nothing to brief, so the model is not called and a notice without facts is returned (unavailable). No topic rules.
"""

import re
import time

import httpx

from schemas import FallbackRequest

MAX_CHARS = 70
OLLAMA_TIMEOUT_S = 30.0
_NOT_SPOKEN = re.compile(r"[^0-9A-Za-z가-힣\s.,?!]")
_NOT_WORD = re.compile(r"[^0-9A-Za-z가-힣]")

UNAVAILABLE = "관련 정보를 찾지 못했습니다. 화면 안내를 확인해 주세요."


def to_spoken(text: str, max_len: int = MAX_CHARS) -> str:
    """Strip markdown/special chars and cut to max_len, preferring a sentence end, then a word boundary."""
    cleaned = re.sub(r"\s+", " ", _NOT_SPOKEN.sub(" ", text)).strip()
    if len(cleaned) <= max_len:
        return cleaned
    sentence_ends = [i for i in range(20, max_len) if cleaned[i] in ".?!" and cleaned[i + 1] == " "]
    if sentence_ends:
        return cleaned[: sentence_ends[-1] + 1]
    cut = cleaned[:max_len]
    space = cut.rfind(" ")
    return (cut[:space] if space >= 35 else cut).rstrip(" ,")


def _norm(text: str) -> str:
    return _NOT_WORD.sub("", text)


def is_repeat(text: str, delivered: list[str]) -> bool:
    t = _norm(text)
    return any(d and (t == d or t in d or d in t) for d in map(_norm, delivered))


def context_extract(req: FallbackRequest) -> str | None:
    """The first context sentence not already delivered, cut to spoken length; None when every one was delivered."""
    return next((to_spoken(c) for c in req.context if c.strip() and not is_repeat(to_spoken(c), req.delivered_summaries)), None)


INSTRUCTIONS = {
    "10min": "목적지 도착 10분 전입니다. 공식 원문에서 가장 필요한 배경 정보나 방문 요점을 요약하세요.",
    "3min": "목적지 도착 3분 전입니다. 이미 전달한 브리핑 내용은 절대 반복하지 말고 도착 직후 챙길 남은 행동만 안내하세요.",
    "event": "차량 이동 이벤트가 발생했습니다. 공식 원문을 반영해 지금 가장 유용한 안내를 하세요.",
}


def build_prompt(req: FallbackRequest) -> str:
    instruction = INSTRUCTIONS.get(req.phase) or f"운전자의 음성 질문 '{req.voice_query or '목적지 핵심 안내'}'에 공식 원문에 근거해 답하세요."
    context = "\n".join(f"- {c}" for c in req.context)
    delivered = "\n".join(f"- {s}" for s in dict.fromkeys(req.delivered_summaries)) or "없음"
    return (
        "당신은 차량 내 AI 내비게이션 음성 비서입니다.\n"
        f"[공식 원문 조각]:\n{context}\n"
        f"[이미 전달한 브리핑]:\n{delivered}\n\n"
        f"[지시사항]: {instruction}\n"
        "제약: 마크다운과 특수기호를 쓰지 말고, 공백 포함 70자 이내 한국어 구어체 한두 문장만 출력하세요."
    )


async def brief(client: httpx.AsyncClient, req: FallbackRequest, ollama_url: str, ollama_model: str) -> tuple[dict, dict]:
    """Returns (response body, processing trace: prompt, raw model output and each post-processing step)."""
    if not any(c.strip() for c in req.context):
        result = {"briefing": UNAVAILABLE, "char_count": len(UNAVAILABLE), "source": "unavailable", "model": "none", "fallback_reason": "empty context",
                  "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
        return result, {"prompt": None, "raw_output": None, "steps": [{"step": "no_context", "ok": False}]}
    prompt = build_prompt(req)
    payload = {
        "model": ollama_model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.3, "num_predict": 128},
    }
    steps: list[dict] = []
    raw: str | None = None
    t0 = time.perf_counter()
    try:
        resp = await client.post(ollama_url, json=payload, timeout=OLLAMA_TIMEOUT_S)
        resp.raise_for_status()
        data = resp.json()
        raw = data.get("response", "")
        usage = {"prompt_tokens": data.get("prompt_eval_count", 0), "completion_tokens": data.get("eval_count", 0)}
        steps.append({"step": "ollama_generate", "ok": True, "model": ollama_model, "latency_ms": round((time.perf_counter() - t0) * 1000, 2), **usage})
        text = to_spoken(raw)
        steps.append({"step": "tts_sanitize", "chars_in": len(raw), "chars_out": len(text), "symbols_removed": len(_NOT_SPOKEN.findall(raw))})
        if not text:
            raise ValueError("empty LLM response")
        if req.phase == "3min":
            repeat = is_repeat(text, req.delivered_summaries)
            steps.append({"step": "repeat_check", "repeat": repeat, "delivered": len(req.delivered_summaries)})
            if repeat:
                raise ValueError("LLM repeated a delivered summary")
        source, reason = "ollama", None
    except (httpx.HTTPError, ValueError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        if raw is None:
            steps.append({"step": "ollama_generate", "ok": False, "model": ollama_model, "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "error": reason})
        extract = context_extract(req)
        text, source = (extract, "context_extract") if extract else (UNAVAILABLE, "unavailable")
        steps.append({"step": source, "reason": reason})
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
    result = {"briefing": text, "char_count": len(text), "source": source, "model": ollama_model if source == "ollama" else "none", "fallback_reason": reason, "usage": usage}
    return result, {"prompt": prompt, "raw_output": raw, "steps": steps}
