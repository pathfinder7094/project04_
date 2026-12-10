"""PII patterns for queries and traces. Digit lookarounds, not \\b: Hangul is a word character, so \\b misses '010-1234-5678로'
(H-T115-PII). Emails use ASCII character sets, so the Korean text around them ends the match.

scrub() is the gateway's second line behind the app's scrubPii (ADR-050): the same regexes, character for character (T-126),
checked by both sides against contracts/pii-scrub-cases.json. Unlike the app, a query with nothing removed is not reformatted.
Traces keep a [MASKED_*] placeholder for the person identifiers only (phone, RRN, email); account-like and long numbers stay
there, because passages and TMAP data carry such numbers as facts.
"""

import re
from dataclasses import dataclass, field

# [0-9], not \d: \d is ASCII on the JVM but Unicode in Python and Android's ICU. Full-width digits are folded to ASCII first
# (ascii_digits), so no pattern depends on the engine. These strings are the app's QueryRewriter.PII, character for character.
PERSON = {
    # the lookbehind starts a match only where a local-part run starts: linear on a long run without '@' (H-T208-PII-REGEX)
    "email_address": re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]+"),
    "phone_number": re.compile(r"(?<![0-9])(?:\+82[-. ]?0?|0)1[016789](?: ?[-.] ?| )?[0-9]{3,4}(?: ?[-.] ?| )?[0-9]{4}(?![0-9])"),
    "rrn": re.compile(r"(?<![0-9])[0-9]{6}[- ]?[1-8][0-9]{6}(?![0-9])"),
}
QUERY = {
    **PERSON,
    "account_number": re.compile(
        r"(?<![0-9])(?!(?:19|20)[0-9]{2}-(?:0?[1-9]|1[0-2])-(?:0?[1-9]|[12][0-9]|3[01])(?![-0-9]))[0-9]{2,6}(?:-[0-9]{2,6}){2,}(?![0-9])"),
    "long_number": re.compile(r"(?<![0-9])[0-9]{10,}(?![0-9])"),
}
FULL_WIDTH = str.maketrans("０１２３４５６７８９", "0123456789")
TRACE_MASKS = {"email_address": "[MASKED_EMAIL]", "phone_number": "[MASKED_PHONE]", "rrn": "[MASKED_RRN]"}


@dataclass(frozen=True)
class Scrubbed:
    text: str
    removed: dict[str, int] = field(default_factory=dict)  # kind -> count, never the values; kinds avoid tracing.PII_KEYS


def ascii_digits(text: str) -> str:
    """One character for one, so a match in the folded text is the same span in the original."""
    return text.translate(FULL_WIDTH)


def scrub(text: str) -> Scrubbed:
    """Like the app: full-width digits come out folded to ASCII, PII is removed and spaces tidied when anything was."""
    text = ascii_digits(text)
    removed: dict[str, int] = {}
    for kind, pattern in QUERY.items():
        text, n = pattern.subn("", text)
        if n:
            removed[kind] = n
    if removed:
        text = re.sub(r"\s+", " ", re.sub(r"\s+([,.?!])", r"\1", text)).strip()
    return Scrubbed(text, removed)


SHORT = {"email_address": "email", "phone_number": "phone", "rrn": "rrn", "account_number": "account", "long_number": "digits"}  # app scrubPii names (H-T157-KEYS2)


def marked(text: str) -> str:
    """The query as received, every span scrub() removes shown as [MASKED_<KIND>] (T-156 gw.query_normalize input), never the value."""
    text = ascii_digits(text)
    for kind, pattern in QUERY.items():
        text = pattern.sub(f"[MASKED_{SHORT[kind].upper()}]", text)
    return text


def mask(text: str) -> str:
    """Trace text keeps its own digits; only the matched spans become placeholders."""
    for kind, placeholder in TRACE_MASKS.items():
        for match in reversed(list(PERSON[kind].finditer(ascii_digits(text)))):
            text = text[:match.start()] + placeholder + text[match.end():]
    return text
