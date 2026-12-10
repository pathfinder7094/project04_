"""T-101: what is left of a JSON answer the central LLM stopped writing at its max_tokens cap (finish_reason length).

Values the model closed are kept as written. The value it was writing when the cap hit keeps only its whole sentences (or whole lines), or is
left out when it has none: nothing is added to finish it (ADR-015). Only the top-level object's fields are reported.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any

# a sentence ends at . ! ? or 。 (with closing quotes or brackets after it) unless it is a decimal point: the mark follows a
# non-digit, or whitespace follows it
SENTENCE_END = re.compile(r"(?:(?<=\D)[.!?。]|[.!?。](?=\s))[\"'”’)\]」』]*")
PARTIAL_ESCAPE = re.compile(r"\\(?:u[0-9a-fA-F]{0,3})?$")
LITERAL = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null")


@dataclass
class PartialList:
    items: list
    last: Any = None  # the item being written when the text ended (None: ended between items)


@dataclass
class PartialObject:
    entries: dict
    key: str | None = None  # the key whose value was being written
    value: Any = None
    done: list = field(default_factory=list)


class Ended(Exception):
    def __init__(self, partial: Any) -> None:
        self.partial = partial


def whole_sentences(text: str) -> str | None:
    """Up to the last sentence end, or the last line break (a quoted passage's lines often end without a period)."""
    ends = [m.end() for m in SENTENCE_END.finditer(text)] + [i for i, c in enumerate(text) if c == "\n"]
    kept = text[: max(ends)].strip() if ends else ""
    return kept or None


class _Reader:
    def __init__(self, text: str, at: int) -> None:
        self.text, self.at = text, at

    def skip(self) -> None:
        while self.at < len(self.text) and self.text[self.at] in " \t\r\n":
            self.at += 1

    def peek(self) -> str:
        self.skip()
        if self.at >= len(self.text):
            raise Ended(None)
        return self.text[self.at]

    def value(self) -> Any:
        c = self.peek()
        if c == "{":
            return self.object()
        if c == "[":
            return self.array()
        if c == '"':
            return self.string()
        m = LITERAL.match(self.text, self.at)
        if not m or m.end() == len(self.text):  # a literal at the very end may still be growing
            raise Ended(None) if not m or m.end() == len(self.text) else ValueError("not JSON")
        self.at = m.end()
        return json.loads(m.group(0))

    def string(self) -> str:
        i = self.at + 1
        while i < len(self.text):
            if self.text[i] == "\\":
                i += 2
                continue
            if self.text[i] == '"':
                value = json.loads(self.text[self.at : i + 1], strict=False)
                self.at = i + 1
                return value
            i += 1
        raw = PARTIAL_ESCAPE.sub("", self.text[self.at + 1 :])
        raise Ended(json.loads(f'"{raw}"', strict=False))

    def array(self) -> list:
        self.at += 1
        items: list = []
        while True:
            try:
                if self.peek() == "]":
                    self.at += 1
                    return items
                items.append(self.value())
                if self.peek() == ",":
                    self.at += 1
            except Ended as ended:
                raise Ended(PartialList(items, ended.partial)) from None

    def object(self) -> dict:
        self.at += 1
        entries: dict = {}
        while True:
            key = None
            try:
                if self.peek() == "}":
                    self.at += 1
                    return entries
                key = self.string()
                if self.peek() != ":":
                    raise ValueError("not JSON")
                self.at += 1
                entries[key] = self.value()
                key = None
                if self.peek() == ",":
                    self.at += 1
            except Ended as ended:
                raise Ended(PartialObject(entries, key, ended.partial)) from None


def salvage(text: str) -> tuple[dict, list[dict]]:
    """(fields whole enough to keep, what was cut). A complete object comes back as parsed with no cuts."""
    start = text.find("{")
    if start < 0:
        return {}, []
    try:
        whole = _Reader(text, start).object()
        return whole, []
    except Ended as ended:
        part = ended.partial
    except ValueError:
        return {}, []
    data, cuts = dict(part.entries), []
    if part.key is None or part.value is None:
        return data, cuts
    if isinstance(part.value, str):
        kept = whole_sentences(part.value)
        if kept:
            data[part.key] = kept
        cuts.append({"field": part.key, "action": "cut_to_sentence" if kept else "dropped"})
    elif isinstance(part.value, PartialList):
        items, last = list(part.value.items), part.value.last
        kept = whole_sentences(last) if isinstance(last, str) else None
        data[part.key] = items + [kept] if kept else items
        if last is not None:
            cuts.append({"field": part.key, "action": "cut_item_to_sentence" if kept else "dropped_item"})
    else:
        cuts.append({"field": part.key, "action": "dropped"})
    return data, cuts
