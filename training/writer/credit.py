"""Token attribution for fixed-slot writer completions.

The policy objective is deliberately restricted to JSON *values*: each
category decision value is a gate span and scalar leaves below that category's
``writes`` array are payload spans.  Keys, braces, commas, whitespace, and
terminal special tokens receive KL only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .contracts import JUDGED_CATEGORIES


LAYERS = ("gate", "payload")


class JsonSpanError(ValueError):
    """The response cannot be mapped losslessly to fixed-slot value spans."""


@dataclass(frozen=True)
class FixedSlotTokenCredit:
    parsed: dict[str, Any]
    character_spans: dict[str, tuple[tuple[int, int], ...]]
    token_masks: dict[str, dict[str, tuple[bool, ...]]]
    mapped_token_count: int
    wrapper_token_count: int

    def mask(self, category: str, layer: str) -> tuple[bool, ...]:
        return self.token_masks[category][layer]


class _JsonSpanParser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.length = len(text)
        self.leaves: dict[tuple[Any, ...], tuple[int, int]] = {}

    def _ws(self, position: int) -> int:
        while position < self.length and self.text[position].isspace():
            position += 1
        return position

    def _string(self, position: int) -> tuple[str, int, int]:
        if position >= self.length or self.text[position] != '"':
            raise JsonSpanError(f"expected JSON string at character {position}")
        end = position + 1
        escaped = False
        while end < self.length:
            char = self.text[end]
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                end += 1
                token = self.text[position:end]
                try:
                    return str(json.loads(token)), position, end
                except json.JSONDecodeError as exc:
                    raise JsonSpanError(str(exc)) from exc
            end += 1
        raise JsonSpanError("unterminated JSON string")

    def _scalar(self, position: int, path: tuple[Any, ...]) -> tuple[Any, int]:
        start = position
        if self.text[position] == '"':
            value, _, end = self._string(position)
        else:
            end = position
            while end < self.length and self.text[end] not in ",]} \t\r\n":
                end += 1
            token = self.text[start:end]
            if not token:
                raise JsonSpanError(f"empty JSON scalar at character {start}")
            try:
                value = json.loads(token)
            except json.JSONDecodeError as exc:
                raise JsonSpanError(str(exc)) from exc
            if isinstance(value, (dict, list)):
                raise JsonSpanError(f"unexpected compound scalar at character {start}")
        self.leaves[path] = (start, end)
        return value, end

    def _value(self, position: int, path: tuple[Any, ...]) -> tuple[Any, int]:
        position = self._ws(position)
        if position >= self.length:
            raise JsonSpanError("unexpected end of JSON")
        if self.text[position] == "{":
            return self._object(position, path)
        if self.text[position] == "[":
            return self._array(position, path)
        return self._scalar(position, path)

    def _object(self, position: int, path: tuple[Any, ...]) -> tuple[dict[str, Any], int]:
        value: dict[str, Any] = {}
        position = self._ws(position + 1)
        if position < self.length and self.text[position] == "}":
            return value, position + 1
        while True:
            key, _, position = self._string(position)
            if key in value:
                raise JsonSpanError(f"duplicate JSON key at {path + (key,)!r}")
            position = self._ws(position)
            if position >= self.length or self.text[position] != ":":
                raise JsonSpanError(f"expected ':' after {path + (key,)!r}")
            item, position = self._value(position + 1, path + (key,))
            value[key] = item
            position = self._ws(position)
            if position >= self.length:
                raise JsonSpanError("unterminated JSON object")
            if self.text[position] == "}":
                return value, position + 1
            if self.text[position] != ",":
                raise JsonSpanError(f"expected ',' at character {position}")
            position = self._ws(position + 1)

    def _array(self, position: int, path: tuple[Any, ...]) -> tuple[list[Any], int]:
        value: list[Any] = []
        position = self._ws(position + 1)
        if position < self.length and self.text[position] == "]":
            return value, position + 1
        while True:
            item, position = self._value(position, path + (len(value),))
            value.append(item)
            position = self._ws(position)
            if position >= self.length:
                raise JsonSpanError("unterminated JSON array")
            if self.text[position] == "]":
                return value, position + 1
            if self.text[position] != ",":
                raise JsonSpanError(f"expected ',' at character {position}")
            position = self._ws(position + 1)

    def parse(self) -> tuple[dict[str, Any], dict[tuple[Any, ...], tuple[int, int]]]:
        value, end = self._value(0, ())
        if self._ws(end) != self.length:
            raise JsonSpanError(f"trailing content at character {self._ws(end)}")
        if not isinstance(value, dict):
            raise JsonSpanError("fixed-slot response must be a JSON object")
        return value, self.leaves


def fixed_slot_character_spans(
    text: str,
) -> tuple[dict[str, Any], dict[str, dict[str, tuple[tuple[int, int], ...]]]]:
    """Return exact character spans for the six category/layer units."""

    parsed, leaves = _JsonSpanParser(text).parse()
    spans: dict[str, dict[str, tuple[tuple[int, int], ...]]] = {}
    for category in JUDGED_CATEGORIES:
        gate_path = (category, "decision")
        if gate_path not in leaves:
            raise JsonSpanError(f"missing scalar {category}.decision")
        payload = tuple(
            span
            for path, span in leaves.items()
            if len(path) >= 4 and path[:2] == (category, "writes")
        )
        spans[category] = {"gate": (leaves[gate_path],), "payload": payload}
    return parsed, spans


def _token_offsets(
    *, text: str, response_ids: Sequence[int], tokenizer: Any,
) -> tuple[list[tuple[int, int]], int]:
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    ids = list(encoded["input_ids"])
    offsets = [tuple(map(int, item)) for item in encoded["offset_mapping"]]
    response = list(map(int, response_ids))
    if response[:len(ids)] != ids:
        raise JsonSpanError(
            "decoded writer text does not losslessly re-encode to generated token ids"
        )
    trailing = response[len(ids):]
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    if any(token_id not in special_ids for token_id in trailing):
        raise JsonSpanError("generated ids contain non-special tokens after decoded JSON")
    offsets.extend([(0, 0)] * len(trailing))
    if len(offsets) != len(response):
        raise JsonSpanError("token offset and generated-id lengths differ")
    return offsets, len(ids)


def _overlap(offset: tuple[int, int], spans: Iterable[tuple[int, int]]) -> bool:
    start, end = offset
    return end > start and any(start < span_end and end > span_start for span_start, span_end in spans)


def build_fixed_slot_token_credit(
    *, text: str, response_ids: Sequence[int], tokenizer: Any,
) -> FixedSlotTokenCredit:
    """Map fixed-slot semantic values onto generated token positions.

    Mapping is fail-closed: any JSON ambiguity or tokenizer round-trip mismatch
    prevents policy credit for the trajectory instead of silently assigning a
    category reward to the wrong tokens.
    """

    parsed, char_spans = fixed_slot_character_spans(text)
    offsets, mapped = _token_offsets(
        text=text, response_ids=response_ids, tokenizer=tokenizer
    )
    masks: dict[str, dict[str, tuple[bool, ...]]] = {}
    owners: list[tuple[str, str] | None] = [None] * len(offsets)
    for category in JUDGED_CATEGORIES:
        masks[category] = {}
        for layer in LAYERS:
            mask = tuple(_overlap(offset, char_spans[category][layer]) for offset in offsets)
            for index, selected in enumerate(mask):
                if not selected:
                    continue
                if owners[index] is not None and owners[index] != (category, layer):
                    raise JsonSpanError(
                        f"token {index} overlaps {owners[index]} and {(category, layer)}"
                    )
                owners[index] = (category, layer)
            masks[category][layer] = mask
        if not any(masks[category]["gate"]):
            raise JsonSpanError(f"{category} gate maps to no generated token")
    return FixedSlotTokenCredit(
        parsed=parsed,
        character_spans={
            f"{category}.{layer}": char_spans[category][layer]
            for category in JUDGED_CATEGORIES for layer in LAYERS
        },
        token_masks=masks,
        mapped_token_count=mapped,
        wrapper_token_count=sum(owner is None for owner in owners),
    )
