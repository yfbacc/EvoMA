"""Attribute retriever gate/payload credit only to scalar JSON value tokens."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .contracts import CATEGORIES, LAYERS, parse_fixed_slots


class JsonSpanError(ValueError):
    pass


@dataclass(frozen=True)
class RetrieverTokenCredit:
    masks: dict[str, dict[str, tuple[int, ...]]]
    token_count: int

    def mask(self, category: str, layer: str) -> tuple[bool, ...]:
        selected = set(self.masks[category][layer])
        return tuple(index in selected for index in range(self.token_count))


def _skip_ws(text: str, position: int) -> int:
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def _value_end(text: str, position: int) -> int:
    decoder = json.JSONDecoder()
    _, length = decoder.raw_decode(text[position:])
    return position + length


def _string_value_span(text: str, key: str, start: int, stop: int) -> tuple[int, int]:
    marker = json.dumps(key) + ":"
    key_pos = text.find(marker, start, stop)
    if key_pos >= 0:
        colon = key_pos + len(json.dumps(key))
    else:
        # Pretty JSON may contain whitespace before the colon.
        key_pos = text.find(json.dumps(key), start, stop)
        if key_pos < 0:
            raise JsonSpanError(f"missing key {key!r}")
        colon = text.find(":", key_pos + len(json.dumps(key)), stop)
    if colon < 0:
        raise JsonSpanError(f"missing colon for {key!r}")
    begin = _skip_ws(text, colon + 1)
    end = _value_end(text, begin)
    # Credit the scalar value itself, including JSON quotes for a string.
    return begin, end


def _token_offsets(tokenizer: Any, text: str, response_ids: list[int]) -> list[tuple[int, int]]:
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    ids = list(encoded["input_ids"])
    offsets = [tuple(map(int, item)) for item in encoded["offset_mapping"]]
    generated_ids = list(response_ids)
    if ids == generated_ids:
        return offsets

    # ``generate`` retains terminal special tokens (normally EOS), whereas
    # TransformersSegmentActor decodes with ``skip_special_tokens=True``.
    # Permit only that exact, auditable suffix. It receives no policy credit,
    # but remains part of the original completion for full-completion KL.
    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
    suffix = generated_ids[len(ids):]
    if generated_ids[:len(ids)] == ids and suffix and all(
        token_id in special_ids for token_id in suffix
    ):
        return offsets + [(len(text), len(text)) for _ in suffix]
    raise JsonSpanError("response ids do not reproduce decoded response text")


def _token_indices(offsets: list[tuple[int, int]], span: tuple[int, int]) -> tuple[int, ...]:
    begin, end = span
    indices = tuple(
        index
        for index, (left, right) in enumerate(offsets)
        if right > begin and left < end
    )
    if not indices:
        raise JsonSpanError(f"no token overlaps character span {span}")
    return indices


def build_retriever_token_credit(
    *, text: str, response_ids: list[int], tokenizer: Any
) -> RetrieverTokenCredit:
    parsed = parse_fixed_slots(text)
    if not parsed.valid:
        raise JsonSpanError(parsed.error)
    offsets = _token_offsets(tokenizer, text, response_ids)
    masks = {
        category: {layer: [] for layer in LAYERS} for category in CATEGORIES
    }
    category_positions = [text.find(json.dumps(category)) for category in CATEGORIES]
    if any(position < 0 for position in category_positions):
        raise JsonSpanError("cannot locate ordered category keys")
    category_positions.append(len(text))
    for category_index, category in enumerate(CATEGORIES):
        begin = category_positions[category_index]
        end = category_positions[category_index + 1]
        decision_span = _string_value_span(text, "decision", begin, end)
        masks[category]["gate"].extend(_token_indices(offsets, decision_span))
        cursor = begin
        for selection in parsed.slots[category]["selections"]:
            for key in ("idx", "state_idx"):
                key_position = text.find(json.dumps(key), cursor, end)
                if key_position < 0:
                    raise JsonSpanError(f"{category}: cannot locate {key}")
                span = _string_value_span(text, key, key_position, end)
                masks[category]["payload"].extend(_token_indices(offsets, span))
                cursor = span[1]
    return RetrieverTokenCredit(
        masks={
            category: {
                layer: tuple(dict.fromkeys(masks[category][layer]))
                for layer in LAYERS
            }
            for category in CATEGORIES
        },
        token_count=len(response_ids),
    )
