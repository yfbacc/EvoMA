"""Video prompt compilation for the EvoMA generation pipeline."""

import hashlib
import json
import logging
import os
import re
from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
)

from production_quality.prompts import (
    COMPILE_RULES,
    compiler_prompt,
)

from utils.image import image_path_to_b64


class QualityFailure(RuntimeError):
    pass


COMPILE_RESPONSE_ATTEMPTS = 3


class Compiled(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1)
    critique: list[str]
    shot_spec: dict
    _format_repaired: bool = PrivateAttr(default=False)
    _prompt_before_format_repair: str | None = PrivateAttr(default=None)
    _compile_attempts: int = PrivateAttr(default=1)
    _validation_repairs: list[str] = PrivateAttr(default_factory=list)

    @property
    def format_repaired(self) -> bool:
        return self._format_repaired

    @property
    def prompt_before_format_repair(self) -> str | None:
        return self._prompt_before_format_repair

    @property
    def compile_attempts(self) -> int:
        return self._compile_attempts

    @property
    def validation_repairs(self) -> list[str]:
        return list(self._validation_repairs)


class ShotSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    narrative_purpose: str
    start_state: str
    action_beats: list[str]
    end_condition: str
    framing: str
    camera_motion: str
    invariants: list[str]
    risks: list[str]


def normalize_shot_spec_keys(value):
    """Repair bounded, unambiguous compiler field-name drift."""
    expected = set(ShotSpec.model_fields)
    aliases = {"risk": "risks"}
    normalized = {}
    for key, item in value.items():
        candidate = key.strip() if isinstance(key, str) else key
        candidate = aliases.get(candidate, candidate)
        # Some compiler responses append an unused empty alternatives field.
        # It contains no shot instructions; nonempty variants remain invalid.
        if candidate == "variants" and item == []:
            continue
        if candidate in expected:
            if candidate in normalized:
                raise QualityFailure(
                    f"Compiler returned duplicate shot_spec field {candidate!r}"
                )
            key = candidate
        normalized[key] = item
    return normalized


def normalize_compiled_payload(value):
    """Repair one observed, unambiguous wrapper around an H3 prompt string.

    Gemini occasionally serializes the required H3 section as a one-key object
    instead of keeping the section label inside the string.  Do not flatten
    arbitrary objects: only the exact section name and a string value are safe
    to reconstruct without changing prompt semantics.
    """
    if not isinstance(value, dict):
        return value
    prompt = value.get("prompt")
    if not isinstance(prompt, dict) or len(prompt) != 1:
        return value
    key, text = next(iter(prompt.items()))
    if (
        not isinstance(key, str)
        or key.strip().rstrip(":") != "integrated_multimodal_description"
    ):
        return value
    if not isinstance(text, str) or not text.strip():
        return value
    normalized = dict(value)
    normalized["prompt"] = f"integrated_multimodal_description: {text.strip()}"
    return normalized


def canonicalize_h3_single_shot_prompt(value: str) -> tuple[str, bool]:
    """Make the fixed H3 envelope host-owned without changing prompt meaning.

    The model still authors the complete natural-language video description.
    Code owns only the provider protocol tokens.  Multi-shot output remains a
    hard failure because wrapping it would silently change requested semantics.
    """

    prompt = str(value).strip()
    if not prompt:
        raise QualityFailure("H3 compiler returned an empty description")
    if re.search(r"\[Shot\s+(?!1\])\d+\]", prompt):
        raise QualityFailure("H3 compiler introduced an unrequested shot cut")

    label = "integrated_multimodal_description:"
    normalized = re.sub(
        r"integrated_multimodal_description\s*:\s*",
        label + " ",
        prompt,
        count=1,
        flags=re.IGNORECASE,
    ).strip()
    has_label = label in normalized
    has_shot = "[Shot 1]" in normalized
    if has_label and has_shot:
        return normalized, normalized != prompt
    if has_label:
        normalized = normalized.replace(label, f"{label} [Shot 1]", 1)
    elif has_shot:
        normalized = f"{label} {normalized}"
    else:
        normalized = f"{label} [Shot 1] {normalized}"
    return normalized, True


def dialogue_preservation_source(prompt: str) -> str:
    """Remove interactive JSON syntax while retaining edit-authored dialogue."""
    marker = "[interactive_user_edits_for_current_shot]"
    decoder = json.JSONDecoder()
    remaining = str(prompt)
    plain_parts = []
    edit_texts = []
    while marker in remaining:
        before, _, after = remaining.partition(marker)
        plain_parts.append(before)
        payload = after.lstrip()
        try:
            edits, end = decoder.raw_decode(payload)
        except json.JSONDecodeError:
            # Preserve the old fail-closed behavior if the structured block is
            # malformed or its serialization format changes unexpectedly.
            plain_parts.append(marker + after)
            remaining = ""
            break
        if isinstance(edits, list):
            edit_texts.extend(
                str(edit.get("raw_user_edit") or "")
                for edit in edits
                if isinstance(edit, dict)
            )
        remaining = payload[end:]
    plain_parts.append(remaining)
    return "\n".join([*plain_parts, *edit_texts])


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    os.replace(tmp, path)


class QualityEngine:
    def __init__(self, chat_model):
        self.chat_model = chat_model

    async def ask(self, system, payload, schema, images=()):
        from langchain_core.messages import SystemMessage, HumanMessage

        content = [
            {
                "type": "text",
                "text": json.dumps(payload, ensure_ascii=False, default=str),
            }
        ]
        for path, label in images:
            content.extend(
                [
                    {"type": "text", "text": label},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_path_to_b64(str(path))},
                    },
                ]
            )
        response = await self.chat_model.ainvoke(
            [SystemMessage(content=system), HumanMessage(content=content)]
        )
        raw = response if isinstance(response, str) else response.content
        if isinstance(raw, list):
            raw = "\n".join(x.get("text", "") for x in raw if isinstance(x, dict))
        raw = str(raw).strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        decoded = json.loads(raw)
        if schema is Compiled:
            decoded = normalize_compiled_payload(decoded)
        return schema.model_validate(decoded)

    async def compile(self, kind, prompt, context, references=(), repair=""):
        h3 = kind == "video" and context.get("video_prompt_profile") == "minimax_h3"
        system = compiler_prompt(kind, "minimax_h3" if h3 else None)
        payload = {
            "kind": kind,
            "source_prompt": prompt,
            "context": context,
            "repair_only": repair,
        }
        images = [
            (
                p,
                f"<Picture {i + 1}>: {label}"
                if h3
                else f"Reference Image {i}: {label}",
            )
            for i, (p, label) in enumerate(references)
        ]
        validation_repairs = []
        for attempt in range(1, COMPILE_RESPONSE_ATTEMPTS + 1):
            try:
                result = await self.ask(system, payload, Compiled, images)
                if kind in ("first_frame", "video"):
                    result.shot_spec = normalize_shot_spec_keys(result.shot_spec)
                    ShotSpec.model_validate(result.shot_spec)
                markers = re.findall(r"<<<voice_\d+>>>", prompt)
                if any(marker not in result.prompt for marker in markers):
                    raise QualityFailure("Compiler dropped a native voice marker")
                if kind == "video" and context.get("audio_enabled"):
                    dialogue = re.findall(
                        r'"([^"\n]+)"|“([^”\n]+)”',
                        dialogue_preservation_source(prompt),
                    )
                    if any((a or b) not in result.prompt for a, b in dialogue):
                        raise QualityFailure("Compiler changed quoted dialogue")
                if h3:
                    original_prompt = result.prompt
                    result.prompt, repaired = canonicalize_h3_single_shot_prompt(
                        result.prompt
                    )
                    if repaired:
                        result._format_repaired = True
                        result._prompt_before_format_repair = original_prompt
                        logging.warning(
                            "Canonicalized a compiler response into the required "
                            "H3 single-shot envelope"
                        )
                    if len(references) == 1:
                        prefix = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
                    elif len(references) == 2:
                        prefix = (
                            "How the reference pictures align with the target video — Picture 1 (from Shot 1) "
                            "aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) "
                            f"aligns with the {context['duration_sec']:.2f}-second mark of the target video."
                        )
                    else:
                        prefix = ""
                    if prefix:
                        result.prompt = prefix + "\n\n" + result.prompt
                result._compile_attempts = attempt
                result._validation_repairs = validation_repairs
                return result
            except (json.JSONDecodeError, ValidationError, QualityFailure) as exc:
                if attempt == COMPILE_RESPONSE_ATTEMPTS:
                    raise
                repair_instruction = (
                    f"Previous compiler response failed validation: {exc}. "
                    "Return the same requested content in the required outer JSON "
                    "schema. For MiniMax H3 video, prompt must contain exactly one "
                    "continuous section beginning "
                    "'integrated_multimodal_description: [Shot 1]' and must not "
                    "contain [Shot 2] or any later shot marker."
                )
                validation_repairs.append(repair_instruction)
                payload = {**payload, "repair_only": repair_instruction}
                logging.warning(
                    "Compiler returned invalid output (%s); retrying %s/%s",
                    type(exc).__name__,
                    attempt + 1,
                    COMPILE_RESPONSE_ATTEMPTS,
                )

