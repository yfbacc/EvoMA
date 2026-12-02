"""Memory-bank boundary scope classifier.

LLM classification is the primary path for semantic boundary decisions. The
deterministic rules in this module remain as a conservative fallback when the
model is unavailable or returns invalid JSON.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from .utils import vlm_invoke_with_retry


logger = logging.getLogger(__name__)


LLM_SCOPE_SYSTEM_PROMPT = """\
[Role]
You are the memory boundary classifier for a long-form video generation
pipeline. Your job is to decide whether a proposed visual subject belongs in
noteworthy memory, or whether it should instead be represented by character
memory, environment memory, or no memory entry.

[Task]
Classify one candidate or runtime action that is being considered for
noteworthy memory. Base the decision on the visual subject's ownership,
scope, reuse value, and relationship to the main character and environment
state banks.

[Memory boundary]
- Character memory owns visible character state. Clothing, armor, tools worn
  on the body, wearable devices, body-attached accessories, stains or damage
  on worn clothing, repairs on worn clothing, injuries, hairstyle, and other
  subject-appearance details belong to character memory while they are worn
  or attached to a character. If the subject is a worn or body-attached item,
  use scope="character_worn" and set attached_character when the character is
  identifiable from the input.
- Noteworthy memory owns independent visual entities that may need their own
  reference: movable props, holdable objects, removable devices, containers,
  written items, tools, weapons, food, lights emitted by a movable prop, and
  local details whose identity or condition must be tracked separately.
  A held object remains noteworthy when the object itself has continuity value;
  holding, carrying, or transferring an object does not make it part of the
  character state.
- Environment memory owns whole-location state. Architecture, fixed
  furniture, built-in fixtures, fixed landmarks, fixed set elements, room
  layout, weather, time of day, non-prop lighting, broad atmosphere,
  location-level wetness, location-level damage, and debris or traces that
  change the overall background reference belong to environment memory.
  Durable state changes to fixed landmarks, built-in fixtures, or fixed set
  elements also belong to environment memory when they change the reusable
  background reference, such as becoming tilted, fallen, broken, covered,
  submerged, repaired, cleared, or otherwise visibly altered while remaining
  part of the same physical place. If a fixed landmark or fixed set element is
  localized in the frame but its changed condition should persist in future
  background references, classify that candidate as environment_global rather
  than treating locality or narrative importance as the deciding factor.
- Local traces and details should be kept in noteworthy memory only when they
  are distinctive enough to be reused independently: a recognizable mark, a
  clue, a unique fragment, an inscription, a close-up detail, or a specific
  local change that the story is likely to revisit. Ordinary incidental
  marks, small smears, minor scuffs, tiny stains, and generic footprints
  should not create a memory entry.
- During initialization, consider only subjects visible in the opening shot.

[Decision guidance]
- Prefer the main character or environment state bank when the candidate
  merely mirrors those banks. Avoid creating duplicate noteworthy references
  for character appearance or whole-location condition.
- Prefer environment_global for fixed landmarks, built-in fixtures, and fixed
  set elements when the candidate describes their durable background condition
  or orientation. A localized view of a fixed environment element does not by
  itself make the candidate a noteworthy local detail.
- Prefer noteworthy memory for a separate prop or local clue when removing it
  from the character/environment description would still leave a concrete
  object or detail worth tracking.
- Reject ambiguous initialization candidates unless the input gives a clear
  independent noteworthy subject or a clearly reusable local detail.
- Do not classify from broad context words alone. A location name, nearby
  character, or incidental relation is not enough to transfer an independent
  prop into environment or character memory.

[Output]
Return JSON only:
{
  "scope": "character_worn | environment_global | noteworthy_independent_prop | noteworthy_distinctive_local_detail | minor_incidental_reject | ambiguous_reject",
  "reason": "<brief explanation grounded in the boundary rules>",
  "confidence": 0.0,
  "attached_character": null,
  "associated_environment": null
}

Use attached_character only for worn or body-attached noteworthy candidates.
Use associated_environment for location-bound local details when the location
is identifiable from the input. Keep confidence between 0 and 1.
"""


CHARACTER_WORN = "character_worn"
ENVIRONMENT_GLOBAL = "environment_global"
NOTEWORTHY_INDEPENDENT_PROP = "noteworthy_independent_prop"
NOTEWORTHY_DISTINCTIVE_LOCAL_DETAIL = "noteworthy_distinctive_local_detail"
MINOR_INCIDENTAL_REJECT = "minor_incidental_reject"
AMBIGUOUS_REJECT = "ambiguous_reject"


@dataclass(frozen=True)
class ScopeDecision:
    scope: str
    decision: str
    reason: str
    source: str = "rules"
    confidence: Optional[float] = None
    attached_character: Optional[str] = None
    associated_environment: Optional[str] = None


def normalize_scope_text(*values: Any) -> str:
    return " ".join(str(v or "") for v in values).strip().lower()


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def _word_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(term)}\b", text) for term in terms)


VALID_SCOPES = {
    CHARACTER_WORN,
    ENVIRONMENT_GLOBAL,
    NOTEWORTHY_INDEPENDENT_PROP,
    NOTEWORTHY_DISTINCTIVE_LOCAL_DETAIL,
    MINOR_INCIDENTAL_REJECT,
    AMBIGUOUS_REJECT,
}

KEEP_SCOPES = {
    NOTEWORTHY_INDEPENDENT_PROP,
    NOTEWORTHY_DISTINCTIVE_LOCAL_DETAIL,
}


def _strip_fences(raw: str) -> str:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
    if raw.endswith("```"):
        raw = raw[: raw.rfind("```")]
    return raw.strip()


def _loose_json(raw: str) -> Dict[str, Any]:
    raw = _strip_fences(raw)
    try:
        data = json.loads(raw)
    except Exception:
        s, e = raw.find("{"), raw.rfind("}")
        if s == -1 or e <= s:
            raise
        data = json.loads(raw[s:e + 1])
    if not isinstance(data, dict):
        raise ValueError("scope classifier response must be a JSON object")
    return data


def _decision_for_scope(
    *,
    scope: str,
    reason: str,
    source: str,
    confidence: Optional[float] = None,
    attached_character: Optional[str] = None,
    associated_environment: Optional[str] = None,
) -> ScopeDecision:
    decision = "keep_noteworthy" if scope in KEEP_SCOPES else "reject_noteworthy"
    return ScopeDecision(
        scope,
        decision,
        reason,
        source=source,
        confidence=confidence,
        attached_character=attached_character,
        associated_environment=associated_environment,
    )


WEARABLE_TERMS = (
    "cloak", "coat", "jacket", "shirt", "trousers", "pants", "dress",
    "skirt", "apron", "sleeve", "collar", "hood", "shawl", "scarf",
    "boot", "boots", "shoe", "shoes", "glove", "gloves", "helmet",
    "visor", "goggles", "mask", "harness", "belt", "suit",
    "pressure suit", "seam light", "seam lights", "wearable", "outerwear",
    "armor", "armour", "robe", "uniform",
)

WORN_TERMS = (
    "worn", "wearing", "wears", "on the character", "on her", "on his",
    "on their", "on the body", "on the head", "on the face", "on the feet",
    "around the neck", "over the shoulders", "draped over", "buttoned",
    "fastened", "tied", "wrapped around", "strapped", "attached to",
    "covering the eyes", "covering nose", "body-visible",
)

SEPARATE_WEARABLE_TERMS = (
    "folded", "lying", "on the floor", "on a chair", "inside a bag",
    "removed", "left behind", "held separately", "before being worn",
    "not being worn", "taken off", "set down", "hung on", "hanging on",
)

ENVIRONMENT_IDENTITY_TERMS = (
    "architecture", "architectural", "wall", "walls", "floor", "floors",
    "ceiling", "ceilings", "door", "doors", "window", "windows",
    "built-in", "fixture", "fixtures", "fixed furniture", "room layout",
    "layout", "set dressing", "stair", "stairs", "corridor", "hallway",
    "fixed landmark", "landmark", "fixed set element",
)

FIXED_ENVIRONMENT_OBJECT_TERMS = (
    "table", "tables", "desk", "desks", "counter", "counters",
    "workbench", "bench", "shelf", "shelves", "cabinet", "cabinets",
    "furniture", "latch", "latches", "railing", "railings", "banister",
    "mechanical base", "central base", "base pedestal", "pedestal",
    "signpost", "marker post", "wayfinding marker", "fixed pole",
)

ENVIRONMENT_STATE_TERMS = (
    "weather", "rain", "rainy", "snow", "fog", "haze", "smoke",
    "time of day", "daytime", "night", "nighttime", "dawn", "dusk",
    "sunrise", "sunset", "sky", "ambient", "atmosphere", "mood",
    "color temperature", "non-prop lighting", "window light", "daylight",
    "built-in lighting", "room-wide", "location-level", "whole room",
    "entire room", "throughout", "across the room", "across the floor",
    "broad spatial", "cleanup", "repair", "wetness", "flooding",
    "tilted", "fallen", "submerged", "covered", "cleared",
)

GLOBAL_TRACE_TERMS = (
    "covered with", "scattered across", "spread across", "across the floor",
    "across the room", "throughout", "room-wide", "hallway-wide",
    "large puddle", "large puddles", "puddles across", "floor covered",
    "debris across", "broken glass scattered", "shards scattered",
    "footprints across", "mud tracks across", "heavily splattered",
)

LOCAL_TRACE_TERMS = (
    "mud smear", "mud smears", "mud track", "mud tracks", "mud footprint",
    "mud footprints", "footprint", "footprints", "shoe print",
    "shoe prints", "tracks", "streak", "streaks", "smear", "smears",
    "splatter", "splatters", "stain", "stains", "spot", "spots",
    "scuff", "scuffs", "scratch", "scratches", "debris", "shard",
    "shards", "puddle", "puddles", "broken glass", "local trace",
    "local detail", "handprint", "mark", "marks", "scorch",
)

DISTINCTIVE_DETAIL_TERMS = (
    "distinctive", "unique", "inscribed", "engraved", "clue", "close-up",
    "close up", "single", "specific", "important", "symbol", "initials",
    "handprint", "fingerprint", "footprint clue", "later referenced",
    "narrative", "evidence", "recognizable",
)

INDEPENDENT_PROP_TERMS = (
    "cup", "mug", "key", "letter", "weapon", "knife", "phone", "book",
    "bag", "basket", "flower", "bouquet", "food", "fruit", "ball",
    "tool", "lamp", "flashlight", "lantern", "device", "artifact",
    "object", "prop", "bottle", "box", "card", "mirror", "crystal",
    "rope", "ropes",
)

SPECIFIC_INDEPENDENT_PROP_TERMS = tuple(
    term for term in INDEPENDENT_PROP_TERMS if term not in {"object", "prop"}
)


def looks_like_worn_wearable(text: str) -> bool:
    if not text:
        return False
    if not _contains_any(text, WEARABLE_TERMS):
        return False
    if _contains_any(text, SEPARATE_WEARABLE_TERMS):
        return False
    return (
        _contains_any(text, WORN_TERMS)
        or _contains_any(text, ("patch", "patched", "torn", "wet", "mud", "dust", "stain", "seam"))
    )


def looks_like_environment_global(text: str) -> bool:
    if not text:
        return False
    return (
        _contains_any(text, ENVIRONMENT_IDENTITY_TERMS)
        or _contains_any(text, ENVIRONMENT_STATE_TERMS)
        or _contains_any(text, GLOBAL_TRACE_TERMS)
    )


def looks_like_fixed_environment_object(text: str) -> bool:
    if not text:
        return False
    if _contains_any(text, ("handheld", "held", "carried", "picked up", "portable")):
        return False
    explicit_fixed = _contains_any(
        text,
        (
            "built-in", "fixture", "fixtures", "fixed furniture", "furniture",
            "mechanical base", "central base", "base pedestal", "pedestal",
        ),
    )
    if explicit_fixed:
        return True
    if _word_any(text, SPECIFIC_INDEPENDENT_PROP_TERMS):
        return False
    return _contains_any(text, FIXED_ENVIRONMENT_OBJECT_TERMS)


def looks_like_local_trace(text: str) -> bool:
    return bool(text and _contains_any(text, LOCAL_TRACE_TERMS))


def looks_like_distinctive_local_detail(text: str) -> bool:
    return looks_like_local_trace(text) and _contains_any(text, DISTINCTIVE_DETAIL_TERMS)


def looks_like_independent_prop(text: str, category: Optional[str] = None) -> bool:
    cat = str(category or "").lower()
    if cat == "prop" and not looks_like_fixed_environment_object(text):
        return True
    if cat in {"trace", "detail"}:
        return False
    return _word_any(text, INDEPENDENT_PROP_TERMS)


async def classify_noteworthy_scope_llm(
    *,
    chat_model: Any,
    text: str,
    category: Optional[str] = None,
    associated_character: Optional[str] = None,
    associated_environment: Optional[str] = None,
    state_features: Optional[Dict[str, Any]] = None,
    initialization: bool = False,
    fallback_to_rules: bool = True,
) -> ScopeDecision:
    """Classify memory-bank scope with an LLM as the primary judge.

    Deterministic rules remain the fallback when the model is unavailable or
    returns invalid JSON.
    """
    fallback = classify_noteworthy_scope(
        text=text,
        category=category,
        associated_character=associated_character,
        associated_environment=associated_environment,
        state_features=state_features,
        initialization=initialization,
    )
    if chat_model is None:
        return fallback

    payload = {
        "candidate_text": text,
        "category": category,
        "associated_character": associated_character,
        "associated_environment": associated_environment,
        "state_features": state_features or {},
        "initialization": bool(initialization),
    }
    messages = [
        SystemMessage(content=LLM_SCOPE_SYSTEM_PROMPT),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False, indent=2)),
    ]
    try:
        response = await vlm_invoke_with_retry(
            chat_model,
            messages,
            label="noteworthy scope classifier",
            timeout=90,
        )
        data = _loose_json(response.content or "")
        scope = str(data.get("scope") or "").strip().lower()
        if scope not in VALID_SCOPES:
            raise ValueError(f"invalid scope {scope!r}")
        raw_confidence = data.get("confidence")
        confidence = None
        if raw_confidence is not None:
            try:
                confidence = max(0.0, min(1.0, float(raw_confidence)))
            except (TypeError, ValueError):
                confidence = None
        reason = str(data.get("reason") or fallback.reason)
        attached = data.get("attached_character")
        associated_env = data.get("associated_environment")
        return _decision_for_scope(
            scope=scope,
            reason=reason,
            source="llm",
            confidence=confidence,
            attached_character=str(attached) if attached else None,
            associated_environment=str(associated_env) if associated_env else None,
        )
    except Exception as exc:
        if not fallback_to_rules:
            raise
        logger.warning("LLM noteworthy scope classification failed; using rules fallback: %s", exc)
        return ScopeDecision(
            fallback.scope,
            fallback.decision,
            f"{fallback.reason} (rules fallback after LLM classifier failure)",
            source="rules_fallback",
            confidence=fallback.confidence,
            attached_character=fallback.attached_character,
            associated_environment=fallback.associated_environment,
        )


def classify_noteworthy_scope(
    *,
    text: str,
    category: Optional[str] = None,
    associated_character: Optional[str] = None,
    associated_environment: Optional[str] = None,
    state_features: Optional[Dict[str, Any]] = None,
    initialization: bool = False,
) -> ScopeDecision:
    """Classify a candidate/action that wants to enter noteworthy memory."""
    text = normalize_scope_text(
        text,
        category,
        associated_character,
        associated_environment,
        " ".join(str(v) for v in (state_features or {}).values()),
    )
    if looks_like_worn_wearable(text):
        return ScopeDecision(
            CHARACTER_WORN,
            "reject_noteworthy",
            "worn wearable belongs to character state",
        )
    local_trace = looks_like_local_trace(text)
    distinctive_local = looks_like_distinctive_local_detail(text)
    explicit_global = _contains_any(text, ENVIRONMENT_STATE_TERMS) or _contains_any(text, GLOBAL_TRACE_TERMS)
    if distinctive_local and not explicit_global:
        return ScopeDecision(
            NOTEWORTHY_DISTINCTIVE_LOCAL_DETAIL,
            "keep_noteworthy",
            "distinctive local clue/detail may need independent reference",
        )
    if local_trace and not explicit_global:
        return ScopeDecision(
            MINOR_INCIDENTAL_REJECT,
            "reject_noteworthy",
            "minor local trace/detail lacks clear independent reuse",
        )
    if looks_like_fixed_environment_object(text):
        return ScopeDecision(
            ENVIRONMENT_GLOBAL,
            "reject_noteworthy",
            "fixed furniture/fixture belongs to environment memory",
        )

    independent_prop = looks_like_independent_prop(text, category)
    if independent_prop:
        return ScopeDecision(
            NOTEWORTHY_INDEPENDENT_PROP,
            "keep_noteworthy",
            "independent prop/object belongs to noteworthy memory",
        )

    if looks_like_environment_global(text):
        return ScopeDecision(
            ENVIRONMENT_GLOBAL,
            "reject_noteworthy",
            "location-level or fixed environment state belongs to environment memory",
        )

    if distinctive_local:
        return ScopeDecision(
            NOTEWORTHY_DISTINCTIVE_LOCAL_DETAIL,
            "keep_noteworthy",
            "distinctive local clue/detail may need independent reference",
        )
    if local_trace:
        return ScopeDecision(
            MINOR_INCIDENTAL_REJECT,
            "reject_noteworthy",
            "minor local trace/detail lacks clear independent reuse",
        )
    if initialization:
        return ScopeDecision(
            AMBIGUOUS_REJECT,
            "reject_noteworthy",
            "ambiguous initialization candidate rejected to avoid noteworthy bank growth",
        )
    return ScopeDecision(
        NOTEWORTHY_INDEPENDENT_PROP,
        "keep_noteworthy",
        "runtime evidence may materialize an independent noteworthy candidate",
    )
