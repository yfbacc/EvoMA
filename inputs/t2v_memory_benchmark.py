import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from interfaces import ShotBriefDescription


_TIMESTAMP_PREFIX = (
    r"\s*\d+(?:\.\d+)?(?:s|秒)\s*[-–—]\s*"
    r"\d+(?:\.\d+)?(?:s|秒)\s*[:：]"
)
_OVERALL_RE = re.compile(
    r"(?:Overall style(?:,\s*content,?)?\s+and duration|"
    r"总体风格、内容和时长|整体风格与时长)\s*[:：]\s*"
    rf"(.*?)(?=\n{_TIMESTAMP_PREFIX})",
    re.DOTALL,
)
_TIMESTAMP_RE = re.compile(
    r"(?m)^\s*(\d+(?:\.\d+)?)(?:s|秒)\s*[-–—]\s*"
    r"(\d+(?:\.\d+)?)(?:s|秒)\s*[:：]\s*(.*?)"
    rf"(?=^{_TIMESTAMP_PREFIX}|\Z)",
    re.DOTALL,
)


@dataclass(frozen=True)
class InteractiveEditInstruction:
    edit_id: str
    apply_before_shot_idx: int
    raw_user_edit: str


@dataclass(frozen=True)
class BenchmarkScriptCase:
    script_id: str
    title: str
    script: str
    overall_text: str
    shot_scripts: List[str]
    initial_visible_script: str
    user_requirement: str
    style: str
    preplanned_storyboard: List[ShotBriefDescription]
    interactive_edits: List[InteractiveEditInstruction]
    source_path: str
    metadata: Dict[str, Any]


def load_benchmark_cases(
    path: str | Path,
    *,
    script_ids: Optional[Sequence[str]] = None,
    script_indices: Optional[Sequence[int]] = None,
    enable_interactive_edits: bool = False,
) -> List[BenchmarkScriptCase]:
    """Load selected T2V memory benchmark cases as generation pipeline inputs."""
    benchmark_path = Path(path).expanduser().resolve()
    with benchmark_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    scripts = payload.get("scripts")
    if not isinstance(scripts, list):
        raise ValueError(f"Benchmark JSON must contain a scripts list: {benchmark_path}")

    selected = _select_scripts(
        scripts,
        script_ids=list(script_ids or []),
        script_indices=list(script_indices or []),
    )
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    return [
        _build_case(
            item=item,
            source_path=str(benchmark_path),
            metadata=metadata,
            enable_interactive_edits=enable_interactive_edits,
        )
        for item in selected
    ]


def _select_scripts(
    scripts: List[Dict[str, Any]],
    *,
    script_ids: List[str],
    script_indices: List[int],
) -> List[Dict[str, Any]]:
    if script_ids:
        by_id = {str(item.get("id")): item for item in scripts}
        missing = [script_id for script_id in script_ids if script_id not in by_id]
        if missing:
            raise ValueError(f"Requested script_ids not found: {missing}")
        return [by_id[script_id] for script_id in script_ids]

    if script_indices:
        selected = []
        for index in script_indices:
            if index < 0 or index >= len(scripts):
                raise ValueError(
                    f"script index {index} out of range for {len(scripts)} scripts"
                )
            selected.append(scripts[index])
        return selected

    raise ValueError(
        "t2v_memory_benchmark input requires explicit script_ids or script_indices"
    )


def _build_case(
    *,
    item: Dict[str, Any],
    source_path: str,
    metadata: Dict[str, Any],
    enable_interactive_edits: bool = False,
) -> BenchmarkScriptCase:
    script_id = str(item.get("id") or "").strip()
    if not script_id:
        raise ValueError("Benchmark script item is missing id")

    title = str(item.get("title") or script_id).strip()
    script_text = str(item.get("script_text") or "").strip()
    if not script_text:
        raise ValueError(f"{script_id}: missing script_text")

    duration_sec = _required_number(item, "duration_sec", script_id)
    shot_duration_sec = _required_number(item, "shot_duration_sec", script_id)
    shots_per_script = int(_required_number(item, "shots_per_script", script_id))
    if duration_sec <= 0 or shot_duration_sec <= 0:
        raise ValueError(f"{script_id}: duration values must be positive")

    expected_count_float = duration_sec / shot_duration_sec
    expected_count = int(expected_count_float)
    if abs(expected_count_float - expected_count) > 1e-6:
        raise ValueError(
            f"{script_id}: duration_sec={duration_sec} is not divisible by "
            f"shot_duration_sec={shot_duration_sec}"
        )
    if expected_count != shots_per_script:
        raise ValueError(
            f"{script_id}: duration implies {expected_count} shots, "
            f"but shots_per_script={shots_per_script}"
        )

    overall_text = _parse_overall_text(script_text, script_id)
    shots = _parse_timestamp_shots(
        script_text=script_text,
        script_id=script_id,
        shot_duration_sec=shot_duration_sec,
        expected_count=expected_count,
    )

    storyboard = [
        ShotBriefDescription(
            idx=index,
            is_last=index == len(shots) - 1,
            cam_idx=None,
            env_idx=None,
            visual_desc=shot["prompt"],
            audio_desc="",
            visible_character_idxs=[],
            noteworthy_idxs=[],
        )
        for index, shot in enumerate(shots)
    ]

    return BenchmarkScriptCase(
        script_id=script_id,
        title=title,
        script=script_text,
        overall_text=overall_text,
        shot_scripts=[_format_shot_script(shot) for shot in shots],
        initial_visible_script=_render_visible_script(overall_text, shots, reveal_until_idx=0),
        user_requirement=_build_user_requirement(
            overall_text=overall_text,
            shots_per_script=shots_per_script,
            shot_duration_sec=shot_duration_sec,
        ),
        style=_parse_style_text(overall_text),
        preplanned_storyboard=storyboard,
        interactive_edits=(
            _parse_interactive_edits(
                item.get("interactive_edits"),
                script_id=script_id,
                shot_count=expected_count,
            )
            if enable_interactive_edits
            else []
        ),
        source_path=source_path,
        metadata={
            **metadata,
            "duration_sec": duration_sec,
            "shot_duration_sec": shot_duration_sec,
            "shots_per_script": shots_per_script,
        },
    )


def _parse_interactive_edits(
    raw: Any,
    *,
    script_id: str,
    shot_count: int,
) -> List[InteractiveEditInstruction]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"{script_id}: interactive_edits must be a list")

    edits: List[InteractiveEditInstruction] = []
    seen_ids = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{script_id}: interactive_edits[{index}] must be an object")

        edit_id = str(item.get("edit_id") or "").strip()
        if not edit_id:
            raise ValueError(f"{script_id}: interactive_edits[{index}] missing edit_id")
        if edit_id in seen_ids:
            raise ValueError(f"{script_id}: duplicate interactive edit_id {edit_id!r}")
        seen_ids.add(edit_id)

        if "apply_before_shot_idx" not in item:
            raise ValueError(
                f"{script_id}: interactive_edits[{index}] missing apply_before_shot_idx"
            )
        try:
            apply_before_shot_idx = int(item["apply_before_shot_idx"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{script_id}: interactive_edits[{index}] invalid "
                f"apply_before_shot_idx={item.get('apply_before_shot_idx')!r}"
            ) from exc
        if apply_before_shot_idx < 0 or apply_before_shot_idx >= shot_count:
            raise ValueError(
                f"{script_id}: interactive_edits[{index}] apply_before_shot_idx "
                f"{apply_before_shot_idx} out of range for {shot_count} shots"
            )

        raw_user_edit = str(item.get("raw_user_edit") or "").strip()
        if not raw_user_edit:
            raise ValueError(
                f"{script_id}: interactive_edits[{index}] missing raw_user_edit"
            )

        edits.append(
            InteractiveEditInstruction(
                edit_id=edit_id,
                apply_before_shot_idx=apply_before_shot_idx,
                raw_user_edit=raw_user_edit,
            )
        )

    return sorted(edits, key=lambda edit: (edit.apply_before_shot_idx, edit.edit_id))


def _required_number(item: Dict[str, Any], key: str, script_id: str) -> float:
    value = item.get(key)
    if value is None:
        raise ValueError(f"{script_id}: missing {key}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{script_id}: invalid {key}={value!r}") from exc


def _parse_overall_text(script_text: str, script_id: str) -> str:
    match = _OVERALL_RE.search(script_text)
    if not match:
        raise ValueError(
            f"{script_id}: could not find a supported overall style and duration section"
        )
    return " ".join(match.group(1).split())


def _parse_style_text(overall_text: str) -> str:
    """Extract only the visual-style sentence from benchmark overview prose.

    ``overall_text`` also contains story summary, continuity rules and total
    duration. Those remain available through the script and user requirement;
    treating them as style contaminates every provider-facing shot prompt.
    """
    for marker in (". Tests ", ". The video "):
        if marker in overall_text:
            return overall_text.split(marker, 1)[0].strip() + "."
    text = overall_text.strip()
    sentence_ends = [
        position
        for punctuation in (".", "!", "?", "。", "！", "？")
        if (position := text.find(punctuation)) >= 0
    ]
    if sentence_ends:
        end = min(sentence_ends)
        return text[: end + 1].strip()
    return text


def _parse_timestamp_shots(
    *,
    script_text: str,
    script_id: str,
    shot_duration_sec: float,
    expected_count: int,
) -> List[Dict[str, Any]]:
    matches = _TIMESTAMP_RE.findall(script_text)
    if len(matches) != expected_count:
        raise ValueError(
            f"{script_id}: expected {expected_count} timestamp shots, found {len(matches)}"
        )

    shots = []
    for index, (start_raw, end_raw, prompt_raw) in enumerate(matches):
        start = float(start_raw)
        end = float(end_raw)
        expected_start = index * shot_duration_sec
        expected_end = (index + 1) * shot_duration_sec
        if abs(start - expected_start) > 1e-6 or abs(end - expected_end) > 1e-6:
            raise ValueError(
                f"{script_id}: shot {index} timestamp {start:g}s-{end:g}s does not "
                f"match expected {expected_start:g}s-{expected_end:g}s"
            )

        prompt = " ".join(prompt_raw.strip().split())
        if not prompt:
            raise ValueError(f"{script_id}: shot {index} has an empty prompt")
        shots.append({"start": start, "end": end, "prompt": prompt})

    return shots


def _format_seconds(value: float) -> str:
    if abs(value - int(value)) < 1e-6:
        return f"{int(value)}s"
    return f"{value:g}s"


def _format_time_segment(start: float, end: float) -> str:
    return f"{_format_seconds(start)}-{_format_seconds(end)}"


def _format_shot_script(shot: Dict[str, Any]) -> str:
    return f"{_format_time_segment(shot['start'], shot['end'])}: {shot['prompt']}"


def _render_visible_script(
    overall_text: str,
    shots: Sequence[Dict[str, Any]],
    *,
    reveal_until_idx: int,
) -> str:
    visible_shots = [
        _format_shot_script(shot)
        for idx, shot in enumerate(shots)
        if idx <= reveal_until_idx
    ]
    return "\n".join(
        [
            f"Overall style, content, and duration: {overall_text}",
            *visible_shots,
        ]
    ).strip()


def _build_user_requirement(
    *,
    overall_text: str,
    shots_per_script: int,
    shot_duration_sec: float,
) -> str:
    return (
        f"{overall_text}\n\n"
        f"Use exactly {shots_per_script} shots, each lasting {shot_duration_sec:g} seconds. "
        "The timestamped prompts from the benchmark are authoritative visual_desc values: "
        "preserve their order, do not merge or drop shots, and do not redesign or rewrite "
        "the storyboard visual descriptions. Maintain memory consistency for characters, "
        "props, environment states, and visual changes across all clips."
    )


class BenchmarkLongShotGroup(BaseModel):
    source_clip_indices: List[int] = Field(
        description=(
            "One, two, or three adjacent original benchmark clip indices to "
            "render as one generated shot."
        ),
    )
    reason: str = Field(
        default="",
        description="Brief visual-continuity reason for this grouping.",
    )


class BenchmarkLongShotPlan(BaseModel):
    groups: List[BenchmarkLongShotGroup] = Field(
        description="Ordered partition of all original benchmark clip indices.",
    )


_LONG_SHOT_MERGE_SYSTEM_PROMPT = """
[Role]
You are a continuity-aware storyboard merge planner for a benchmark video pipeline.

[Task]
Decide whether adjacent original 5-second benchmark clips should be rendered
as a longer generated shot. Return only an ordered partition of the original
clip indices.

[Rules]
- Keep every original clip exactly once, in original order.
- The benchmark requirement text may say not to merge or drop shots. For this
  merge-planning task, interpret that as a content-preservation constraint:
  keep every original clip's visual content, order, and timing. You may still
  group adjacent clips into one generated shot when the continuity rules below
  are satisfied.
- Each group may contain only 1, 2, or 3 adjacent clip indices.
- A group of 2 clips will become one 10-second generated shot.
- A group of 3 clips will become one 15-second generated shot.
- Merge only when the clips can be filmed as one physically continuous camera
  take. The visual space, primary subject, subject distance, framing scale,
  camera height, camera side, lens feeling, and composition purpose should
  remain compatible across the boundary. The action at the end of one clip
  should flow naturally into the next clip without needing a new setup.
- Treat action continuity as necessary but not sufficient. Even when the same
  character or prop action continues, keep the clips separate if the next clip
  changes the shot size, viewpoint, camera side, camera height, subject
  distance, or composition purpose enough that a real director would normally
  cut to a new setup.
- Treat persistent visual-state continuity as part of shot continuity. A merged
  long shot should usually preserve one coherent reusable reference state for
  each important character, environment, independent object, and recurring
  local detail across the whole generated duration. If a later clip would need
  its own reference state rather than merely continuing the same state, keep it
  separate.
- A character state is the subject's own persistent visible appearance: worn
  clothing, hairstyle, wearable accessories, clothing stains or damage,
  wetness or dirt on the body or costume, and visible body condition. Keep
  clips separate when a boundary introduces a lasting outfit, wearable,
  closure, stain, damage, injury, wetness, repair, or body-condition change
  that later shots should remember. Do not treat pose, gait, blocking, camera
  angle, or a held prop by itself as a character state.
- An environment state is the reusable visual condition of the whole place:
  non-prop lighting, weather, time of day, atmosphere, haze or clarity,
  location-level damage, repair, wetness, smoke, debris, cleanup, and broad
  spatial condition. Keep clips separate when a boundary changes the location's
  ambient condition or whole-place physical condition enough that future
  environment references should show a different state. Do not count a movable
  prop changing, glowing, casting local light, or reflecting color as an
  environment state unless the whole location state visibly changes.
- A noteworthy state is the persistent condition of an independent object,
  prop, or recurring local detail: its contents, open/closed or intact/broken
  condition, emitted light or beam when it is a movable object, ownership,
  persistent location, or relation to a character. Keep clips separate when a
  boundary introduces a new object/detail state that should remain available
  later. Clothing worn on a character belongs to the character state; clothing
  is noteworthy only when it is a separate object in the scene.
- Do not merge a sequence only because it describes one continuous struggle,
  chase, search, traversal, or handling action. If the action passes through
  multiple completed visual conditions that should persist until later reverse
  actions or replacement states, keep the segments as separate generated shots
  so each state can be established clearly. Temporary motion, momentary
  flicker, exposure shifts, screen position, or camera-only presentation
  differences are not enough by themselves to force a split.
- Do not merge across a cut, a large camera/viewpoint change, a wide-to-close
  or close-to-wide reframing, a close-up-to-over-shoulder reframing, a macro
  or insert detail moving to a wider dramatic setup, a reverse angle, an
  overhead/low/high/Dutch-angle setup change, a new establishing beat, a
  distinct narrative beat, a time jump, a scene reset, or discontinuous
  blocking/action.
- Keep separate any boundary where the first clip is mainly an insert,
  extreme close-up, macro detail, reaction close-up, or object-detail shot and
  the next clip is mainly a spatial, over-the-shoulder, wide, medium,
  establishing, hero, overhead, reverse, or tracking setup. Also keep separate
  the reverse direction of that change. These are different cinematic setups,
  not just continuous motion.
- Merge only when a plausible continuous camera movement can connect the
  segments without hiding a cut: for example, a slow pan, track, dolly, tilt,
  or slight push/pull that preserves the same shot identity. If the merge
  would require the camera to teleport, jump to another side of the subject,
  reset its height, change from detail coverage to spatial coverage, or reveal
  a composition that could not naturally arise from the previous frame, do not
  merge.
- Timestamp ranges are source time markers from the benchmark. They are not
  instructions to cut the generated video.
- Prefer conservative single-clip groups whenever continuity is ambiguous.

[Output]
Return JSON only:
{
  "groups": [
    {
      "source_clip_indices": [0, 1],
      "reason": "The same subject continues one uninterrupted action in the same camera language."
    },
    {
      "source_clip_indices": [2],
      "reason": "A new shot or ambiguous continuity, so keep it separate."
    }
  ]
}
"""


_LONG_SHOT_MERGE_HUMAN_PROMPT = """
<STYLE_AND_REQUIREMENTS>
{style_and_requirements}
</STYLE_AND_REQUIREMENTS>

<BENCHMARK_CLIPS>
{benchmark_clips}
</BENCHMARK_CLIPS>
"""


async def plan_and_merge_benchmark_storyboard(
    *,
    chat_model,
    storyboard: Sequence[ShotBriefDescription],
    style: str,
    user_requirement: str,
    max_merged_clips: int = 3,
    base_clip_duration_sec: int = 5,
    allowed_durations_sec: Optional[Sequence[int]] = None,
    retry_timeout: int = 180,
) -> List[ShotBriefDescription]:
    """Plan and apply benchmark-only adjacent clip merges for long shots."""
    allowed = set(int(v) for v in (allowed_durations_sec or [5, 10, 15]))
    max_merged_clips = max(1, min(int(max_merged_clips or 1), 3))
    base_clip_duration_sec = int(base_clip_duration_sec or 5)
    original = [
        shot if isinstance(shot, ShotBriefDescription)
        else ShotBriefDescription.model_validate(shot)
        for shot in storyboard
    ]
    if not original or max_merged_clips <= 1:
        return _normalize_single_clip_storyboard(original, base_clip_duration_sec)

    messages = [
        (
            "system",
            _LONG_SHOT_MERGE_SYSTEM_PROMPT,
        ),
        (
            "human",
            _LONG_SHOT_MERGE_HUMAN_PROMPT.format(
                style_and_requirements=(
                    f"{style or ''}\n\n"
                    f"{_long_shot_planner_user_requirement(user_requirement or '')}"
                ).strip(),
                benchmark_clips=_render_benchmark_clips(original, base_clip_duration_sec),
            ),
        ),
    ]

    try:
        raw_response = await asyncio.wait_for(
            chat_model.ainvoke(messages),
            timeout=retry_timeout,
        )
        raw_text = getattr(raw_response, "content", "") or ""
        plan = _validate_long_shot_plan(_parse_json_object(raw_text))
        groups = [group.source_clip_indices for group in plan.groups]
        reasons = {
            tuple(group.source_clip_indices): group.reason
            for group in plan.groups
        }
        valid_groups = _validate_long_shot_groups(
            groups=groups,
            shot_count=len(original),
            max_merged_clips=max_merged_clips,
            base_clip_duration_sec=base_clip_duration_sec,
            allowed_durations_sec=allowed,
        )
        valid_groups = _split_hard_camera_boundary_groups(original, valid_groups)
    except Exception as exc:
        import logging

        logging.warning("Benchmark long-shot planning failed; using 5s clips: %s", exc)
        return _normalize_single_clip_storyboard(original, base_clip_duration_sec)

    return _merge_storyboard_groups(
        original,
        valid_groups,
        reasons,
        base_clip_duration_sec,
    )


def _long_shot_planner_user_requirement(user_requirement: str) -> str:
    return (user_requirement or "").replace(
        "preserve their order, do not merge or drop shots, and do not redesign or rewrite "
        "the storyboard visual descriptions.",
        "preserve their order, do not drop source clips, and do not redesign or rewrite "
        "the storyboard visual descriptions. For this long-shot planning step only, "
        "you may group adjacent source clips into one generated shot when their visual "
        "continuity is strong.",
    )


def _parse_json_object(raw_text: str) -> Dict[str, Any]:
    raw_text = (raw_text or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.split("\n", 1)[1] if "\n" in raw_text else raw_text[3:]
    if raw_text.endswith("```"):
        raw_text = raw_text[: raw_text.rfind("```")]
    raw_text = raw_text.strip()
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end > start:
            return json.loads(raw_text[start:end + 1])
        raise


def _validate_long_shot_plan(payload: Dict[str, Any]) -> BenchmarkLongShotPlan:
    validator = getattr(BenchmarkLongShotPlan, "model_validate", None)
    if validator:
        return validator(payload)
    return BenchmarkLongShotPlan.parse_obj(payload)


def _render_benchmark_clips(
    storyboard: Sequence[ShotBriefDescription],
    base_clip_duration_sec: int,
) -> str:
    lines = []
    for shot in storyboard:
        segments = getattr(shot, "source_time_segments", None) or [
            f"{shot.idx * base_clip_duration_sec}s-"
            f"{(shot.idx + 1) * base_clip_duration_sec}s"
        ]
        lines.append(f"Clip {shot.idx} [{segments[0]}]: {shot.visual_desc}")
    return "\n".join(lines)


def _validate_long_shot_groups(
    *,
    groups: Sequence[Sequence[int]],
    shot_count: int,
    max_merged_clips: int,
    base_clip_duration_sec: int,
    allowed_durations_sec: set[int],
) -> List[List[int]]:
    expected = 0
    valid: List[List[int]] = []
    for group in groups:
        current = [int(i) for i in group]
        if not current:
            raise ValueError("empty long-shot group")
        if len(current) > max_merged_clips:
            raise ValueError(f"group too large: {current}")
        if current != list(range(current[0], current[0] + len(current))):
            raise ValueError(f"group is not adjacent: {current}")
        if current[0] != expected:
            raise ValueError(f"group order gap at {current}; expected {expected}")
        duration = len(current) * base_clip_duration_sec
        if duration not in allowed_durations_sec:
            raise ValueError(f"group duration {duration}s is not allowed: {current}")
        valid.append(current)
        expected += len(current)
    if expected != shot_count:
        raise ValueError(f"groups cover {expected} clips, expected {shot_count}")
    return valid


def _split_hard_camera_boundary_groups(
    storyboard: Sequence[ShotBriefDescription],
    groups: Sequence[Sequence[int]],
) -> List[List[int]]:
    out: List[List[int]] = []
    for group in groups:
        current: List[int] = []
        for idx in group:
            if current and _has_hard_camera_boundary(
                storyboard[current[-1]].visual_desc,
                storyboard[idx].visual_desc,
            ):
                out.append(current)
                current = []
            current.append(idx)
        if current:
            out.append(current)
    return out


def _has_hard_camera_boundary(prev_desc: str, next_desc: str) -> bool:
    prev = (prev_desc or "").lower()
    nxt = (next_desc or "").lower()
    detail_terms = (
        "extreme close-up",
        "extreme close up",
        "close-up",
        "close up",
        "macro",
        "insert shot",
        "insert",
        "detail shot",
        "object detail",
        "reaction close-up",
        "reaction close up",
        "cutaway",
        "tight shot",
        "tight framing",
        "hands",
        "face and hands",
    )
    spatial_setup_terms = (
        "over-the-shoulder",
        "over the shoulder",
        "ots",
        "wide",
        "establishing",
        "overhead",
        "reverse wide",
        "reverse angle",
        "reverse shot",
        "low-angle",
        "low angle",
        "high-angle",
        "high angle",
        "dutch tilt",
        "bird's-eye",
        "bird's eye",
        "god's-eye",
        "god's eye",
        "hero shot",
        "mid-shot",
        "mid shot",
        "medium shot",
        "full-body",
        "full body",
        "lateral tracking",
        "tracking shot",
        "profile shot",
        "pov",
        "point-of-view",
        "point of view",
        "from behind",
        "from the far",
        "diagonal opposite",
    )
    hard_angle_terms = (
        "overhead",
        "reverse angle",
        "reverse shot",
        "low-angle",
        "low angle",
        "high-angle",
        "high angle",
        "dutch tilt",
        "bird's-eye",
        "bird's eye",
        "god's-eye",
        "god's eye",
    )
    prev_detail = any(term in prev for term in detail_terms)
    next_detail = any(term in nxt for term in detail_terms)
    prev_spatial = any(term in prev for term in spatial_setup_terms)
    next_spatial = any(term in nxt for term in spatial_setup_terms)
    prev_angle = any(term in prev for term in hard_angle_terms)
    next_angle = any(term in nxt for term in hard_angle_terms)
    if (prev_detail and next_spatial and not next_detail) or (
        next_detail and prev_spatial and not prev_detail
    ):
        return True
    if prev_angle and next_angle:
        return not any(term in prev and term in nxt for term in hard_angle_terms)
    return False


def _normalize_single_clip_storyboard(
    storyboard: Sequence[ShotBriefDescription],
    base_clip_duration_sec: int,
) -> List[ShotBriefDescription]:
    groups = [[idx] for idx in range(len(storyboard))]
    return _merge_storyboard_groups(storyboard, groups, {}, base_clip_duration_sec)


def _merge_storyboard_groups(
    storyboard: Sequence[ShotBriefDescription],
    groups: Sequence[Sequence[int]],
    reasons: Dict[tuple[int, ...], str],
    base_clip_duration_sec: int,
) -> List[ShotBriefDescription]:
    merged: List[ShotBriefDescription] = []
    for new_idx, group in enumerate(groups):
        shots = [storyboard[i] for i in group]
        duration_sec = len(shots) * base_clip_duration_sec
        source_indices: List[int] = []
        source_segments: List[str] = []
        visual_parts: List[str] = []
        audio_parts: List[str] = []
        for shot in shots:
            indices = getattr(shot, "source_clip_indices", None) or [shot.idx]
            segments = getattr(shot, "source_time_segments", None) or [
                f"{shot.idx * base_clip_duration_sec}s-"
                f"{(shot.idx + 1) * base_clip_duration_sec}s"
            ]
            source_indices.extend(int(i) for i in indices)
            source_segments.extend(str(s) for s in segments)
            segment_label = segments[0] if segments else ""
            visual_parts.append(f"{segment_label}: {shot.visual_desc}".strip())
            if shot.audio_desc:
                audio_parts.append(f"{segment_label}: {shot.audio_desc}".strip())

        if len(shots) == 1:
            visual_desc = shots[0].visual_desc
            audio_desc = shots[0].audio_desc or ""
        else:
            visual_desc = "\n".join(visual_parts)
            audio_desc = "\n".join(audio_parts)

        merged.append(
            ShotBriefDescription(
                idx=new_idx,
                is_last=new_idx == len(groups) - 1,
                cam_idx=None,
                env_idx=None,
                visual_desc=visual_desc,
                audio_desc=audio_desc,
                duration_sec=duration_sec,
                source_clip_indices=source_indices,
                source_time_segments=source_segments,
                long_shot_reason=reasons.get(tuple(group)) if len(group) > 1 else None,
                visible_character_idxs=[],
                character_state_map=None,
                env_state_map=None,
                noteworthy_state_map=None,
                noteworthy_idxs=[],
            )
        )
    return merged
