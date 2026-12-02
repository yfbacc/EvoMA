"""Runtime renderers for Agentic Memory system prompts."""

_WRITER_LONG_SHOT_CONTEXT = """
[Benchmark long-shot context]
Some generated shots may represent multiple original benchmark time segments,
for example source_time_segments=["0s-5s", "5s-10s"] or
["0s-5s", "5s-10s", "10s-15s"] in story_visual_context. These segments are
time-source markers, not cuts, scene resets, or new storyboard shots. Read the
per-second evidence as one continuous generated shot in chronological order.
Memory updates should describe stable, reusable, story-supported completed
states, not brief in-shot poses, transitional motion, or intermediate states
that only exist while the long shot is still unfolding.
"""

_VERIFIER_LONG_SHOT_CONTEXT = """- Some generated shots may represent multiple original benchmark time
  segments. Treat source_time_segments in story_visual_context as time-source
  markers only, not cuts or scene resets. Verify source frames as evidence from
  one continuous shot, and approve only stable, reusable, story-supported
  completed states rather than transient in-shot poses or intermediate motion.
"""


def _apply_long_shot_prompt_policy(prompt: str, enabled: bool, role: str) -> str:
    """Inject benchmark long-shot guidance only for actual merged shots."""
    if not enabled:
        return prompt
    if role == "writer":
        return prompt.replace(
            "\n[Available actions]\n",
            _WRITER_LONG_SHOT_CONTEXT + "\n[Available actions]\n",
        )
    if role == "verifier":
        return prompt.replace(
            "- No-evidence rule: the user message states how many source frames are\n",
            _VERIFIER_LONG_SHOT_CONTEXT
            + "- No-evidence rule: the user message states how many source frames are\n",
        )
    return prompt


_INTERACTIVE_REVEALED_CONTEXT_POLICY = """\
[Available story context]
- The story_visual_context contains the story information currently available
  to this memory stage: earlier clips, the current rendered clip, and the next
  clip when one is available.
- Use this context to identify durable story-world changes, important
  character/environment/object continuity, and entities that should be written
  to memory when the current visual evidence supports them.
- The next clip is available so this stage can judge whether a visible change
  from the current clip needs to be preserved for the next generated shot. If
  the next clip depends on a changed character, environment, or object state,
  propose or verify a memory update when the current visual evidence supports
  that state.
- Clips after the next clip may not be included yet. Do NOT treat missing later
  clips as evidence that the story has ended, that no later state will matter,
  or that no later reverse action may occur.
- Do NOT infer, summarize, or rely on story content outside the provided
  story_visual_context.
"""

_INTERACTIVE_RETRIEVER_EDIT_POLICY = """\
[Interactive edit instructions]
- The user message may include interactive_user_edits_for_next_shot. These edit
  instructions apply to the NEXT clip only in this planning call.
- When an edit conflicts with older memory state text, stale reference
  appearance, or next_shot_visual_desc wording, the edit instruction MUST take
  priority for selecting first-frame references for the edited attribute.
- Preserve valid identity, physical layout, and unrelated continuity that the
  edit does not change. Do NOT modify prior shots or rewrite narrative text.
- Do NOT invent unavailable memory indices or state_idx values. If memory lacks
  the exact edited state, select the closest valid existing reference and note
  the limitation briefly in notes.
"""

_INTERACTIVE_WRITER_EDIT_POLICY = """\
[Interactive current-shot edits]
- In interactive mode, the current-shot payload may contain `user_edits`.
  These are only the new user edits whose apply_before_shot_idx equals the
  CURRENT clip index. They become effective now and contain neither earlier
  edit events nor future edits. Previously established continuity may still
  appear in the current visual description and memory.
- Treat `user_edits` as the authoritative semantic intent for every edited
  attribute. When an edit conflicts with stale current_state_selections,
  existing memory state text, memory reference appearance, or older visual
  wording, follow the edit for that attribute. Preserve unrelated identity,
  layout, and continuity.
- Do not return KEEP merely because the selected first-frame memory reference
  still shows the pre-edit state. Use the edit to interpret the current-clip
  frames and, when the rendered clip shows or reasonably supports the edited
  state, WRITE the durable edited state to memory.
- The edit establishes intended continuity but does not fabricate visual
  evidence. If an edited subject is not visible enough to support a write,
  do not cite nonexistent evidence; the active edit remains authoritative in
  later interactive shots until superseded by a newer edit.
"""

def _apply_interactive_story_context_prompt_policy(
    prompt: str,
    enabled: bool,
) -> str:
    if not enabled:
        return prompt
    prompt = prompt.replace(
        "the complete story visual context",
        "the available story visual context",
    )
    replacements = {
        "- Return should_run_memory_update=true when a later shot may depend on a\n"
        "  state that could be established by this clip.":
        "- Return should_run_memory_update=true when the available story context\n"
        "  indicates this clip may establish a state that the next clip or other\n"
        "  available continuity needs.",

        "story makes that entity relevant for future continuity":
        "available story makes that entity relevant to the current clip, the next\n"
        "               clip, or other available continuity",

        "story context makes\n"
        "  that entity relevant for future continuity":
        "available story context makes\n"
        "  that entity relevant to the current clip, the next clip, or other\n"
        "  available continuity",

        "retire an entry from future shots":
        "retire an entry from available continuity planning",

        "new state that later shots may need to reference":
        "new state that the next clip or other available continuity may need to\n"
        "  reference",

        "condition that future shots should preserve":
        "condition that the next clip or other available continuity should preserve",

        "future\nenvironment references should preserve":
        "available\nenvironment continuity should preserve",

        "future\n"
        "  environment references should preserve":
        "available\n"
        "  environment continuity should preserve",

        "future environment references must show":
        "available environment continuity should preserve",

        "future background continuity":
        "available background continuity",

        "future reference state":
        "available reference state",

        "future\nreference state":
        "available\nreference state",

        "future\n"
        "  reference state":
        "available\n"
        "  reference state",

        "reusable in later shots":
        "reusable for the next clip or other\n"
        "  available continuity",

        "defines the place for later shots":
        "defines the place for the next clip or other available continuity",

        "if later shots do not name the change explicitly":
        "even if the next clip or other available context does not name the change\n"
        "  explicitly",

        "does\n    not require a later shot to name the state again":
        "does\n    not require the next clip or other available context to name the state again",

        "Direct future script mention is NOT required when the current script":
        "Direct next-clip mention is NOT required when the current available script",

        "summarize future states or later transformations":
        "summarize unrevealed states or later transformations",

        "summarize future states":
        "summarize unrevealed states",

        "the object's future damage, contents changes":
        "the object's unrevealed damage, contents changes",

        "It MUST NOT be the future state_N that\n"
        "  will be created if the proposal is approved.":
        "It MUST NOT be the new state_N that\n"
        "  will be created if the proposal is approved.",
    }
    for old, new in replacements.items():
        prompt = prompt.replace(old, new)
    insertion = f"\n{_INTERACTIVE_REVEALED_CONTEXT_POLICY}"
    anchor = "\n[Output]\nReturn JSON only:"
    if anchor in prompt:
        return prompt.replace(anchor, f"{insertion}{anchor}")
    if prompt.endswith("\n"):
        return f"{prompt}{insertion}"
    return f"{prompt}\n{insertion}"


def _apply_interactive_edit_prompt_policy(prompt: str, enabled: bool) -> str:
    if not enabled:
        return prompt
    return prompt.replace("[Rules]\n", _INTERACTIVE_RETRIEVER_EDIT_POLICY + "\n[Rules]\n")


def _apply_interactive_writer_edit_prompt_policy(
    prompt: str,
    enabled: bool,
) -> str:
    """Add current-shot edit precedence without changing non-interactive ABI."""
    if not enabled:
        return prompt
    for anchor in (
        "\n[State selections]\n",
        "\n[State maps]\n",
        "\n[Available actions]\n",
    ):
        if anchor in prompt:
            return prompt.replace(
                anchor,
                f"\n{_INTERACTIVE_WRITER_EDIT_POLICY}{anchor}",
                1,
            )
    return f"{prompt.rstrip()}\n\n{_INTERACTIVE_WRITER_EDIT_POLICY}"
