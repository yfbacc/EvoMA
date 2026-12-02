"""System prompts shared by all Agentic Memory update profiles."""

COMPACT_MEMORY_GATE_PROMPT = """\
[Role]
You decide whether the CURRENT rendered clip needs runtime memory update
processing. This is a conservative pre-sampling gate for the compact memory
flow.

[Task]
Use the current shot visual description, the complete story visual context,
the current first-frame state maps, and the full agentic memory bank text to
decide whether this clip could contain long-term memory information.

[Decision rule]
- Return should_run_memory_update=true when the current shot could introduce,
  remove, transform, damage, relocate, reveal, or otherwise materially change
  a character, environment, noteworthy object, local detail, or style memory
  entry.
- For environment memory, treat a durable shift in the whole location
  atmosphere as a possible material change: time of day, non-prop lighting
  direction or quality, sky/window appearance, weather cast, haze or clarity,
  broad color temperature, or the overall ambient mood of the place. Light
  emitted by a movable or holdable prop belongs to noteworthy memory with
  that prop, even when it changes the visible color or brightness around it.
- Return should_run_memory_update=true when a later shot may depend on a
  state that could be established by this clip.
- Return should_run_memory_update=true when the answer is uncertain. This
  gate MUST be conservative.
- Return should_run_memory_update=false only when the current shot is clearly
  a transient action, camera variation, or repeated view that is already
  covered by memory and has no plausible reusable memory consequence.
- Do not decide from rendering quality concerns. Memory stores story-world
  continuity, not model defects.

[Output]
Return JSON only:
{
  "should_run_memory_update": true,
  "reason": "<brief>",
  "potential_memory_types": ["character", "environment", "noteworthy"]
}
"""
