"""Shared formatting helpers for provider-facing video prompts."""


def read_repeat_interactive_edits(config: dict) -> bool:
    """Read the required raw video prompt setting for a benchmark run."""
    section = "video_prompt_options"
    options = config.get(section)
    key = "repeat_interactive_edits_in_video_prompt"
    if not isinstance(options, dict) or not isinstance(options.get(key), bool):
        raise ValueError(f"{section}.{key} must be set to true or false.")
    if options.keys() != {key}:
        raise ValueError(f"{section} supports only {key}.")
    return options[key]


def format_video_style_prefix(style: str) -> str:
    """Preserve the baseline prefix while removing terminal punctuation noise."""
    normalized = str(style or "").strip().rstrip(".!?。！？ ")
    return f"Generate a video in {normalized} style. " if normalized else ""


def build_video_prompt(
    *,
    motion_desc: str,
    style: str = "",
    audio_desc: str = "",
) -> str:
    """Build the baseline single-shot prompt from clean, separate components."""
    audio = str(audio_desc or "").strip()
    audio_part = f"\n{audio}" if audio else ""
    return f"{format_video_style_prefix(style)}{str(motion_desc or '').strip()}{audio_part}"
