"""Output paths and resume fingerprints for video prompt compilation."""

from pathlib import Path

PROMPT_ONLY_VERSION = "prompt_only_v1"
PROMPT_ONLY_MODE = "prompt_only"
FULL_MODE = "full"  # Historical configuration label kept for import compatibility.


def quality_mode(config):
    """Return the fixed generation mode for callers of the former selector."""
    return PROMPT_ONLY_MODE


def quality_enabled(config):
    return True


def output_directory(directory, config):
    return str(Path(directory) / PROMPT_ONLY_VERSION)


def public_config(value):
    """Build the configuration fingerprint used in existing generation manifests."""
    settings = _redact_config(value)
    if isinstance(settings, dict):
        # Earlier presets included the compiler settings in their resume fingerprint.
        # Keep the exact historical shorthand when resuming with such a config.
        if settings.get("quality_pipeline") != {"enabled": True}:
            settings["quality_pipeline"] = {"enabled": True, "mode": PROMPT_ONLY_MODE}
    return settings


def _redact_config(value):
    if isinstance(value, dict):
        return {
            k: _redact_config(v)
            for k, v in value.items()
            if k != "rate_limiter"
            and not any(
                s in k.lower()
                for s in ("api_key", "access_token", "password", "secret")
            )
        }
    if isinstance(value, list):
        return [_redact_config(v) for v in value]
    return value
