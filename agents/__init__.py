"""Agents for planning scripts, generating references and rendering shots."""

from importlib import import_module

_MODULES = {
    "StoryboardArtist": ".storyboard_artist",
    "StyleAnchorExtractor": ".style_anchor_extractor",
    "CharacterExtractor": ".character_extractor",
    "CharacterPortraitsGenerator": ".character_portraits_generator",
    "EnvironmentExtractor": ".environment_extractor",
    "EnvironmentImageGenerator": ".environment_image_generator",
    "ReferenceImageSelector": ".reference_image_selector",
    "NoteworthyExtractor": ".noteworthy_extractor",
    "NoteworthyImageGenerator": ".noteworthy_image_generator",
    "VideoPromptSafetyRewriter": ".video_prompt_safety_rewriter",
}

__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module(_MODULES[name], __name__), name)
    globals()[name] = value
    return value
