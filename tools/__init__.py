"""WaveSpeed backends used in EvoMA and its generation experiments."""

from importlib import import_module

_BACKENDS = {
    "ImageGeneratorGptImage25WavespeedAPI": "image_generator_gpt_image_25_wavespeed_api",
    "ImageGeneratorGptImage2WavespeedAPI": "image_generator_gpt_image_2_wavespeed_api",
    "VideoGeneratorKlingTurboWavespeedAPI": "video_generator_kling_turbo_wavespeed_api",
    "VideoGeneratorKlingV30ProWavespeedAPI": "video_generator_kling_v30_pro_wavespeed_api",
    "VideoGeneratorMiniMaxH3WavespeedAPI": "video_generator_minimax_h3_wavespeed_api",
    "VideoGeneratorSeedance20WavespeedAPI": "video_generator_seedance_20_wavespeed_api",
    "VideoGeneratorWan21WavespeedAPI": "video_generator_wan21_wavespeed_api",
    "VideoGeneratorWan22WavespeedAPI": "video_generator_wan22_wavespeed_api",
}

__all__ = list(_BACKENDS)


def __getattr__(name):
    if name not in _BACKENDS:
        raise AttributeError(name)
    backend = getattr(import_module(f".{_BACKENDS[name]}", __name__), name)
    globals()[name] = backend
    return backend
