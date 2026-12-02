"""Align generated clips to the script without discarding their ending action."""

import math
import os
from pathlib import Path
import subprocess

import cv2

from utils.video import _read_video_metadata, _resolve_ffmpeg_binary, _resolve_ffmpeg_threads


def normalize_shot_duration(path, duration_sec, fps=24):
    """Retime the full clip and audio, then encode an exact CFR frame budget.

    Idempotent for already aligned clips. The original is replaced only after
    successful encoding and frame-count validation.
    """
    duration = float(duration_sec)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Shot duration must be positive and finite")
    target_frames = round(duration * fps)
    if target_frames <= 0 or abs(target_frames / fps - duration) > 1e-6:
        raise ValueError("Shot duration must fit the output frame grid")
    path = Path(path)
    info = _read_video_metadata([path])[0]
    source_duration = info["duration"]
    if not math.isfinite(source_duration) or source_duration <= 0:
        raise ValueError("Invalid source video duration")
    report = {"source_duration_sec": source_duration, "target_duration_sec": duration,
              "output_fps": fps, "retimed": False}
    audio_aligned = not info["has_audio"] or abs(info["audio_duration"] - duration) < 1e-3
    if abs(source_duration - duration) < 1e-6 and abs(info["fps"] - fps) < 1e-6 and audio_aligned:
        return report

    ratio = duration / source_duration
    tmp = path.with_name(f".{path.stem}.timed.mp4")
    threads = str(_resolve_ffmpeg_threads())
    cmd = [_resolve_ffmpeg_binary(), "-y", "-nostdin", "-loglevel", "error",
           "-filter_threads", threads, "-i", str(path), "-map", "0:v:0",
           "-vf", f"setpts=(PTS-STARTPTS)*{ratio:.12f},fps={fps},"
           f"tpad=stop_mode=clone:stop_duration=1,trim=end_frame={target_frames},setpts=PTS-STARTPTS",
           "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
           "-threads", threads, "-r", str(fps), "-fps_mode", "cfr"]
    if info["has_audio"]:
        speed = 1 / ratio
        tempo = []
        while speed > 2:
            tempo.append("atempo=2")
            speed /= 2
        while speed < .5:
            tempo.append("atempo=0.5")
            speed *= 2
        tempo.append(f"atempo={speed:.12f}")
        cmd += ["-map", "0:a:0", "-af", "asetpts=PTS-STARTPTS," + ",".join(tempo)
                + f",apad,atrim=duration={duration:.9f},asetpts=PTS-STARTPTS",
                "-c:a", "aac"]
    else:
        cmd += ["-an"]
    cmd += ["-t", f"{duration:.9f}", "-movflags", "+faststart", str(tmp)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        cap = cv2.VideoCapture(str(tmp))
        try:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            actual_fps = cap.get(cv2.CAP_PROP_FPS)
            if count != target_frames or abs(actual_fps - fps) > 1e-6:
                raise RuntimeError(f"Normalized clip has {count} frames at {actual_fps} fps; expected {target_frames} at {fps}")
        finally:
            cap.release()
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    report["retimed"] = True
    return report
