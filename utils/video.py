import logging
import os
import shlex
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from requests.exceptions import RequestException, ChunkedEncodingError, ConnectionError
from urllib3.exceptions import IncompleteRead


class VideoValidationError(Exception):
    """Raised when downloaded video file is invalid or corrupted."""
    pass


def _resolve_ffmpeg_binary() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            return ffmpeg_bin
    raise RuntimeError("ffmpeg executable not found. Install imageio-ffmpeg or system ffmpeg.")


def _resolve_ffmpeg_threads(threads=None) -> int:
    raw_value = threads if threads is not None else os.environ.get("EVOMA_FFMPEG_THREADS", "2")
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ffmpeg threads must be a positive integer, got {raw_value!r}") from exc
    if value < 1:
        raise ValueError(f"ffmpeg threads must be >= 1, got {value}")
    return value


def _resolve_ffmpeg_max_parallel(max_parallel=None) -> int:
    raw_value = max_parallel if max_parallel is not None else os.environ.get("EVOMA_FFMPEG_MAX_PARALLEL", "1")
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ffmpeg max parallel must be a positive integer, got {raw_value!r}") from exc
    if value < 1:
        raise ValueError(f"ffmpeg max parallel must be >= 1, got {value}")
    return value


@contextmanager
def _ffmpeg_slot(max_parallel=None):
    """Limit ffmpeg concat processes across benchmark worker processes."""
    import fcntl

    slot_count = _resolve_ffmpeg_max_parallel(max_parallel)
    lock_dir = Path(os.environ.get("EVOMA_FFMPEG_LOCK_DIR", "/tmp/evoma_ffmpeg_concat_locks"))
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_file = None
    acquired_slot = None
    try:
        while lock_file is None:
            for slot_idx in range(slot_count):
                candidate = open(lock_dir / f"slot_{slot_idx}.lock", "w")
                try:
                    fcntl.flock(candidate.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    lock_file = candidate
                    acquired_slot = slot_idx
                    break
                except BlockingIOError:
                    candidate.close()
            if lock_file is None:
                time.sleep(0.5)
        logging.info("Acquired ffmpeg concat slot %s/%s", acquired_slot + 1, slot_count)
        yield
    finally:
        if lock_file is not None:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            finally:
                lock_file.close()


def _read_video_metadata(video_paths):
    from moviepy import VideoFileClip
    import cv2

    metadata = []
    for video_path in video_paths:
        clip = VideoFileClip(str(video_path))
        try:
            # MoviePy/ffmpeg's rounded container duration and guessed fps can
            # accumulate padding at every concat boundary. Use the video track.
            cap = cv2.VideoCapture(str(video_path))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            finally:
                cap.release()
            if fps <= 0 or frames <= 0:
                raise VideoValidationError(f"Invalid video track: {video_path}")
            metadata.append({
                "path": str(video_path),
                "size": tuple(clip.size),
                "duration": frames / fps,
                "fps": fps,
                "has_audio": bool(clip.audio),
                "audio_duration": float(clip.audio.duration or 0) if clip.audio else 0,
            })
        finally:
            clip.close()
    return metadata


def _format_ffmpeg_failure(cmd, metadata, returncode, stdout, stderr, output):
    if returncode < 0:
        reason = f"terminated by signal {-returncode}"
    else:
        reason = f"exited with returncode {returncode}"
    streams = "\n".join(
        (
            f"  - {item['path']} size={item['size'][0]}x{item['size'][1]} "
            f"duration={item['duration']:.3f}s fps={item['fps']:.3f} audio={item['has_audio']}"
        )
        for item in metadata
    )
    process_output = (stderr or stdout or "").strip()
    if not process_output:
        process_output = (
            "ffmpeg produced no stdout/stderr. This usually means the process was killed "
            "externally, for example by memory, CPU, or process limits."
        )
    command = shlex.join(cmd)
    return (
        f"ffmpeg concatenation failed for {output}: {reason}\n"
        f"Inputs:\n{streams}\n"
        f"Command:\n{command}\n"
        f"ffmpeg output:\n{process_output[-4000:]}"
    )


def concatenate_videos_with_ffmpeg(video_paths, output_path: str, threads=None, preset: str = "medium") -> str:
    video_paths = [Path(path) for path in video_paths]
    if not video_paths:
        raise ValueError("No video paths provided for concatenation")
    for video_path in video_paths:
        if not video_path.exists():
            raise FileNotFoundError(f"Video clip does not exist: {video_path}")

    metadata = _read_video_metadata(video_paths)
    target_w = max(item["size"][0] for item in metadata)
    target_h = max(item["size"][1] for item in metadata)
    target_w += target_w % 2
    target_h += target_h % 2
    fps = metadata[0]["fps"] or 24
    has_any_audio = any(item["has_audio"] for item in metadata)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_name(f".{output.name}.tmp.mp4")
    if tmp_output.exists():
        tmp_output.unlink()

    ffmpeg_threads = _resolve_ffmpeg_threads(threads)
    cmd = [
        _resolve_ffmpeg_binary(),
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel", "warning",
        "-filter_threads", str(ffmpeg_threads),
        "-filter_complex_threads", str(ffmpeg_threads),
    ]
    for item in metadata:
        cmd.extend(["-i", item["path"]])

    filters = []
    concat_inputs = []
    fps_text = f"{fps:g}"
    for idx, item in enumerate(metadata):
        filters.append(
            f"[{idx}:v:0]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"setsar=1,fps={fps_text},format=yuv420p,setpts=PTS-STARTPTS[v{idx}]"
        )
        concat_inputs.append(f"[v{idx}]")
        if has_any_audio:
            if item["has_audio"]:
                filters.append(
                    f"[{idx}:a:0]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                    f"asetpts=PTS-STARTPTS,apad,atrim=duration={item['duration']:.9f}[a{idx}]"
                )
            else:
                filters.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=44100,"
                    f"atrim=duration={item['duration']:.6f},asetpts=PTS-STARTPTS[a{idx}]"
                )
            concat_inputs.append(f"[a{idx}]")

    if has_any_audio:
        filters.append("".join(concat_inputs) + f"concat=n={len(metadata)}:v=1:a=1[vout][aout]")
    else:
        filters.append("".join(concat_inputs) + f"concat=n={len(metadata)}:v=1:a=0[vout]")

    cmd.extend(["-filter_complex", ";".join(filters), "-map", "[vout]"])
    if has_any_audio:
        cmd.extend(["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.append("-an")
    cmd.extend([
        "-c:v", "libx264",
        "-preset", preset,
        "-r", fps_text, "-fps_mode", "cfr",
        "-pix_fmt", "yuv420p",
        "-threads", str(ffmpeg_threads),
        "-movflags", "+faststart",
        "-t", f"{sum(item['duration'] for item in metadata):.9f}",
        str(tmp_output),
    ])

    try:
        logging.info(
            "Starting ffmpeg concat for %s with %s inputs, threads=%s",
            output,
            len(metadata),
            ffmpeg_threads,
        )
        with _ffmpeg_slot():
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                _format_ffmpeg_failure(cmd, metadata, proc.returncode, proc.stdout, proc.stderr, output)
            )
        if not tmp_output.exists() or tmp_output.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg did not create a valid output file: {tmp_output}")
        os.replace(tmp_output, output)
        return str(output)
    except Exception:
        if tmp_output.exists():
            tmp_output.unlink()
        raise


def validate_video_file(file_path: str) -> bool:
    """
    Validate that a video file is valid and not corrupted.
    Uses moviepy to check if the file can be read properly.
    
    Args:
        file_path: Path to the video file
        
    Returns:
        True if valid, raises VideoValidationError if invalid
    """
    if not os.path.exists(file_path):
        raise VideoValidationError(f"Video file does not exist: {file_path}")
    
    file_size = os.path.getsize(file_path)
    if file_size == 0:
        raise VideoValidationError(f"Video file is empty: {file_path}")
    
    # Use moviepy to validate the video (more reliable than ffprobe which may not be installed)
    try:
        from moviepy import VideoFileClip
        clip = VideoFileClip(file_path)
        duration = clip.duration
        clip.close()
        
        if duration is None or duration <= 0:
            raise VideoValidationError(f"Video file has no valid duration: {file_path}")
            
        logging.info(f"Video file validated: {file_path} (duration: {duration:.2f}s, size: {file_size} bytes)")
        return True
        
    except VideoValidationError:
        raise
    except Exception as e:
        raise VideoValidationError(f"Video file is corrupted or invalid: {file_path}\nError: {e}")


def _download_with_curl(url: str, save_path: str, connect_timeout: int = 30, max_time: int = 600) -> bool:
    """
    Download using curl with built-in retry and resume support.
    curl handles slow/unstable connections much better than Python requests.
    Returns True on success.
    """
    if not shutil.which("curl"):
        return False

    tmp_path = save_path + ".curl_tmp"
    cmd = [
        "curl",
        "-L",                           # follow redirects
        "-o", tmp_path,                  # output file
        "-C", "-",                       # auto-resume from partial download
        "--connect-timeout", str(connect_timeout),
        "--max-time", str(max_time),
        "--retry", "4",                  # four retries plus the initial attempt
        "--retry-max-time", str(max_time),
        "--retry-all-errors",            # retry on any error (including timeout)
        "-s", "--show-error",            # silent but show errors
        "--progress-bar",
        url,
    ]

    logging.info(f"Downloading with curl: {' '.join(cmd[:6])}...")
    # Strip certificate-path env-vars that may point to a stale/wrong
    # conda environment (e.g. another user's home directory), which
    # causes curl exit-77 "error setting certificate file".  Without
    # these overrides curl falls back to the system certificate store.
    curl_env = os.environ.copy()
    for var in ("CURL_CA_BUNDLE", "SSL_CERT_FILE", "SSL_CERT_DIR"):
        curl_env.pop(var, None)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=max_time + 60, env=curl_env)

    if result.returncode != 0:
        logging.warning(f"curl failed (exit {result.returncode}): {result.stderr.strip()}")
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return False

    if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
        logging.warning("curl produced empty file")
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return False

    os.replace(tmp_path, save_path)
    return True


def _download_with_requests_resumable(url: str, save_path: str, max_retries: int = 5) -> None:
    """
    Download using requests with HTTP Range-based resume.
    On each failure, resumes from the bytes already written instead of
    starting over.
    """
    tmp_path = save_path + ".part"
    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            # Determine how many bytes we already have
            existing_size = 0
            if os.path.exists(tmp_path):
                existing_size = os.path.getsize(tmp_path)

            headers = {"Connection": "close"}
            if existing_size > 0:
                headers["Range"] = f"bytes={existing_size}-"
                logging.info(
                    f"Resuming download from byte {existing_size} "
                    f"(attempt {attempt}/{max_retries})"
                )
            else:
                logging.info(f"Starting download (attempt {attempt}/{max_retries})")

            response = requests.get(
                url,
                stream=True,
                timeout=(30, 120),   # shorter read timeout per-chunk to fail fast
                headers=headers,
            )

            # 416 = Range Not Satisfiable → file is probably already complete
            if response.status_code == 416:
                logging.info("Server says range not satisfiable; file may be complete.")
                break

            response.raise_for_status()

            # Determine total size
            if response.status_code == 206:
                # Partial content — server supports Range
                content_range = response.headers.get("Content-Range", "")
                # Format: "bytes 12345-67890/123456"
                if "/" in content_range:
                    total_size = int(content_range.rsplit("/", 1)[1])
                else:
                    total_size = existing_size + int(
                        response.headers.get("content-length", 0)
                    )
                mode = "ab"  # append
            else:
                # Server doesn't support Range, start from scratch
                total_size = int(response.headers.get("content-length", 0))
                existing_size = 0
                mode = "wb"

            downloaded_in_chunk = 0
            with open(tmp_path, mode) as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded_in_chunk += len(chunk)

            current_size = existing_size + downloaded_in_chunk

            if total_size > 0 and current_size < total_size:
                raise IncompleteRead(current_size, total_size - current_size)

            # Download looks complete
            logging.info(f"Download complete: {current_size} bytes")
            break

        except Exception as e:
            last_error = e
            logging.warning(
                f"Download attempt {attempt}/{max_retries} failed: {e}"
            )
            if attempt < max_retries:
                wait = min(2 ** attempt, 30)
                logging.info(f"Retrying in {wait}s …")
                time.sleep(wait)
    else:
        # All retries exhausted
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise RuntimeError(
            f"Download failed after {max_retries} attempts. Last error: {last_error}"
        )

    # Move .part → final path
    if os.path.exists(tmp_path):
        os.replace(tmp_path, save_path)


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type((VideoValidationError,)),
    reraise=True,
    before_sleep=lambda retry_state: logging.warning(
        f"Video validation failed, re-downloading in "
        f"{retry_state.next_action.sleep} seconds... "
        f"(attempt {retry_state.attempt_number}/5)"
    ),
)
def download_video(url, save_path):
    """
    Download a video with robust retry/resume logic.

    Strategy:
        1. Try curl first (best at handling slow/unstable connections,
           built-in resume & retry).
        2. Fall back to requests with HTTP Range resume.
        3. Validate the downloaded file with moviepy.
    """
    logging.info(f"Downloading video from {url} to {save_path}")

    # Remove any stale partial files from a previous curl attempt
    for suffix in (".curl_tmp",):
        stale = save_path + suffix
        if os.path.exists(stale):
            os.remove(stale)

    success = False

    # Strategy 1: curl (handles slow networks much better)
    try:
        success = _download_with_curl(url, save_path)
    except Exception as e:
        logging.warning(f"curl download raised exception: {e}")

    # Strategy 2: requests with Range-resume
    if not success:
        logging.info("Falling back to requests-based resumable download…")
        try:
            _download_with_requests_resumable(url, save_path)
            success = True
        except Exception as e:
            logging.error(f"Requests download also failed: {e}")
            if os.path.exists(save_path):
                try:
                    os.remove(save_path)
                except OSError:
                    pass
            raise

    # Validate
    try:
        validate_video_file(save_path)
    except VideoValidationError:
        # Remove bad file so the outer @retry can re-download cleanly
        if os.path.exists(save_path):
            try:
                os.remove(save_path)
            except OSError:
                pass
        raise

    logging.info(f"Video downloaded & validated: {save_path}")


def create_video_with_reference_panel(
    final_video_path: str,
    shot_video_paths: dict,
    shot_indices: list,
    working_dir: str,
    output_path: str,
    ref_panel_width_ratio: float = 0.25,
) -> str:
    """Create a version of the final video with I2V reference images displayed
    in a side panel. For each shot, the first-frame reference images from
    ``first_frame_selector_output.json`` are stacked vertically on the left.

    Parameters
    ----------
    final_video_path : str
        Path to the original concatenated final video.
    shot_video_paths : dict
        Mapping from shot index to its video file path (used to get per-shot
        duration).
    shot_indices : list
        Ordered list of shot indices matching the concatenation order.
    working_dir : str
        Pipeline working directory that contains ``shots/<idx>/``.
    output_path : str
        Where to write the new video.
    ref_panel_width_ratio : float
        Width of the reference panel as a fraction of the original video
        width (default 0.25 -> 25 %). The output canvas is therefore
        ``(1 + ratio) * video_w`` wide.

    Returns
    -------
    str
        Path to the output video.
    """
    import json
    import numpy as np
    from PIL import Image as PILImage
    from moviepy import (
        VideoFileClip,
        ImageClip,
        CompositeVideoClip,
    )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_name(f".{output.name}.tmp.mp4")
    if tmp_output.exists():
        tmp_output.unlink()

    main_clip = None
    composite = None
    ffmpeg_threads = _resolve_ffmpeg_threads()

    try:
        main_clip = VideoFileClip(final_video_path)
        video_w, video_h = main_clip.size

        panel_w = int(video_w * ref_panel_width_ratio)
        canvas_w = video_w + panel_w

        def _load_ref_images(selector_path: str) -> list:
            paths: list = []
            if not os.path.exists(selector_path):
                return paths
            with open(selector_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for img_path, _text in data.get(
                "reference_image_path_and_text_pairs", []
            ):
                resolved = _resolve_ref_image_path(img_path, working_dir)
                if resolved:
                    paths.append(resolved)
            return paths

        # -- Collect per-shot reference images and durations --
        # Each element: (duration, reference_panel_img)
        shot_panels = []

        for shot_idx in shot_indices:
            # Get shot duration from its individual video
            shot_path = shot_video_paths.get(shot_idx)
            if shot_path and os.path.exists(shot_path):
                sc = VideoFileClip(shot_path)
                try:
                    duration = sc.duration
                finally:
                    sc.close()
            else:
                duration = 5.0  # fallback

            shot_dir = os.path.join(working_dir, "shots", str(shot_idx))
            first_frame_selector = os.path.join(shot_dir, "first_frame_selector_output.json")

            first_frame_refs = _load_ref_images(first_frame_selector)

            ref_panel = _build_ref_panel(
                first_frame_refs, panel_w, video_h, shot_idx,
                header_label=f"Shot {shot_idx} · first-frame refs",
                empty_label="No refs",
            )
            shot_panels.append((duration, ref_panel))

        # -- Build per-shot ImageClips on both sides --
        panel_clips = []
        t = 0.0
        for duration, ref_img in shot_panels:
            ref_arr = np.array(ref_img)
            ref_clip = (
                ImageClip(ref_arr)
                .with_duration(duration)
                .with_start(t)
                .with_position((0, 0))
            )
            panel_clips.append(ref_clip)
            t += duration

        # Position the main clip to the right of the reference panel.
        main_positioned = main_clip.with_position((panel_w, 0))

        composite = CompositeVideoClip(
            [main_positioned] + panel_clips,
            size=(canvas_w, video_h),
        )
        logging.info(
            "Starting ffmpeg reference panel export for %s with threads=%s",
            output,
            ffmpeg_threads,
        )
        with _ffmpeg_slot():
            composite.write_videofile(
                str(tmp_output),
                codec="libx264",
                preset="medium",
                threads=ffmpeg_threads,
                ffmpeg_params=[
                    "-filter_threads", str(ffmpeg_threads),
                    "-filter_complex_threads", str(ffmpeg_threads),
                    "-movflags", "+faststart",
                ],
            )
        if not tmp_output.exists() or tmp_output.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg did not create a valid output file: {tmp_output}")
        validate_video_file(str(tmp_output))
        os.replace(tmp_output, output)
    except Exception:
        if tmp_output.exists():
            tmp_output.unlink()
        raise
    finally:
        if composite is not None:
            composite.close()
        if main_clip is not None:
            main_clip.close()

    logging.info(f"Video with reference panel saved to {output_path}")
    return output_path


def _resolve_ref_image_path(img_path: str, working_dir: str) -> str | None:
    """Resolve a reference image path stored in selector output JSON.

    Stored paths may be relative to the project root (e.g.
    ``outputs/example_run/agentic_memory/...``) while ``working_dir``
    is the absolute path ``…/outputs/example_run``.  We try
    progressively higher ancestors of ``working_dir`` until the file is
    found.
    """
    if os.path.isabs(img_path) and os.path.exists(img_path):
        return img_path

    # Try each ancestor of working_dir as a potential base
    base = working_dir
    while True:
        candidate = os.path.join(base, img_path)
        if os.path.exists(candidate):
            return candidate
        parent = os.path.dirname(base)
        if parent == base:
            break
        base = parent

    logging.warning(f"Reference image not found: {img_path}")
    return None


def _build_ref_panel(
    ref_image_paths: list,
    panel_w: int,
    panel_h: int,
    shot_idx: int,
    header_label: str = None,
    empty_label: str = "No refs",
) -> 'PILImage.Image':
    """Stack reference images vertically into a panel of size
    (panel_w, panel_h).  A header with ``header_label`` is drawn at the
    top (defaults to ``"Shot <idx> refs"`` when not given).  If there
    are no reference images, ``empty_label`` is drawn below the header.
    """
    from PIL import Image as PILImage, ImageDraw, ImageFont

    bg_color = (30, 30, 30)
    panel = PILImage.new("RGB", (panel_w, panel_h), bg_color)
    draw = ImageDraw.Draw(panel)

    # Header
    header_h = 32
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except (IOError, OSError):
        font = ImageFont.load_default()
    draw.rectangle([(0, 0), (panel_w, header_h)], fill=(50, 50, 50))
    label = header_label if header_label is not None else f"Shot {shot_idx} refs"
    draw.text((8, 7), label, fill=(220, 220, 220), font=font)

    if not ref_image_paths:
        draw.text(
            (8, header_h + 20), empty_label, fill=(150, 150, 150), font=font,
        )
        return panel

    # Available height for images
    avail_h = panel_h - header_h - 4  # small padding
    n = len(ref_image_paths)
    gap = 4
    per_img_h = (avail_h - gap * (n - 1)) // n

    y = header_h + 2
    for img_path in ref_image_paths:
        try:
            img = PILImage.open(img_path).convert("RGB")
            # Scale to fit panel_w x per_img_h while keeping aspect ratio
            iw, ih = img.size
            scale = min(panel_w / iw, per_img_h / ih)
            new_w = int(iw * scale)
            new_h = int(ih * scale)
            img = img.resize((new_w, new_h), PILImage.LANCZOS)
            # Center horizontally
            x_offset = (panel_w - new_w) // 2
            panel.paste(img, (x_offset, y))
            y += new_h + gap
        except Exception as e:
            logging.warning(f"Failed to load ref image {img_path}: {e}")
            y += per_img_h + gap

    return panel
