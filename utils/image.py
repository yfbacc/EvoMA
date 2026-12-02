import logging
import requests
import base64
import mimetypes
from typing import List, Optional, Tuple
from tenacity import retry, stop_after_attempt, wait_exponential
from io import BytesIO
import cv2
from PIL import Image as PILImage, ImageOps


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    reraise=True,
)
def download_image(url, save_path):
    try:
        logging.info(f"Downloading image from {url} to {save_path}")

        response = requests.get(url, stream=True, timeout=(10, 120))
        response.raise_for_status() # Check for HTTP errors

        with open(save_path, 'wb') as file:
            for chunk in response.iter_content(chunk_size=1024):
                file.write(chunk)
        logging.info(f"Image downloaded successfully to {save_path}")

    except Exception as e:
        logging.error(f"Error downloading image: {e}")
        raise e


def image_path_to_b64(image_path, mime: bool = True) -> str:
    with open(image_path, 'rb') as image_file:
        b64 = base64.b64encode(image_file.read()).decode('utf-8')

    if mime:
        mime_type, _ = mimetypes.guess_type(image_path)
        if mime_type is None:
            mime_type = 'application/octet-stream'
        return f"data:{mime_type};base64,{b64}"

    return b64


def pil_to_b64(image, mime: bool = True) -> str:
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    b64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

    if mime:
        return f"data:image/png;base64,{b64}"

    return b64


def save_base64_image(b64_string, save_path):
    # If the base64 string has a data URL prefix, remove it
    if ',' in b64_string:
        b64_string = b64_string.split(',')[1]

    with open(save_path, 'wb') as image_file:
        image_file.write(base64.b64decode(b64_string))


# ---------------------------------------------------------------------------
# Mosaic / collage utilities
# ---------------------------------------------------------------------------

# Position labels used to describe sub-image locations within a mosaic panel
MOSAIC_POSITION_LABELS = {
    1: ["(the full image)"],
    2: ["(left half)", "(right half)"],
    3: ["(top-left)", "(top-right)", "(bottom-left)"],
    4: ["(top-left)", "(top-right)", "(bottom-left)", "(bottom-right)"],
}

MOSAIC_LAYOUT_DESCRIPTIONS = {
    1: "",
    2: " arranged side by side",
    3: " arranged in a 2×2 grid (bottom-right is empty)",
    4: " arranged in a 2×2 grid",
}


def _infer_source_aspect(image_paths: List[str], fallback: float = 1.0) -> float:
    """Return mean (width / height) over readable images; ``fallback`` if none."""
    ratios: List[float] = []
    for p in image_paths:
        try:
            with PILImage.open(p) as im:
                w, h = im.size
            if h > 0:
                ratios.append(w / h)
        except Exception:
            continue
    return sum(ratios) / len(ratios) if ratios else fallback


def _letterbox_into(
    img: "PILImage.Image",
    size: Tuple[int, int],
    bg: Tuple[int, int, int] = (0, 0, 0),
) -> "PILImage.Image":
    """Scale ``img`` to fit into ``size`` preserving aspect, then pad with ``bg``.

    Uses ``ImageOps.contain`` (LANCZOS) so the result is never distorted; any
    unused area becomes a letterbox / pillarbox band in ``bg`` colour.
    """
    contained = ImageOps.contain(img, size, method=PILImage.Resampling.LANCZOS)
    cell = PILImage.new("RGB", size, bg)
    ox = (size[0] - contained.width) // 2
    oy = (size[1] - contained.height) // 2
    cell.paste(contained, (ox, oy))
    return cell


def create_mosaic_image(
    image_paths: List[str],
    output_path: str,
    panel_size: Optional[tuple] = None,
    header_label: str = None,
    header_height: int = 64,
    cell_long_edge: int = 512,
) -> None:
    """Create a mosaic panel from 1-4 images and save to *output_path*.

    Layouts:
      1 image  → full panel
      2 images → side by side (left | right)
      3 images → 2×2 grid with bottom-right cell grey
      4 images → 2×2 grid

    Aspect handling:
      - Cell aspect ratio is derived from the input images (mean ``w/h``).
      - The overall panel size adapts to ``cell_long_edge`` × layout so that
        each cell matches the source aspect as closely as possible.
      - Every sub-image is fit with ``ImageOps.contain`` and letterboxed on a
        black background, so no image is stretched or cropped and all cells
        share the exact same ``(cell_w, cell_h)`` dimensions.
      - If ``panel_size`` is supplied the final body is letterboxed into it
        (kept for backward compatibility); otherwise the panel size is chosen
        automatically.

    If ``header_label`` is provided, a black banner strip of
    ``header_height`` pixels is drawn at the top of the panel with the label
    rendered in white — this helps the image-generation model unambiguously
    identify which panel it is looking at (e.g. "Image 0", "Image 1"),
    since most multimodal APIs do not visually annotate image order.
    """
    n = len(image_paths)
    if n < 1 or n > 4:
        raise ValueError(f"Mosaic supports 1–4 images, got {n}")

    # Cell dimensions matching the mean source aspect ratio.
    src_aspect = _infer_source_aspect(image_paths)
    if src_aspect >= 1.0:
        cell_w = cell_long_edge
        cell_h = max(1, int(round(cell_long_edge / src_aspect)))
    else:
        cell_h = cell_long_edge
        cell_w = max(1, int(round(cell_long_edge * src_aspect)))

    # Layout → body dimensions and per-cell offsets.
    if n == 1:
        body_w, body_h = cell_w, cell_h
        cell_positions = [(0, 0)]
    elif n == 2:
        body_w, body_h = cell_w * 2, cell_h
        cell_positions = [(0, 0), (cell_w, 0)]
    elif n == 3:
        body_w, body_h = cell_w * 2, cell_h * 2
        cell_positions = [(0, 0), (cell_w, 0), (0, cell_h)]
    else:  # n == 4
        body_w, body_h = cell_w * 2, cell_h * 2
        cell_positions = [(0, 0), (cell_w, 0), (0, cell_h), (cell_w, cell_h)]

    # Compose body: each sub-image letterboxed into a uniform cell; missing
    # grid slots (n==3) stay grey.
    body = PILImage.new("RGB", (body_w, body_h), (128, 128, 128))
    for i, path in enumerate(image_paths):
        try:
            sub = PILImage.open(path).convert("RGB")
        except Exception:
            continue
        cell = _letterbox_into(sub, (cell_w, cell_h))
        body.paste(cell, cell_positions[i])

    # Backward compatibility: if the caller forced ``panel_size``, letterbox
    # the body into that canvas instead of using the auto-derived dimensions.
    has_header = bool(header_label)
    if panel_size is not None:
        target_w, target_h = panel_size
        body_target = (target_w, target_h - header_height) if has_header else (target_w, target_h)
        body = _letterbox_into(body, body_target)
        body_w, body_h = body_target

    if has_header:
        from PIL import ImageDraw, ImageFont
        mosaic = PILImage.new("RGB", (body_w, body_h + header_height), (0, 0, 0))
        mosaic.paste(body, (0, header_height))
        draw = ImageDraw.Draw(mosaic)
        # Try a handful of common font paths; fall back to PIL default.
        font = None
        font_size = max(24, int(header_height * 0.6))
        for fp in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ):
            try:
                font = ImageFont.truetype(fp, font_size)
                break
            except (OSError, IOError):
                continue
        if font is None:
            font = ImageFont.load_default()
        # Center the label horizontally in the banner
        try:
            bbox = draw.textbbox((0, 0), header_label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except AttributeError:
            tw, th = draw.textsize(header_label, font=font)
        tx = (body_w - tw) // 2
        ty = max(0, (header_height - th) // 2)
        draw.text((tx, ty), header_label, fill=(255, 255, 255), font=font)
        mosaic.save(output_path)
    else:
        body.save(output_path)
