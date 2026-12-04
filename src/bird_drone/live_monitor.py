from __future__ import annotations

from statistics import mean
from typing import Any

from PIL import Image, ImageFilter, ImageStat


def analyze_frame_quality(image: Image.Image) -> dict[str, Any]:
    """Return simple capture-quality cues; these are not model-confidence scores."""
    width, height = image.size
    gray = image.convert("L")
    gray.thumbnail((320, 320))
    luminance = ImageStat.Stat(gray)
    brightness = float(luminance.mean[0])
    contrast = float(luminance.stddev[0])
    edge_detail = float(ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).stddev[0])

    flags: list[str] = []
    if width < 320 or height < 240:
        flags.append("low resolution")
    if brightness < 25:
        flags.append("very dark")
    elif brightness > 235:
        flags.append("very bright")
    if contrast < 18:
        flags.append("low contrast")
    if edge_detail < 6:
        flags.append("little visible edge detail")

    return {
        "width": int(width),
        "height": int(height),
        "brightness": brightness,
        "contrast": contrast,
        "edge_detail": edge_detail,
        "flags": flags,
    }


def smooth_class_scores(
    history: list[dict[str, float]],
    current: dict[str, float],
    window_size: int,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Average class scores over a short frame window to damp brief flicker."""
    size = max(1, int(window_size))
    frames = (list(history) + [dict(current)])[-size:]
    labels = current.keys()
    smoothed = {
        label: mean(frame.get(label, 0.0) for frame in frames)
        for label in labels
    }
    return frames, smoothed


def update_drone_votes(
    history: list[bool],
    current_label: str,
    window_size: int = 3,
) -> tuple[list[bool], int]:
    """Count raw Drone top-class predictions in the last few camera frames."""
    size = max(1, int(window_size))
    votes = (list(history) + [current_label.casefold() == "drone"])[-size:]
    return votes, sum(votes)
