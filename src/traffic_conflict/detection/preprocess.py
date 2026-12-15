"""Frame extraction, resizing and video preprocessing."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..utils.config import default_video_setting


def resize_frame(frame: np.ndarray, target_width: int | None = None) -> np.ndarray:
    """Resize a BGR frame proportionally to `target_width` (defaults to config video.resize_width) if wider."""
    if target_width is None:
        target_width = int(default_video_setting("resize_width", 1280))
    if frame is None or frame.size == 0 or target_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame
    scale = target_width / float(w)
    new_h = max(1, round(h * scale))
    return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)


def extract_frames(video_path: str, out_dir: str, stride: int = 1,
                   max_frames: int | None = None, target_width: int | None = None) -> list[str]:
    """Extract frames from `video_path` into `out_dir` as PNG files and return their paths."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    stride = max(1, int(stride))
    saved: list[str] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                if target_width is not None:
                    frame = resize_frame(frame, target_width)
                out_file = dest / f"frame_{idx:06d}.png"
                cv2.imwrite(str(out_file), frame)
                saved.append(str(out_file))
                if max_frames is not None and len(saved) >= max_frames:
                    break
            idx += 1
    finally:
        cap.release()
    return saved


def is_ego_mount_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    frame_w: int,
    frame_h: int,
    cls_name: str | None = None,
    *,
    bottom_edge_frac: float = 0.88,
    min_width_frac: float = 0.25,
    corner_mirror_y2_frac: float = 0.94,
    corner_mirror_y1_frac: float = 0.58,
    max_area_frac: float = 0.45,
) -> bool:
    """Detect bounding boxes sitting on the camera's own ego-mount (handlebars, mirrors, hood, phone mount).

    Carefully preserves genuine close-passing vehicles (whose tops reach well into the upper/mid frame,
    ``y1 < 0.68 * H`` and ``area <= 0.45 * W * H``) while rejecting:
      - Oversized cockpit/handlebar/hood boxes covering >45% of the frame.
      - Squat lower-frame strips anchored along the bottom edge (``y1 >= 0.70 * H``,
        ``y2 >= bottom_edge_frac * H``, ``bw >= min_width_frac * W``).
      - Bottom-corner mirror / throttle grip / instrument boxes flush against the bottom & side edge.
    """
    if frame_w <= 0 or frame_h <= 0:
        return False
    bw = max(0.0, float(x2) - float(x1))
    bh = max(0.0, float(y2) - float(y1))
    area_frac = (bw * bh) / float(frame_w * frame_h)
    if area_frac > max_area_frac:
        return True
    # Squat lower-frame dashboard / hood / handlebar strip (real upright close-passing cars start at y1 < 0.65 H)
    if y1 >= 0.70 * frame_h and y2 >= bottom_edge_frac * frame_h and bw >= min_width_frac * frame_w:
        return True
    # Motorcycle mirror / right-hand throttle / instrument mount pinned to bottom-left or bottom-right corner
    if y2 >= corner_mirror_y2_frac * frame_h and y1 >= corner_mirror_y1_frac * frame_h:
        touches_side = (x2 >= 0.96 * frame_w) or (x1 <= 0.04 * frame_w)
        if touches_side and (bw >= 0.14 * frame_w or bh >= 0.18 * frame_h):
            return True
        if str(cls_name or "").lower() in ("motorcycle", "bicycle") and bw >= 0.18 * frame_w:
            return True
    # Wide lower-half scooter/motorcycle handlebar + phone-mount + mirror cluster (handles letterboxed bars)
    return bool(str(cls_name or "").lower() in ("motorcycle", "bicycle") and y2 >= 0.84 * frame_h and y1 >= 0.42 * frame_h and bw >= 0.48 * frame_w)
