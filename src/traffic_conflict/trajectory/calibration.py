"""Pixel-to-world (homography) calibration so speeds are in m/s, not px/frame."""
from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np

from ..utils.config import default_video_setting


def fit_homography(pixel_pts, world_pts, *, ransac_reproj_m: float = 0.75) -> np.ndarray:
    """pixel_pts: >=4 (u, v) points in the image; world_pts: the same points in metres (x, y).

    Uses RANSAC robust fitting when 5 or more correspondences are provided so noisy clicks
    do not skew ground projection, falling back to exact 4-point DLT when len == 4.
    """
    px = np.asarray(pixel_pts, dtype=np.float32)
    wd = np.asarray(world_pts, dtype=np.float32)
    method = cv2.RANSAC if len(px) >= 5 else 0
    if method == cv2.RANSAC:
        H, _ = cv2.findHomography(px, wd, method=cv2.RANSAC, ransacReprojThreshold=float(ransac_reproj_m))
        if H is None or not np.isfinite(H).all():
            H, _ = cv2.findHomography(px, wd, method=cv2.LMEDS)
    else:
        H, _ = cv2.findHomography(px, wd, method=0)
    if H is None or not np.isfinite(H).all():
        H, _ = cv2.findHomography(px, wd, method=0)
    return H


def evaluate_calibration_quality(
    H: np.ndarray | None,
    pixel_pts=None,
    world_pts=None,
    *,
    cam_height_m: float | None = None,
    img_w: int = 1280,
    img_h: int = 720,
) -> dict[str, Any]:
    """Assess homography conditioning, reprojection error, camera mount type, and validity tier."""
    limitations = [
        "Planar ground assumption (road grade and banking variation not modeled).",
        "Single-view monocular depth uncertainty increases near the vanishing point horizon.",
    ]
    if H is None or getattr(H, "shape", None) != (3, 3) or not np.isfinite(H).all():
        return {
            "valid": False,
            "status": "invalid",
            "reprojection_error_m": None,
            "cond": None,
            "camera_mount_type": "unknown",
            "calibration_limitations": limitations,
            "warning": "Missing or non-finite homography",
        }
    det = abs(float(np.linalg.det(H)))
    cond = float(np.linalg.cond(H))
    err_m = None
    if pixel_pts is not None and world_pts is not None and len(pixel_pts) >= 4 and len(world_pts) == len(pixel_pts):
        err_m = reprojection_error_m(H, pixel_pts, world_pts)

    # Infer camera_mount_type from explicit cam_height_m or ground-plane span / horizon geometry
    inferred_h = float(cam_height_m) if (cam_height_m is not None and np.isfinite(cam_height_m)) else None
    if inferred_h is None:
        vh = homography_horizon_y(H, img_w)
        try:
            pts_chk = pixels_to_metres(H, [[0.35 * img_w, 0.75 * img_h], [0.65 * img_w, 0.75 * img_h]])
            lat_span = float(np.linalg.norm(pts_chk[1] - pts_chk[0]))
        except Exception:  # noqa: BLE001
            lat_span = 0.0
        if (vh is not None and vh < 0.22 * img_h) or lat_span >= 14.0:
            mount_type = "elevated_cctv_or_roadside"
        else:
            mount_type = "dashcam_low_mount"
    else:
        mount_type = "elevated_cctv_or_roadside" if inferred_h >= 2.2 else "dashcam_low_mount"

    degen = det < 1e-12 or not np.isfinite(cond) or cond > 1e10
    if degen:
        return {
            "valid": False,
            "status": "degenerate",
            "reprojection_error_m": err_m,
            "cond": None,
            "camera_mount_type": mount_type,
            "calibration_limitations": limitations,
            "warning": "Near-singular homography (collinear calibration points)",
        }
    if err_m is not None and err_m > 1.5:
        status = "low_accuracy"
        warn = f"High reprojection error ({err_m:.2f} m > 1.5 m): metric distances/speeds degraded"
    elif err_m is not None and err_m > 0.5:
        status = "moderate"
        warn = f"Moderate reprojection error ({err_m:.2f} m)"
    else:
        status = "calibrated"
        warn = None
    return {
        "valid": True,
        "status": status,
        "reprojection_error_m": round(err_m, 4) if err_m is not None else None,
        "cond": round(cond, 2),
        "camera_mount_type": mount_type,
        "calibration_limitations": limitations,
        "warning": warn,
    }


def detect_calibration_drift(
    ref_frame: np.ndarray,
    cur_frame: np.ndarray,
    *,
    shift_px_threshold: float = 12.0,
    foreground_boxes: Any = None,
) -> dict[str, Any]:
    """Compare a frame with the calibration reference and say whether the camera itself moved.

    Features in the upper band are tracked there and back, and one translation/rotation/zoom is fitted to them.
    ``evaluated`` is False when the frames cannot be compared: blank, featureless, or with agreement only in a
    small patch (one passing vehicle).
    """
    def unknown(reason):
        return {"drift_detected": False, "evaluated": False, "median_shift_px": None, "confidence": 0.0,
                "reason": reason}

    if ref_frame is None or cur_frame is None or ref_frame.size == 0 or cur_frame.size == 0:
        return unknown("empty_frame")
    if ref_frame.shape[:2] != cur_frame.shape[:2]:
        return {
            "drift_detected": True,
            "evaluated": True,
            "median_shift_px": None,
            "confidence": 1.0,
            "reason": f"resolution_changed:{ref_frame.shape[:2]}->{cur_frame.shape[:2]}",
        }
    h, w = ref_frame.shape[:2]
    scale = min(1.0, 480.0 / max(w, 1))
    sw, sh = max(64, round(w * scale)), max(64, round(h * scale))
    g0 = cv2.cvtColor(cv2.resize(ref_frame, (sw, sh)), cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(cv2.resize(cur_frame, (sw, sh)), cv2.COLOR_BGR2GRAY)
    # Focus on upper static infrastructure band (buildings/poles/lane paint borders)
    mask = np.zeros_like(g0)
    mask[int(0.05 * sh):int(0.55 * sh), int(0.05 * sw):int(0.95 * sw)] = 255
    if foreground_boxes is not None:
        for box in foreground_boxes:
            if isinstance(box, dict):
                if all(k in box for k in ("x1", "y1", "x2", "y2")):
                    bx1, by1, bx2, by2 = float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])
                elif "box" in box and len(box["box"]) >= 4:
                    bx1, by1, bx2, by2 = map(float, box["box"][:4])
                else:
                    continue
            else:
                bx1, by1, bx2, by2 = map(float, box[:4])
            x0 = max(0, int(np.floor((bx1 - 6.0) * scale)))
            y0 = max(0, int(np.floor((by1 - 6.0) * scale)))
            x1 = min(sw, int(np.ceil((bx2 + 6.0) * scale)))
            y1 = min(sh, int(np.ceil((by2 + 6.0) * scale)))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 0
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=120, qualityLevel=0.01, minDistance=8, mask=mask)
    if p0 is None or len(p0) < 8:
        return unknown("insufficient_static_features")
    lk = {"winSize": (17, 17), "maxLevel": 3}
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
    back, st_back, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
    ok = (st.ravel() == 1) & (st_back.ravel() == 1) & (np.linalg.norm((back - p0).reshape(-1, 2), axis=1) < 1.0)
    if int(ok.sum()) < 8:
        return unknown("cannot_match_reference")
    src, dst = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
    model, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if model is None:
        return unknown("no_consistent_motion")
    inliers = inliers.ravel().astype(bool)
    inlier_pts = src[inliers]
    n_inl = int(inliers.sum())
    x_span = float(np.ptp(inlier_pts[:, 0])) if n_inl else 0.0
    zones = np.clip((inlier_pts[:, 0] / max(sw / 3.0, 1.0)).astype(int), 0, 2) if n_inl else np.empty(0, int)
    zones_hit = int(sum(int((zones == z).sum()) >= 2 for z in (0, 1, 2)))
    spread_ok = (zones_hit >= 2 and x_span >= 0.35 * sw) or (n_inl >= 12 and x_span >= 0.35 * sw)
    if inliers.mean() < 0.5 or n_inl < 8 or not spread_ok:
        return unknown("no_consistent_motion")
    med = float(np.median(np.linalg.norm(dst[inliers] - src[inliers], axis=1))) / max(scale, 1e-3)
    return {
        "drift_detected": med >= float(shift_px_threshold),
        "evaluated": True,
        "median_shift_px": round(med, 2),
        "confidence": round(min(1.0, int(inliers.sum()) / 30.0), 2),
        "reason": "camera_moved_or_panned" if med >= float(shift_px_threshold) else "stable",
    }


class DriftMonitor:
    """The drift flag of one camera: raised after two checks in a row, cleared by a stable one."""

    def __init__(self, ref_frame: np.ndarray):
        self.ref_frame = ref_frame.copy()
        self.flag = False
        self._hits = 0

    def check(self, frame: np.ndarray, *, boxes: Any = None, camera_mode: str = "static") -> bool:
        if str(camera_mode).lower() == "moving":
            self._hits = 0
            self.flag = False
            return False
        result = detect_calibration_drift(self.ref_frame, frame, foreground_boxes=boxes)
        if result["evaluated"]:          # a frame that cannot be judged changes nothing
            self._hits = self._hits + 1 if result["drift_detected"] else 0
            self.flag = self._hits >= 2 or (self.flag and self._hits > 0)
        return self.flag


def pixels_to_metres(H: np.ndarray, uv, min_v: float | None = None) -> np.ndarray:
    pts = np.float32(uv).copy()
    if min_v is not None and len(pts):
        pts[:, 1] = np.maximum(pts[:, 1], min_v)
    pts = pts.reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def reprojection_error_m(H, pixel_pts, world_pts) -> float:
    """Mean error in metres when mapping the calibration points. Aim for < 0.5 m."""
    est = pixels_to_metres(H, pixel_pts)
    return float(np.linalg.norm(est - np.float32(world_pts), axis=1).mean())


def save_calibration(path, pixel_pts, world_pts):
    with open(path, "w") as f:
        json.dump({"pixel_pts": pixel_pts, "world_pts": world_pts}, f, indent=2)


def load_calibration_metadata(path: str | Any) -> dict[str, Any]:
    """Load calibration JSON including optional camera intrinsics (``focal_px``, ``fov_deg``, image dims)."""
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Calibration metadata JSON must be an object.")  # noqa: TRY004
    meta: dict[str, Any] = dict(data)
    raw_f = meta.get("focal_px")
    if raw_f is not None:
        try:
            f_val = float(raw_f)
            meta["focal_px"] = f_val if (np.isfinite(f_val) and f_val > 0.0) else None
        except (TypeError, ValueError):
            meta["focal_px"] = None
    raw_fov = meta.get("fov_deg")
    if raw_fov is not None:
        try:
            fov_val = float(raw_fov)
            meta["fov_deg"] = fov_val if (np.isfinite(fov_val) and 1.0 < fov_val < 175.0) else None
        except (TypeError, ValueError):
            meta["fov_deg"] = None
    if meta.get("focal_px") is not None or meta.get("fov_deg") is not None:
        meta["focal_source"] = "calibration_file"
    else:
        meta.setdefault("focal_source", None)
    return meta


def load_homography(path) -> np.ndarray:
    with open(path, encoding="utf-8-sig") as f:
        c = json.load(f)
    return fit_homography(c["pixel_pts"], c["world_pts"])


def default_homography(img_w: int = 1280, img_h: int = 720) -> np.ndarray:
    """Create a default perspective homography mapping a standard perspective view to 40x25m."""
    pixel_pts = [
        [img_w * 0.25, img_h * 0.40],
        [img_w * 0.75, img_h * 0.40],
        [img_w * 0.95, img_h * 0.95],
        [img_w * 0.05, img_h * 0.95],
    ]
    world_pts = [
        [0.0, 40.0],
        [25.0, 40.0],
        [25.0, 0.0],
        [0.0, 0.0],
    ]
    return fit_homography(pixel_pts, world_pts)


def homography_horizon_y(H: np.ndarray, img_w: int = 1280) -> float | None:
    """Return the pixel row v where the ground-plane homography hits infinity at u = img_w / 2."""
    if H is None or H.shape != (3, 3):
        return None
    denom_y = float(H[2, 1])
    if abs(denom_y) < 1e-9:
        return None
    return float(-(float(H[2, 0]) * (img_w * 0.5) + float(H[2, 2])) / denom_y)


def _line_intersection(p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray) -> tuple[float, float] | None:
    """Intersection of two 2D rays (p1 + t*d1) and (p2 + s*d2), or None if nearly parallel."""
    cross = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(cross) < 0.17:  # ~10 deg minimum convergence angle
        return None
    dp = p2 - p1
    t = float((dp[0] * d2[1] - dp[1] * d2[0]) / cross)
    pt = p1 + t * d1
    if not np.isfinite(pt).all():
        return None
    return float(pt[0]), float(pt[1])


def _consensus_vp(
    lines: list[tuple[np.ndarray, np.ndarray, float]],
    candidates: list[tuple[float, float]],
    img_w: int,
    img_h: int,
    min_support: int = 2,
    require_both_sides: bool = False,
) -> tuple[float, float, int] | None:
    """Select the vanishing point candidate maximizing inlier line votes."""
    if not lines or not candidates:
        return None
    dist_tol = max(8.0, 0.03 * img_h)
    p0 = np.asarray([ln[0] for ln in lines], dtype=float)
    d = np.asarray([ln[1] for ln in lines], dtype=float)
    slopes = np.asarray([ln[2] for ln in lines], dtype=float)
    cand = np.asarray(candidates, dtype=float)
    # Vectorized perpendicular distance matrix (K candidates x L lines)
    dists = np.abs(
        (cand[:, None, 0] - p0[None, :, 0]) * d[None, :, 1]
        - (cand[:, None, 1] - p0[None, :, 1]) * d[None, :, 0]
    )
    inlier_mask = dists <= dist_tol
    counts = inlier_mask.sum(axis=1)
    valid = counts >= min_support
    if require_both_sides:
        has_left = (inlier_mask & (slopes[None, :] < 0)).any(axis=1)
        has_right = (inlier_mask & (slopes[None, :] > 0)).any(axis=1)
        valid &= has_left & has_right
    valid_idxs = np.flatnonzero(valid)
    if len(valid_idxs) == 0:
        return None
    mean_errs = np.array([float(dists[k, inlier_mask[k]].mean()) for k in valid_idxs])
    best_pos = int(np.lexsort((mean_errs, -counts[valid_idxs]))[0])
    best_k = int(valid_idxs[best_pos])
    inlier_idxs = np.flatnonzero(inlier_mask[best_k])

    inlier_pts: list[tuple[float, float]] = []
    for i in range(len(inlier_idxs)):
        idx_i = int(inlier_idxs[i])
        p1, d1, s1 = lines[idx_i]
        for j in range(i + 1, len(inlier_idxs)):
            idx_j = int(inlier_idxs[j])
            p2, d2, s2 = lines[idx_j]
            if require_both_sides and s1 * s2 >= 0:
                continue
            inter = _line_intersection(p1, d1, p2, d2)
            if inter is None:
                continue
            ix, iy = inter
            if -0.15 * img_w <= ix <= 1.15 * img_w and 0.02 * img_h <= iy <= 0.65 * img_h:
                inlier_pts.append((ix, iy))
    if not inlier_pts:
        return float(cand[best_k, 0]), float(cand[best_k, 1]), int(counts[best_k])
    arr = np.asarray(inlier_pts, dtype=float)
    return float(np.median(arr[:, 0])), float(np.median(arr[:, 1])), int(counts[best_k])


def _vp_from_tracks(tracks: Any, img_w: int, img_h: int) -> tuple[float, float, int] | None:
    """Estimate road vanishing point from longitudinal vehicle trajectory convergence."""
    if tracks is None or len(tracks) == 0:
        return None
    required = {"track_id", "x1", "x2", "y2"}
    if not required.issubset(tracks.columns):
        return None

    lines: list[tuple[np.ndarray, np.ndarray, float]] = []
    min_disp = max(15.0, 0.025 * img_h)
    rms_tol = max(8.0, 0.015 * img_h)
    for _, grp in tracks.groupby("track_id"):
        if len(grp) < 5:
            continue
        if "frame" in grp.columns:
            grp = grp.sort_values("frame")
        u = ((grp["x1"] + grp["x2"]) * 0.5).to_numpy(dtype=float)
        v = grp["y2"].to_numpy(dtype=float)
        pts = np.column_stack([u, v])
        du = float(u[-1] - u[0])
        dv = float(v[-1] - v[0])
        disp = float(np.hypot(du, dv))
        if disp < min_disp or abs(dv) < 0.25 * disp:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        d = vt[0] / max(float(np.linalg.norm(vt[0])), 1e-9)
        if abs(d[1]) < 0.22:
            continue
        if d[1] < 0:
            d = -d
        perp = np.abs(centered[:, 0] * d[1] - centered[:, 1] * d[0])
        if float(np.sqrt(np.mean(perp ** 2))) > rms_tol:
            continue
        slope = float(d[0] / d[1])
        lines.append((mean, d, slope))

    if len(lines) < 2:
        return None

    candidates: list[tuple[float, float]] = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            inter = _line_intersection(lines[i][0], lines[i][1], lines[j][0], lines[j][1])
            if inter is None:
                continue
            ix, iy = inter
            if 0.05 * img_w <= ix <= 0.95 * img_w and 0.03 * img_h <= iy <= 0.62 * img_h:
                candidates.append((ix, iy))
    if not candidates:
        return None
    return _consensus_vp(lines, candidates, img_w, img_h, min_support=2, require_both_sides=False)


def _sample_video_frames_gray(
    video_path: str | None,
    img_w: int,
    img_h: int,
    n_samples: int = 8,
    active_area: tuple[int, int, int, int] | None = None,
) -> dict[str, Any] | None:
    """Decode sampled grayscale frames (plus short-step pairs for optical flow) in a single VideoCapture pass."""
    if not video_path:
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or default_video_setting("fps", 30.0))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, round(fps / 12.0))
    scale = min(1.0, 640.0 / max(img_w, 1))
    sw = max(64, round(img_w * scale))
    sh = max(64, round(img_h * scale))

    indices = np.linspace(0, max(total - 1, 0), max(1, min(n_samples, max(total, 1)))).astype(int)
    pair_indices = (
        np.linspace(0, max(0, total - 1 - step), max(2, min(n_samples, 10))).astype(int)
        if total >= step + 2
        else np.empty(0, dtype=int)
    )
    need_single = {int(i) for i in indices}
    need_pair_start = {int(i) for i in pair_indices}
    all_starts = sorted(need_single | need_pair_start)

    frames_gray: list[np.ndarray] = []
    pairs_gray: list[tuple[np.ndarray, np.ndarray]] = []
    pair_starts: list[int] = []

    def _to_gray(frm: np.ndarray) -> np.ndarray | None:
        if active_area is not None:
            ax0, ay0, ax1, ay1 = active_area
            frm = frm[ay0:ay1, ax0:ax1]
            if frm.size == 0:
                return None
        if frm.shape[1] != sw or frm.shape[0] != sh:
            small = cv2.resize(frm, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            small = frm
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

    for idx in all_starts:
        if total > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok0, f0 = cap.read()
        if not ok0 or f0 is None:
            continue
        g0 = _to_gray(f0)
        if g0 is None:
            continue
        if idx in need_single:
            frames_gray.append(g0)
        if idx in need_pair_start:
            ok1, f1 = False, None
            for _ in range(step):
                ok1, f1 = cap.read()
            if ok1 and f1 is not None:
                g1 = _to_gray(f1)
                if g1 is not None:
                    pairs_gray.append((g0, g1))
                    pair_starts.append(int(idx))

    cap.release()
    return {
        "frames_gray": frames_gray,
        "pairs_gray": pairs_gray, "pair_starts": pair_starts,
        "sw": sw,
        "sh": sh,
        "scale": scale,
        "fps": fps,
        "total": total,
    }


def _vp_from_video(
    video_path: str | None,
    img_w: int,
    img_h: int,
    n_samples: int = 8,
    active_area: tuple[int, int, int, int] | None = None,
    sampled: dict[str, Any] | None = None,
) -> tuple[float, float, int] | None:
    """Estimate road vanishing point across sampled frames using Canny + HoughLinesP lane geometry."""
    if sampled is None:
        sampled = _sample_video_frames_gray(video_path, img_w, img_h, n_samples=n_samples, active_area=active_area)
    if not sampled or not sampled.get("frames_gray"):
        return None

    sw = int(sampled["sw"])
    sh = int(sampled["sh"])
    roi_top = int(0.12 * sh)
    roi_bot = int(0.60 * sh)
    min_len = max(14, int(0.04 * sw))
    sx, sy = img_w / float(sw), img_h / float(sh)
    lines: list[tuple[np.ndarray, np.ndarray, float]] = []

    for gray in sampled["frames_gray"]:
        roi = gray[roi_top:roi_bot, :]
        blur = cv2.GaussianBlur(roi, (5, 5), 0)
        edges = cv2.Canny(blur, 45, 135)
        segs = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=28, minLineLength=min_len, maxLineGap=18)
        if segs is None:
            continue
        for seg in segs.reshape(-1, 4):
            x1, y1, x2, y2 = float(seg[0]) * sx, (float(seg[1]) + roi_top) * sy, float(seg[2]) * sx, (float(seg[3]) + roi_top) * sy
            dx, dy = x2 - x1, y2 - y1
            seg_len = float(np.hypot(dx, dy))
            if seg_len < max(20.0, 0.035 * img_w):
                continue
            if abs(dx) < 1e-6:
                continue
            slope_yx = abs(dy / dx)
            # Keep perspective lane/curb slopes (~14..76 deg), rejecting horizontal bars and vertical poles
            if slope_yx < 0.22 or slope_yx > 4.0:
                continue
            d = np.array([dx / seg_len, dy / seg_len], dtype=float)
            if d[1] < 0:
                d = -d
            mid = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=float)
            # Filter rays that cannot possibly aim into a plausible central road VP
            if mid[1] < 0.30 * img_h and abs(d[0]) < 0.35:
                continue
            lines.append((mid, d, float(d[0] / d[1])))

    if len(lines) < 2:
        return None

    # Cap segments to keep pairwise intersection O(N^2) fast on cluttered clips
    if len(lines) > 80:
        step = max(1, len(lines) // 80)
        lines = lines[::step][:80]

    candidates: list[tuple[float, float]] = []
    for i in range(len(lines)):
        p1, d1, s1 = lines[i]
        for j in range(i + 1, len(lines)):
            p2, d2, s2 = lines[j]
            if s1 * s2 >= 0:  # Require opposing left/right road rays
                continue
            inter = _line_intersection(p1, d1, p2, d2)
            if inter is None:
                continue
            ix, iy = inter
            if 0.08 * img_w <= ix <= 0.92 * img_w and 0.04 * img_h <= iy <= 0.38 * img_h:
                candidates.append((ix, iy))

    if not candidates:
        return None

    min_sup = max(3, min(10, int(0.18 * len(lines)))) if len(lines) >= 8 else 2
    return _consensus_vp(lines, candidates, img_w, img_h, min_support=min_sup, require_both_sides=True)


VEHICLE_HEIGHT_M = {
    "car": 1.48,
    "truck": 2.95,
    "bus": 3.05,
    "motorcycle": 1.25,
    "bicycle": 1.25,
    "person": 1.70,
}


def pinhole_homography(
    img_w: int,
    img_h: int,
    vp_x: float,
    vp_y: float,
    focal_px: float | None = None,
    cam_height_m: float = 1.45,
    roll_rad: float = 0.0,
) -> np.ndarray:
    """Physically grounded 3x3 pixel->world homography from camera intrinsics & vanishing point.

    Models a pinhole camera of focal length ``focal_px`` at height ``cam_height_m`` above a flat
    road plane whose longitudinal direction converges at ``(vp_x, vp_y)``. Guarantees that
    ``homography_horizon_y(H, img_w) == vp_y`` when ``roll_rad == 0`` and preserves true
    perspective depth scaling Z(v) = f * h_cam / (v - vp_y).
    """
    f = float(focal_px) if (focal_px is not None and np.isfinite(focal_px) and focal_px > 50.0) else 0.78 * max(float(img_w), 1.0)
    h_cam = float(np.clip(cam_height_m, 0.7, 12.0))
    cx, cy = 0.5 * float(img_w), 0.5 * float(img_h)
    vx = float(np.clip(vp_x, 0.10 * img_w, 0.90 * img_w))
    vy = float(np.clip(vp_y, 0.04 * img_h, 0.62 * img_h))

    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=float)
    d_y = np.array([(vx - cx) / f, (vy - cy) / f, 1.0], dtype=float)
    e_y = d_y / max(float(np.linalg.norm(d_y)), 1e-9)
    theta = float(np.arctan2(cy - vy, f))
    e_z = np.array([0.0, -np.cos(theta), -np.sin(theta)], dtype=float)
    e_x = np.cross(e_y, e_z)
    norm_ex = float(np.linalg.norm(e_x))
    if norm_ex < 1e-9:
        return default_homography(img_w, img_h)
    e_x /= norm_ex

    M = K @ np.column_stack([e_x, e_y, -h_cam * e_z])
    if abs(float(np.linalg.det(M))) < 1e-9:
        return default_homography(img_w, img_h)
    H = np.linalg.inv(M)

    if abs(float(roll_rad)) > 1e-5:
        c, s = float(np.cos(-roll_rad)), float(np.sin(-roll_rad))
        R_cent = np.array(
            [
                [c, -s, cx - c * cx + s * cy],
                [s, c, cy - s * cx - c * cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        H = H @ R_cent

    if not np.isfinite(H).all() or abs(float(np.linalg.det(H))) < 1e-12:
        return default_homography(img_w, img_h)
    return H


def derotate_points(uv: np.ndarray, cx: float, cy: float, roll_rad: float | np.ndarray) -> np.ndarray:
    """Undo camera roll rotation ``roll_rad`` (radians) around image center ``(cx, cy)``."""
    pts = np.asarray(uv, dtype=float)
    if pts.size == 0:
        return pts
    du = pts[:, 0] - cx
    dv = pts[:, 1] - cy
    c = np.cos(-roll_rad)
    s = np.sin(-roll_rad)
    return np.column_stack([cx + c * du - s * dv, cy + s * du + c * dv])


def estimate_frame_roll(gray: np.ndarray, vp_y: float | None = None) -> float:
    """Estimate instantaneous camera roll angle (radians) from near-horizontal background structure."""
    if gray is None or gray.size == 0:
        return 0.0
    h, w = gray.shape[:2]
    vy = float(vp_y) if vp_y is not None else 0.36 * h
    y0 = max(0, int(vy - 0.18 * h))
    y1 = min(h, int(vy + 0.12 * h))
    if y1 - y0 < 16:
        return 0.0
    band = gray[y0:y1, :]
    edges = cv2.Canny(cv2.GaussianBlur(band, (5, 5), 0), 45, 135)
    min_len = max(18, int(0.06 * w))
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=25, minLineLength=min_len, maxLineGap=10)
    if segs is None:
        return 0.0
    angles: list[float] = []
    weights: list[float] = []
    for seg in segs.reshape(-1, 4):
        dx = float(seg[2] - seg[0])
        dy = float(seg[3] - seg[1])
        if dx < 0:
            dx, dy = -dx, -dy
        length = float(np.hypot(dx, dy))
        if length < min_len or dx < 1e-6:
            continue
        ang = float(np.arctan2(dy, dx))
        # Only retain near-horizontal horizon / bridge / guardrail segments (<= 24 deg)
        if abs(ang) <= 0.42:
            angles.append(ang)
            weights.append(length)
    if len(angles) < 2 or sum(weights) < min_len * 2:
        return 0.0
    order = np.argsort(angles)
    ang_s = np.asarray(angles, dtype=float)[order]
    w_s = np.asarray(weights, dtype=float)[order]
    med = float(ang_s[int(np.searchsorted(np.cumsum(w_s), 0.5 * w_s.sum(), side="left"))])
    # Deadzone sub-1.2-deg edge noise
    return med if abs(med) > 0.022 else 0.0


def estimate_focal_length_px(
    tracks: Any,
    vp_x: float,
    vp_y: float,
    img_w: int,
    img_h: int,
    *,
    default_focal_ratio: float = 0.78,
) -> tuple[float, str]:
    """Estimate focal length in pixels from orthogonal track-VP cues, or fall back to ``assumed_default``."""
    w = max(float(img_w), 1.0)
    h = max(float(img_h), 1.0)
    default_f = float(default_focal_ratio) * w
    if tracks is None or len(tracks) == 0 or not {"track_id", "x1", "x2", "y2"}.issubset(tracks.columns):
        return default_f, "assumed_default"

    cx, cy = 0.5 * w, 0.5 * h
    min_disp = max(15.0, 0.025 * h)
    rms_tol = max(8.0, 0.015 * h)
    lat_lines: list[tuple[np.ndarray, np.ndarray]] = []
    for _, grp in tracks.groupby("track_id"):
        if len(grp) < 5:
            continue
        if "frame" in grp.columns:
            grp = grp.sort_values("frame")
        u = ((grp["x1"] + grp["x2"]) * 0.5).to_numpy(dtype=float)
        v = grp["y2"].to_numpy(dtype=float)
        du = float(u[-1] - u[0])
        dv = float(v[-1] - v[0])
        disp = float(np.hypot(du, dv))
        if disp < min_disp or abs(du) < 0.70 * disp:
            continue
        pts = np.column_stack([u, v])
        mean = pts.mean(axis=0)
        centered = pts - mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        d = vt[0] / max(float(np.linalg.norm(vt[0])), 1e-9)
        if abs(d[0]) < 0.65:
            continue
        if d[0] < 0:
            d = -d
        perp = np.abs(centered[:, 0] * d[1] - centered[:, 1] * d[0])
        if float(np.sqrt(np.mean(perp ** 2))) > rms_tol:
            continue
        lat_lines.append((mean, d))

    if len(lat_lines) >= 2:
        vp2_cands: list[tuple[float, float]] = []
        for i in range(len(lat_lines)):
            for j in range(i + 1, len(lat_lines)):
                p1, d1 = lat_lines[i]
                p2, d2 = lat_lines[j]
                cross = float(d1[0] * d2[1] - d1[1] * d2[0])
                if abs(cross) < 0.05:
                    continue
                dp = p2 - p1
                t = float((dp[0] * d2[1] - dp[1] * d2[0]) / cross)
                pt = p1 + t * d1
                if not np.isfinite(pt).all():
                    continue
                ix, iy = float(pt[0]), float(pt[1])
                if abs(ix - cx) < 0.35 * w or abs(iy - float(vp_y)) > 0.35 * h:
                    continue
                f_sq = -((float(vp_x) - cx) * (ix - cx) + (float(vp_y) - cy) * (iy - cy))
                if f_sq > (0.30 * w) ** 2:
                    f_raw = float(np.sqrt(f_sq))
                    if 0.30 * w <= f_raw <= 2.5 * w:
                        vp2_cands.append((ix, f_raw))
        if vp2_cands:
            f_med = float(np.median([c[1] for c in vp2_cands]))
            return float(np.clip(f_med, 0.45 * w, 1.8 * w)), "estimated"

    return default_f, "assumed_default"


def _resolve_focal_px(
    tracks: Any,
    vp_x: float,
    vp_y: float,
    img_w: int,
    img_h: int,
    *,
    default_focal_ratio: float = 0.78,
    calib_meta: dict[str, Any] | None = None,
    focal_px: float | None = None,
    fov_deg: float | None = None,
) -> tuple[float, str]:
    w = max(float(img_w), 1.0)
    if focal_px is not None and np.isfinite(focal_px) and float(focal_px) > 0.0:
        return float(focal_px), "calibration_file"
    if fov_deg is not None and np.isfinite(fov_deg) and 1.0 < float(fov_deg) < 175.0:
        return float(0.5 * w / np.tan(np.radians(0.5 * float(fov_deg)))), "calibration_file"
    if isinstance(calib_meta, dict):
        meta_f = calib_meta.get("focal_px")
        if meta_f is not None:
            try:
                f_val = float(meta_f)
                if np.isfinite(f_val) and f_val > 0.0:
                    w_ref = calib_meta.get("img_w")
                    if w_ref is not None:
                        try:
                            w_ref_f = float(w_ref)
                            if np.isfinite(w_ref_f) and w_ref_f > 0.0:
                                f_val = f_val * (w / w_ref_f)
                        except (TypeError, ValueError):
                            pass
                    return f_val, "calibration_file"
            except (TypeError, ValueError):
                pass
        meta_fov = calib_meta.get("fov_deg")
        if meta_fov is not None:
            try:
                fov_val = float(meta_fov)
                if np.isfinite(fov_val) and 1.0 < fov_val < 175.0:
                    return float(0.5 * w / np.tan(np.radians(0.5 * fov_val))), "calibration_file"
            except (TypeError, ValueError):
                pass
    return estimate_focal_length_px(
        tracks, vp_x, vp_y, img_w, img_h, default_focal_ratio=default_focal_ratio,
    )


def calibrate_camera_with_meta(
    tracks: Any,
    vp_x: float,
    vp_y: float,
    img_w: int,
    img_h: int,
    default_focal_ratio: float = 0.78,
    default_h_cam: float = 1.45,
    *,
    calib_meta: dict[str, Any] | None = None,
    focal_px: float | None = None,
    fov_deg: float | None = None,
) -> dict[str, Any]:
    """Infer ``(focal_px, cam_height_m, vp_y, focal_source)`` from calibration metadata and tracks."""
    resolved_f, focal_source = _resolve_focal_px(
        tracks,
        vp_x,
        vp_y,
        img_w,
        img_h,
        default_focal_ratio=default_focal_ratio,
        calib_meta=calib_meta,
        focal_px=focal_px,
        fov_deg=fov_deg,
    )
    h_cam = float(default_h_cam)
    refined_vp_y = float(vp_y)
    if tracks is None or len(tracks) == 0 or not {"cls", "x1", "y1", "x2", "y2"}.issubset(tracks.columns):
        return {
            "focal_px": resolved_f,
            "cam_height_m": h_cam,
            "vp_y": refined_vp_y,
            "focal_source": focal_source,
        }

    df = tracks[tracks["cls"].isin(VEHICLE_HEIGHT_M)].copy()
    if len(df) < 3:
        return {
            "focal_px": resolved_f,
            "cam_height_m": h_cam,
            "vp_y": refined_vp_y,
            "focal_source": focal_source,
        }
    df = df[
        (df["x1"] > 0.04 * img_w)
        & (df["x2"] < 0.96 * img_w)
        & (df["y1"] > 4)
        & (df["y2"] < 0.88 * img_h)
        & (df["y2"] > refined_vp_y + max(12.0, 0.03 * img_h))
        & ((df["x2"] - df["x1"]) >= max(16.0, 0.025 * img_w))
        & ((df["y2"] - df["y1"]) >= max(12.0, 0.025 * img_h))
        & ((df["y2"] - df["y1"]) / np.maximum(df["x2"] - df["x1"], 1.0) >= 0.50)
    ]
    if "track_id" in df.columns and len(df) >= 3:
        # Exclude stationary dashboard/cockpit boxes sitting in lower frame across many frames
        keep_ids = []
        for tid, grp in df.groupby("track_id"):
            if len(grp) >= 10 and float(grp["y2"].median()) >= 0.65 * img_h:
                uc = 0.5 * (grp["x1"] + grp["x2"])
                vc = grp["y2"]
                if float(uc.quantile(0.9) - uc.quantile(0.1)) < 0.08 * img_w and float(vc.quantile(0.9) - vc.quantile(0.1)) < 0.08 * img_h:
                    continue
            keep_ids.append(tid)
        df = df[df["track_id"].isin(keep_ids)]
    if len(df) < 5:
        return {
            "focal_px": resolved_f,
            "cam_height_m": h_cam,
            "vp_y": refined_vp_y,
            "focal_source": focal_source,
        }

    bh = (df["y2"] - df["y1"]).to_numpy(dtype=float)
    v2 = df["y2"].to_numpy(dtype=float)
    h_cls = df["cls"].map(VEHICLE_HEIGHT_M).to_numpy(dtype=float)

    # First check clean individual approaching/receding tracks (immune to curve/multi-lane depth offsets)
    vh_candidates: list[tuple[float, float]] = []
    if "track_id" in df.columns:
        for _, grp in df.groupby("track_id"):
            if len(grp) < 8:
                continue
            gv2 = grp["y2"].to_numpy(dtype=float)
            gbh = (grp["y2"] - grp["y1"]).to_numpy(dtype=float)
            gh = grp["cls"].map(VEHICLE_HEIGHT_M).to_numpy(dtype=float)
            gnorm = gbh / np.maximum(gh, 0.5)
            if float(np.ptp(gv2)) < 0.07 * img_h or float(np.ptp(gbh)) < 8.0 or float(np.std(gnorm)) <= 1e-4:
                continue
            rc = float(np.corrcoef(gv2, gnorm)[0, 1])
            if not np.isfinite(rc) or rc < 0.93:
                continue
            sl, ic = np.polyfit(gv2, gnorm, 1)
            if sl <= 1e-4:
                continue
            vh_k = float(-ic / sl)
            h_implied = float(1.0 / sl)
            if (0.06 * img_h <= vh_k <= 0.46 * img_h and 0.65 <= h_implied <= 2.35
                    and abs(vh_k - refined_vp_y) <= 0.16 * img_h):
                vh_candidates.append((vh_k, float(np.ptp(gv2)) * min(len(grp), 40)))

    if vh_candidates:
        vh_arr = np.array([c[0] for c in vh_candidates], dtype=float)
        wt_arr = np.array([c[1] for c in vh_candidates], dtype=float)
        ord_i = np.argsort(vh_arr)
        cum_w = np.cumsum(wt_arr[ord_i])
        med_vh = float(vh_arr[ord_i][np.searchsorted(cum_w, 0.5 * cum_w[-1])])
        # Horizon must remain clearly above the foreground/midground vehicle road plane
        v2_p05 = float(np.percentile(v2, 5))
        vh_ceil = min(0.42 * img_h, v2_p05 - max(16.0, 0.04 * img_h))
        if med_vh <= vh_ceil and abs(med_vh - refined_vp_y) <= 0.13 * img_h:
            refined_vp_y = 0.35 * refined_vp_y + 0.65 * med_vh
    else:
        # Check if normalized height across >=2 distinct tracks shows true perspective convergence
        n_uniq_tracks = int(df["track_id"].nunique()) if "track_id" in df.columns else 1
        norm_bh = bh / np.maximum(h_cls, 0.5)
        if n_uniq_tracks >= 2 and len(norm_bh) >= 10 and float(np.ptp(v2)) >= 0.10 * img_h:
            r_corr = float(np.corrcoef(v2, norm_bh)[0, 1]) if float(np.std(norm_bh)) > 1e-4 else 0.0
            if np.isfinite(r_corr) and r_corr >= 0.82:
                slope, intercept = np.polyfit(v2, norm_bh, 1)
                if slope > 1e-4:
                    vh_fit = float(-intercept / slope)
                    if 0.05 * img_h <= vh_fit <= 0.40 * img_h and abs(vh_fit - refined_vp_y) <= 0.07 * img_h:
                        refined_vp_y = 0.5 * refined_vp_y + 0.5 * vh_fit

    # Prefer well-resolved mid/near motor vehicles so tiny noisy horizon boxes don't inflate h_cam;
    # use lower-quartile/median blend on dashcams to avoid tall vans/SUVs labeled 'car' stretching speed,
    # while allowing elevated intersection CCTV cameras (median(sel) >= 2.2 m) up to 12.0 m.
    motor_mask = df["cls"].isin({"car", "truck", "bus"}).to_numpy()
    clean_v = (v2 > refined_vp_y + max(18.0, 0.045 * img_h)) & (v2 < 0.84 * img_h)
    near_bh = bh >= max(18.0, 0.04 * img_h)
    denom = np.maximum(v2 - refined_vp_y, 8.0)
    h_cam_est = h_cls * denom / np.maximum(bh, 1.0)
    for m_sel in (motor_mask & clean_v & near_bh, motor_mask & clean_v, motor_mask, np.ones(len(df), dtype=bool)):
        if int(m_sel.sum()) >= 5:
            sel = h_cam_est[m_sel]
            med_raw = float(np.median(sel))
            if med_raw >= 2.2:
                h_cam = float(np.clip(med_raw, 1.20, 12.0))
            elif refined_vp_y >= 0.20 * img_h:
                med_h = float(np.percentile(sel, 40))
                h_cam = float(np.clip(med_h, 1.20, 1.85))
            else:
                h_cam = float(np.clip(med_raw, 1.20, 8.0))
            break

    return {
        "focal_px": resolved_f,
        "cam_height_m": h_cam,
        "vp_y": refined_vp_y,
        "focal_source": focal_source,
    }


def calibrate_camera_from_tracks(
    tracks: Any,
    vp_x: float,
    vp_y: float,
    img_w: int,
    img_h: int,
    default_focal_ratio: float = 0.78,
    default_h_cam: float = 1.45,
    *,
    calib_meta: dict[str, Any] | None = None,
    focal_px: float | None = None,
    fov_deg: float | None = None,
    return_meta: bool = False,
) -> tuple[float, float, float] | tuple[float, float, float, dict[str, Any]]:
    """Infer ``(focal_px, cam_height_m, vp_y)`` from calibration metadata and vehicle heights in tracks."""
    res = calibrate_camera_with_meta(
        tracks,
        vp_x,
        vp_y,
        img_w,
        img_h,
        default_focal_ratio=default_focal_ratio,
        default_h_cam=default_h_cam,
        calib_meta=calib_meta,
        focal_px=focal_px,
        fov_deg=fov_deg,
    )
    if return_meta:
        return res["focal_px"], res["cam_height_m"], res["vp_y"], {"focal_source": res["focal_source"]}
    return res["focal_px"], res["cam_height_m"], res["vp_y"]


def _trapezoid_homography_from_vp(vp_x: float, vp_y: float, img_w: int, img_h: int) -> np.ndarray:
    """Build a physically grounded pinhole road homography converging toward the vanishing point."""
    return pinhole_homography(img_w, img_h, vp_x, vp_y)


def _vp_from_foe(
    video_path: str | None,
    img_w: int,
    img_h: int,
    n_samples: int = 8,
    active_area: tuple[int, int, int, int] | None = None,
    sampled: dict[str, Any] | None = None,
    tracks: Any = None,
) -> tuple[float, float, int] | None:
    """Estimate road vanishing point (Focus of Expansion) from moving background optical flow rays.

    ``tracks`` boxes are masked out: a road user's own motion says nothing about the camera's.
    """
    if sampled is None:
        sampled = _sample_video_frames_gray(video_path, img_w, img_h, n_samples=n_samples, active_area=active_area)
    if not sampled or not sampled.get("pairs_gray"):
        return None
    sw, sh = int(sampled["sw"]), int(sampled["sh"])
    scale = float(sampled["scale"])
    sx, sy = img_w / float(sw), img_h / float(sh)

    lines: list[tuple[np.ndarray, np.ndarray, float]] = []
    starts = sampled.get("pair_starts") or []
    boxed = tracks is not None and len(tracks) and {"frame", "x1", "y1", "x2", "y2"}.issubset(tracks.columns)
    for k, (g0, g1) in enumerate(sampled["pairs_gray"]):
        mask = None
        if boxed and k < len(starts):
            mask = np.full(g0.shape, 255, np.uint8)
            near = tracks[(tracks["frame"] - starts[k]).abs() <= 2]
            for x1, y1, x2, y2 in near[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float):
                cv2.rectangle(mask, (int(x1 / sx), int(y1 / sy)), (int(np.ceil(x2 / sx)), int(np.ceil(y2 / sy))), 0, -1)
        p0 = cv2.goodFeaturesToTrack(g0, maxCorners=180, qualityLevel=0.006, minDistance=max(5, int(6 * scale)),
                                     mask=mask)
        if p0 is None or len(p0) < 12:
            continue
        lk = {"winSize": (19, 19), "maxLevel": 4}
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
        back, st_back, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
        ok = (st.ravel() == 1) & (st_back.ravel() == 1) & (np.linalg.norm((back - p0).reshape(-1, 2), axis=1) < 1.0)
        if int(ok.sum()) < 10:
            continue
        q0 = p0.reshape(-1, 2)[ok]
        dp = p1.reshape(-1, 2)[ok] - q0
        mag = np.hypot(dp[:, 0], dp[:, 1])
        keep = (mag >= 2.0 * scale) & (mag <= 45.0 * scale)
        for pt, d in zip(q0[keep], dp[keep]):
            l = float(np.hypot(d[0], d[1]))
            if l < 1e-6:
                continue
            pt_full = np.array([pt[0] * sx, pt[1] * sy], dtype=float)
            d_full = np.array([d[0] * sx, d[1] * sy], dtype=float)
            d_full /= max(float(np.linalg.norm(d_full)), 1e-6)
            slope = float(d_full[0] / d_full[1]) if abs(d_full[1]) > 1e-3 else 99.0
            lines.append((pt_full, d_full, slope))
    if len(lines) < 12:
        return None
    if len(lines) > 80:
        stride = max(1, len(lines) // 80)
        lines = lines[::stride][:80]
    cands: list[tuple[float, float]] = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            inter = _line_intersection(lines[i][0], lines[i][1], lines[j][0], lines[j][1])
            if inter is None:
                continue
            ix, iy = inter
            if 0.12 * img_w <= ix <= 0.88 * img_w and 0.04 * img_h <= iy <= 0.44 * img_h:
                cands.append((ix, iy))
    if not cands:
        return None
    return _consensus_vp(lines, cands, img_w, img_h, min_support=max(5, int(0.18 * len(lines))))


def auto_estimate_homography(
    video_path: str | None = None,
    tracks: Any = None,
    img_w: int = 1280,
    img_h: int = 720,
    n_samples: int = 8,
    active_area: tuple[int, int, int, int] | None = None,
    *,
    calib_meta: dict[str, Any] | None = None,
    focal_px: float | None = None,
    fov_deg: float | None = None,
    info: dict[str, Any] | None = None,
) -> np.ndarray:
    """Estimate road perspective homography from lane lines and/or track convergence + vehicle heights.

    Combines Canny + HoughLinesP vanishing-point consensus across sampled frames with
    vehicle trajectory line intersections, optical-flow Focus-of-Expansion on moving cameras,
    and pinhole vehicle-height camera scaling when available. Falls back to default_homography().
    """
    sampled = (
        _sample_video_frames_gray(video_path, img_w, img_h, n_samples=n_samples, active_area=active_area)
        if video_path
        else None
    )
    vp_trk = _vp_from_tracks(tracks, img_w, img_h)
    vp_vid = _vp_from_video(video_path, img_w, img_h, n_samples=n_samples, active_area=active_area, sampled=sampled)
    vp_foe = _vp_from_foe(video_path, img_w, img_h, n_samples=n_samples, active_area=active_area, sampled=sampled, tracks=tracks) if video_path else None

    has_strong_foe = vp_foe is not None and int(vp_foe[2]) >= 4
    vps: list[tuple[float, float, float]] = []
    if vp_trk is not None:
        vps.append((float(vp_trk[0]), float(vp_trk[1]), float(vp_trk[2])))
    if vp_vid is not None:
        # Roofline/pole edges in urban footage often pull Hough VP below road horizon; cap when FOE is strong
        w_vid = min(float(vp_vid[2]), 18.0) if has_strong_foe else float(vp_vid[2])
        vps.append((float(vp_vid[0]), float(vp_vid[1]), w_vid))
    if vp_foe is not None:
        w_foe = 1.45 * float(vp_foe[2]) if int(vp_foe[2]) >= 4 else 0.75 * float(vp_foe[2])
        vps.append((float(vp_foe[0]), float(vp_foe[1]), w_foe))

    if not vps:
        if info is not None:
            meta = calibrate_camera_with_meta(
                tracks,
                0.5 * img_w,
                0.36 * img_h,
                img_w,
                img_h,
                calib_meta=calib_meta,
                focal_px=focal_px,
                fov_deg=fov_deg,
            )
            info["focal_source"] = meta["focal_source"]
            info["focal_px"] = meta["focal_px"]
        return default_homography(img_w, img_h)

    tot_w = sum(v[2] for v in vps)
    vp_x = sum(v[0] * v[2] for v in vps) / max(tot_w, 1e-6)
    vp_y = sum(v[1] * v[2] for v in vps) / max(tot_w, 1e-6)

    meta = calibrate_camera_with_meta(
        tracks,
        vp_x,
        vp_y,
        img_w,
        img_h,
        calib_meta=calib_meta,
        focal_px=focal_px,
        fov_deg=fov_deg,
    )
    focal_resolved = float(meta["focal_px"])
    h_cam = float(meta["cam_height_m"])
    vp_y = float(meta["vp_y"])
    if info is not None:
        info["focal_source"] = meta["focal_source"]
        info["focal_px"] = focal_resolved
    return pinhole_homography(img_w, img_h, vp_x, vp_y, focal_px=focal_resolved, cam_height_m=h_cam)


# --------------------------------------------------------------------------- optional monocular depth anchor
def monocular_depth_available() -> bool:
    """Return True when HuggingFace transformers + torch depth estimation are installed."""
    try:
        import torch  # noqa: F401
        import transformers
        return hasattr(transformers, "DepthAnythingForDepthEstimation") or hasattr(transformers, "pipeline")
    except Exception:  # noqa: BLE001
        return False


class DepthAnchor:
    """Optional monocular depth helper using Depth Anything when transformers is installed."""

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: str | int | None = None,
        torch_dtype: Any = None,
    ):
        self.model_id = model_id
        self.device = device
        self.torch_dtype = torch_dtype
        self.resolved_device: str | int | None = None
        self.resolved_dtype: Any = None
        self._pipe = None

    @staticmethod
    def monocular_depth_available() -> bool:
        return monocular_depth_available()

    def _get_pipeline(self):
        if self._pipe is not None:
            return self._pipe
        if not monocular_depth_available():
            return None
        try:
            import torch
            import transformers

            from ..compute.colab_gpu import (
                detect_runtime_accelerator,
                resolve_torch_dtype,
            )

            acc = detect_runtime_accelerator()
            hf_cfg = acc.get("huggingface") or {}

            dev = self.device
            if dev is None:
                dev = hf_cfg.get("pipeline_device", -1)

            is_cpu_target = dev == -1 or str(dev).strip().lower() == "cpu"
            if self.torch_dtype is not None:
                dtype_obj = resolve_torch_dtype(self.torch_dtype)
            elif is_cpu_target:
                dtype_obj = torch.float32
            else:
                dtype_obj = resolve_torch_dtype(hf_cfg.get("torch_dtype", "float32"))

            def _build_pipe(target_dev: Any, target_dtype: Any):
                try:
                    return transformers.pipeline(
                        "depth-estimation",
                        model=self.model_id,
                        device=target_dev,
                        torch_dtype=target_dtype,
                    )
                except TypeError:
                    return transformers.pipeline(
                        "depth-estimation",
                        model=self.model_id,
                        device=target_dev,
                    )

            try:
                self._pipe = _build_pipe(dev, dtype_obj)
                self.resolved_device = dev
                self.resolved_dtype = dtype_obj
            except Exception:
                if is_cpu_target:
                    raise
                self._pipe = _build_pipe(-1, torch.float32)
                self.resolved_device = -1
                self.resolved_dtype = torch.float32
            return self._pipe
        except Exception:  # noqa: BLE001
            return None

    def estimate_depth_scales(
        self,
        frame: np.ndarray,
        boxes_xyxy: np.ndarray | list | None = None,
    ) -> np.ndarray | None:
        """Estimate relative per-box depth scales on a frame, or None when depth estimation is unavailable."""
        if frame is None or getattr(frame, "size", 0) == 0 or not monocular_depth_available():
            return None
        pipe = self._get_pipeline()
        if pipe is None:
            return None
        try:
            from PIL import Image

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            out = pipe(Image.fromarray(rgb))
            depth_img = out.get("depth") if isinstance(out, dict) else None
            if depth_img is None:
                return None
            depth = np.asarray(depth_img, dtype=float)
            if depth.ndim != 2 or depth.size == 0:
                return None
            if boxes_xyxy is None:
                return depth
            boxes = np.asarray(boxes_xyxy, dtype=float)
            if boxes.ndim != 2 or boxes.shape[0] == 0:
                return np.array([], dtype=float)
            dh, dw = depth.shape
            fh, fw = frame.shape[:2]
            sx, sy = dw / max(float(fw), 1.0), dh / max(float(fh), 1.0)
            vals = []
            for x1, y1, x2, y2 in boxes[:, :4]:
                ix1 = int(np.clip(np.floor(x1 * sx), 0, dw - 1))
                ix2 = int(np.clip(np.ceil(x2 * sx), ix1 + 1, dw))
                iy1 = int(np.clip(np.floor((y1 + 0.65 * (y2 - y1)) * sy), 0, dh - 1))
                iy2 = int(np.clip(np.ceil(y2 * sy), iy1 + 1, dh))
                patch = depth[iy1:iy2, ix1:ix2]
                vals.append(float(np.median(patch)) if patch.size else np.nan)
            arr = np.asarray(vals, dtype=float)
            fin = arr[np.isfinite(arr) & (arr > 1e-6)]
            if len(fin) == 0:
                return None
            return arr / float(np.median(fin))
        except Exception:  # noqa: BLE001
            return None


def estimate_depth_scales(
    frame: np.ndarray,
    boxes_xyxy: np.ndarray | list | None = None,
    model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
    device: str | int | None = None,
) -> np.ndarray | None:
    """Convenience wrapper returning monocular depth scale factors or None when unavailable."""
    if not monocular_depth_available():
        return None
    return DepthAnchor(model_id=model_id, device=device).estimate_depth_scales(frame, boxes_xyxy=boxes_xyxy)


# --------------------------------------------------------------------------- ego-hood masking & camera motion
def _iter_sampled_frame_pairs(
    frames_or_video: Any,
    n_samples: int = 16,
    active_area: tuple[int, int, int, int] | None = None,
) -> tuple[list[tuple[int, int, np.ndarray, np.ndarray]], int, int, float]:
    """Extract sampled (f0, f1, gray0, gray1) pairs from a video path or sequence of frames."""
    pairs: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    img_w, img_h, fps = 1280, 720, float(default_video_setting("fps", 30.0))
    if frames_or_video is None:
        return pairs, img_w, img_h, fps

    if isinstance(frames_or_video, (str, bytes)) or hasattr(frames_or_video, "__fspath__"):
        vpath = str(frames_or_video)
        if not vpath:
            return pairs, img_w, img_h, fps
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            return pairs, img_w, img_h, fps
        fps = float(cap.get(cv2.CAP_PROP_FPS) or default_video_setting("fps", 30.0))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        if active_area is not None:
            img_w = max(64, active_area[2] - active_area[0])
            img_h = max(64, active_area[3] - active_area[1])
        else:
            img_w, img_h = raw_w, raw_h
        step = max(1, min(3, round(fps / 15.0)))
        if total < step + 2:
            cap.release()
            return pairs, img_w, img_h, fps
        scale = min(1.0, 640.0 / max(img_w, 1))
        sw, sh = max(64, round(img_w * scale)), max(64, round(img_h * scale))
        idxs = np.linspace(0, max(0, total - 1 - step), max(2, min(n_samples, max(2, total // max(step, 1))))).astype(int)
        seen: set[int] = set()
        for fi in idxs:
            if int(fi) in seen:
                continue
            seen.add(int(fi))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok0, f0 = cap.read()
            ok1, f1 = False, None
            for _ in range(step):
                ok1, f1 = cap.read()
            if not ok0 or not ok1 or f0 is None or f1 is None:
                continue
            if active_area is not None:
                ax0, ay0, ax1, ay1 = active_area
                f0 = f0[ay0:ay1, ax0:ax1]
                f1 = f1[ay0:ay1, ax0:ax1]
            if f0.size == 0 or f1.size == 0:
                continue
            g0 = cv2.cvtColor(cv2.resize(f0, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) if (f0.shape[1] != sw or f0.shape[0] != sh) else (cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY) if f0.ndim == 3 else f0)
            g1 = cv2.cvtColor(cv2.resize(f1, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) if (f1.shape[1] != sw or f1.shape[0] != sh) else (cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY) if f1.ndim == 3 else f1)
            pairs.append((int(fi), int(fi + step), g0, g1))
        cap.release()
        return pairs, img_w, img_h, fps

    seq = list(frames_or_video) if not isinstance(frames_or_video, list) else frames_or_video
    if len(seq) < 2:
        return pairs, img_w, img_h, fps
    first = np.asarray(seq[0])
    if first.size == 0:
        return pairs, img_w, img_h, fps
    if active_area is not None:
        img_w = max(64, active_area[2] - active_area[0])
        img_h = max(64, active_area[3] - active_area[1])
    else:
        img_h, img_w = first.shape[:2]
    scale = min(1.0, 640.0 / max(img_w, 1))
    sw, sh = max(64, round(img_w * scale)), max(64, round(img_h * scale))
    step = 1
    idxs = np.linspace(0, len(seq) - 2, max(1, min(n_samples, len(seq) - 1))).astype(int)
    seen_s: set[int] = set()
    for fi in idxs:
        if int(fi) in seen_s:
            continue
        seen_s.add(int(fi))
        f0 = np.asarray(seq[int(fi)])
        f1 = np.asarray(seq[int(fi) + 1])
        if active_area is not None:
            ax0, ay0, ax1, ay1 = active_area
            f0 = f0[ay0:ay1, ax0:ax1]
            f1 = f1[ay0:ay1, ax0:ax1]
        g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY) if f0.ndim == 3 else f0
        g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY) if f1.ndim == 3 else f1
        if g0.shape[1] != sw or g0.shape[0] != sh:
            g0 = cv2.resize(g0, (sw, sh), interpolation=cv2.INTER_AREA)
            g1 = cv2.resize(g1, (sw, sh), interpolation=cv2.INTER_AREA)
        pairs.append((int(fi), int(fi + 1), g0, g1))
    return pairs, img_w, img_h, fps


def estimate_ego_hood_mask(
    frames_or_video: Any,
    detections_df: Any = None,
    img_w: int | None = None,
    img_h: int | None = None,
    n_samples: int = 16,
    active_area: tuple[int, int, int, int] | None = None,
    static_px_thresh: float = 0.45,
    fb_err_thresh: float = 1.5,
) -> np.ndarray:
    """Automatically estimate a binary validity mask (255 = open road/background, 0 = ego hood/cockpit).

    Identifies static camera-attached lower-frame components (motorcycle handlebars, mirrors, phone mount,
    instrument cluster, windshield, car hood/dashboard) by analyzing Shi-Tomasi corner persistence where
    pixel displacement |du, dv| < 0.45 px/frame across active motion frames while outer road regions
    exhibit divergent perspective expansion flow. Rejects forward-backward PyrLK flow errors > 1.5 px.
    """
    pairs, det_w, det_h, _ = _iter_sampled_frame_pairs(frames_or_video, n_samples=n_samples, active_area=active_area)
    w = int(img_w) if img_w is not None else det_w
    h = int(img_h) if img_h is not None else det_h
    mask = np.full((h, w), 255, dtype=np.uint8)

    # 1. Incorporate persistent stationary lower-frame boxes from detections_df if provided
    if (
        detections_df is not None
        and len(detections_df)
        and {"x1", "y1", "x2", "y2"}.issubset(detections_df.columns)
        and "track_id" in detections_df.columns
    ):
        for _, grp in detections_df.groupby("track_id"):
                if len(grp) < 4:
                    continue
                med_x1, med_y1, med_x2, med_y2 = (
                    float(grp["x1"].median()),
                    float(grp["y1"].median()),
                    float(grp["x2"].median()),
                    float(grp["y2"].median()),
                )
                bw, bh = med_x2 - med_x1, med_y2 - med_y1
                y2_std = float(grp["y2"].std()) if len(grp) > 1 else 0.0
                xc_std = float(((grp["x1"] + grp["x2"]) * 0.5).std()) if len(grp) > 1 else 0.0
                is_cockpit_box = (
                    (med_y2 >= 0.88 * h and bw >= 0.30 * w and y2_std < 0.06 * h and xc_std < 0.05 * w)
                    or (med_y2 >= 0.94 * h and bw >= 0.14 * w and y2_std < 0.02 * h)
                    or ((bw * bh) / max(float(w * h), 1.0) > 0.45 and y2_std < 0.06 * h)
                )
                if is_cockpit_box:
                    pad = max(4, int(0.01 * w))
                    y0 = max(int(0.45 * h), int(med_y1) - pad)
                    y1 = min(h, int(med_y2) + pad)
                    x0 = max(0, int(med_x1) - pad)
                    x1 = min(w, int(med_x2) + pad)
                    if y1 > y0 and x1 > x0:
                        mask[y0:y1, x0:x1] = 0

    if not pairs:
        return mask

    gh, gw = 18, 24
    static_votes = np.zeros((gh, gw), dtype=float)
    moving_votes = np.zeros((gh, gw), dtype=float)
    active_motion_frames = 0

    for f0, f1, g0, g1 in pairs:
        sh, sw = g0.shape[:2]
        scale_x, scale_y = w / float(sw), h / float(sh)
        scale_avg = 0.5 * (scale_x + scale_y)
        df_step = max(1, f1 - f0)

        p0 = cv2.goodFeaturesToTrack(g0, maxCorners=650, qualityLevel=0.003, minDistance=max(3, int(4 / scale_avg)))
        if p0 is None or len(p0) < 12:
            continue
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(19, 19), maxLevel=4)
        p0_back, st0, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, winSize=(19, 19), maxLevel=4)
        fb_err = np.hypot(*(p0.reshape(-1, 2) - p0_back.reshape(-1, 2)).T)
        valid = (st1.ravel() == 1) & (st0.ravel() == 1) & (fb_err <= float(fb_err_thresh))
        if int(valid.sum()) < 12:
            continue

        q0 = p0.reshape(-1, 2)[valid] * np.array([scale_x, scale_y], dtype=float)
        q1 = p1.reshape(-1, 2)[valid] * np.array([scale_x, scale_y], dtype=float)
        du = (q1[:, 0] - q0[:, 0]) / float(df_step)
        dv = (q1[:, 1] - q0[:, 1]) / float(df_step)
        disp = np.hypot(du, dv)

        # Check outer road belt (0.36..0.75 H, outer left/right road shoulders) for divergent expansion flow
        left_road = (q0[:, 1] >= 0.36 * h) & (q0[:, 1] <= 0.78 * h) & (q0[:, 0] <= 0.32 * w)
        right_road = (q0[:, 1] >= 0.36 * h) & (q0[:, 1] <= 0.78 * h) & (q0[:, 0] >= 0.68 * w)
        if int(left_road.sum()) < 3 or int(right_road.sum()) < 3:
            continue
        du_left = float(np.median(du[left_road]))
        du_right = float(np.median(du[right_road]))
        outer_disp = float(np.median(np.r_[disp[left_road], disp[right_road]]))
        # Divergent perspective expansion: right road flows right relative to left road (du_right - du_left > 0.6 px/frame)
        if outer_disp < 0.85 or (du_right - du_left) < 0.45:
            continue

        active_motion_frames += 1
        gx = np.clip((q0[:, 0] / max(w / float(gw), 1.0)).astype(int), 0, gw - 1)
        gy = np.clip((q0[:, 1] / max(h / float(gh), 1.0)).astype(int), 0, gh - 1)

        # Normalize against lower-cockpit vibration floor or strict pixel threshold
        for xi, yi, d_px in zip(gx, gy, disp):
            if yi < int(0.45 * gh):
                continue
            if d_px < float(static_px_thresh) or (yi >= int(0.55 * gh) and d_px < min(1.65, 0.25 * outer_disp)):
                static_votes[yi, xi] += 1.0
            elif d_px >= max(float(static_px_thresh) * 2.0, 0.45 * outer_disp):
                moving_votes[yi, xi] += 1.0

    if active_motion_frames >= 2:
        tot = static_votes + moving_votes
        static_ratio = np.where(tot >= 2.0, static_votes / np.maximum(tot, 1.0), 0.0)
        tile_h = h / float(gh)
        tile_w = w / float(gw)
        for r in range(int(0.45 * gh), gh):
            for c in range(gw):
                if static_ratio[r, c] >= 0.55:
                    y0 = max(int(0.45 * h), int(np.floor(r * tile_h)))
                    y1 = min(h, int(np.ceil((r + 1) * tile_h)))
                    x0 = max(0, int(np.floor(c * tile_w)))
                    x1 = min(w, int(np.ceil((c + 1) * tile_w)))
                    mask[y0:y1, x0:x1] = 0

    return mask


def estimate_frame_ego_translations(
    frames_or_video: Any,
    H: np.ndarray | None = None,
    detections_df: Any = None,
    fps: float = 30.0,
    img_w: int = 1280,
    img_h: int = 720,
    ego_mask: np.ndarray | None = None,
    active_area: tuple[int, int, int, int] | None = None,
    n_samples: int = 24,
) -> dict[str, Any]:
    """Estimate per-interval ego-camera ground translations using RANSAC/IRLS outside dynamic boxes & ego hood mask.

    Rejects forward-backward optical flow failures (|p_t - p_hat_t| > 1.5 px), masks out ego-vehicle cockpit/hood
    components, and computes per-interval & clip-level ego_motion_confidence (0..1) and camera_stability (0..1).
    """
    if ego_mask is None:
        ego_mask = estimate_ego_hood_mask(
            frames_or_video, detections_df=detections_df, img_w=img_w, img_h=img_h,
            n_samples=min(n_samples, 16), active_area=active_area,
        )
    pairs, det_w, det_h, det_fps = _iter_sampled_frame_pairs(
        frames_or_video, n_samples=n_samples, active_area=active_area,
    )
    w = int(img_w) if img_w else det_w
    h = int(img_h) if img_h else det_h
    eff_fps = float(fps) if fps and fps > 0 else det_fps
    if H is None:
        H = default_homography(w, h)
    v_h = homography_horizon_y(H, w)
    min_road_y = max(0.36 * h, (float(v_h) + 0.04 * h) if (v_h is not None and 0 < v_h < 0.70 * h) else 0.36 * h)

    by_frame: dict[int, Any] = {}
    if detections_df is not None and len(detections_df) and "frame" in detections_df.columns:
        by_frame = {int(f): g for f, g in detections_df.groupby("frame")}

    translations: list[dict[str, Any]] = []
    confidences: list[float] = []
    stabilities: list[float] = []

    for f0, f1, g0, g1 in pairs:
        sh, sw = g0.shape[:2]
        sx, sy = w / float(sw), h / float(sh)
        dt = max(1, f1 - f0) / max(eff_fps, 1e-3)

        step_mask = cv2.resize(ego_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) if (ego_mask.shape[1] != sw or ego_mask.shape[0] != sh) else ego_mask.copy()
        boxes0 = by_frame.get(f0)
        if boxes0 is not None:
            for r in boxes0.itertuples():
                step_mask[
                    max(0, int(r.y1 / sy) - 4):min(sh, int(r.y2 / sy) + 4),
                    max(0, int(r.x1 / sx) - 4):min(sw, int(r.x2 / sx) + 4),
                ] = 0

        p0 = cv2.goodFeaturesToTrack(g0, maxCorners=600, qualityLevel=0.004, minDistance=4, mask=step_mask)
        if p0 is None or len(p0) < 8:
            translations.append({"f0": f0, "f1": f1, "dx_m": 0.0, "dy_m": 0.0, "speed_mps": 0.0, "confidence": 0.0, "inlier_ratio": 0.0})
            confidences.append(0.0)
            continue

        p1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=4)
        p0_back, st0, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, winSize=(21, 21), maxLevel=4)
        fb_err = np.hypot(*(p0.reshape(-1, 2) - p0_back.reshape(-1, 2)).T)
        good = (st1.ravel() == 1) & (st0.ravel() == 1) & (fb_err <= 1.5)
        if int(good.sum()) < 8:
            translations.append({"f0": f0, "f1": f1, "dx_m": 0.0, "dy_m": 0.0, "speed_mps": 0.0, "confidence": 0.0, "inlier_ratio": 0.0})
            confidences.append(0.0)
            continue

        a_px = p0.reshape(-1, 2)[good] * np.array([sx, sy], dtype=float)
        b_px = p1.reshape(-1, 2)[good] * np.array([sx, sy], dtype=float)

        # Estimate sky/horizon rotation jitter for camera_stability
        sky_m = a_px[:, 1] < (min_road_y - 0.04 * h)
        if int(sky_m.sum()) >= 4:
            sky_jitter = float(np.median(np.hypot(*(b_px[sky_m] - a_px[sky_m]).T))) / max(f1 - f0, 1)
            stabilities.append(float(np.clip(np.exp(-0.12 * max(sky_jitter - 0.5, 0.0)), 0.1, 1.0)))
        else:
            stabilities.append(0.85)

        road_m = (
            (a_px[:, 1] >= min_road_y)
            & (b_px[:, 1] >= min_road_y)
            & (a_px[:, 1] <= 0.90 * h)
            & (a_px[:, 0] >= 0.05 * w)
            & (a_px[:, 0] <= 0.95 * w)
        )
        if int(road_m.sum()) < 8:
            translations.append({"f0": f0, "f1": f1, "dx_m": 0.0, "dy_m": 0.0, "speed_mps": 0.0, "confidence": 0.0, "inlier_ratio": 0.0})
            confidences.append(0.0)
            continue

        ga = pixels_to_metres(H, a_px[road_m])
        gb = pixels_to_metres(H, b_px[road_m])
        fin = np.isfinite(ga).all(1) & np.isfinite(gb).all(1) & (np.hypot(ga[:, 0], ga[:, 1]) <= 42.0) & (np.hypot(gb[:, 0], gb[:, 1]) <= 42.0)
        ga, gb = ga[fin], gb[fin]
        if len(ga) < 8:
            translations.append({"f0": f0, "f1": f1, "dx_m": 0.0, "dy_m": 0.0, "speed_mps": 0.0, "confidence": 0.0, "inlier_ratio": 0.0})
            confidences.append(0.0)
            continue

        M, inl = cv2.estimateAffinePartial2D(
            ga.astype(np.float32), gb.astype(np.float32),
            method=cv2.RANSAC, ransacReprojThreshold=0.45, maxIters=400,
        )
        if M is None or inl is None or int(inl.sum()) < 6:
            translations.append({"f0": f0, "f1": f1, "dx_m": 0.0, "dy_m": 0.0, "speed_mps": 0.0, "confidence": 0.0, "inlier_ratio": 0.0})
            confidences.append(0.0)
            continue

        inl_mask = inl.ravel() == 1
        inl_ratio = float(inl_mask.mean())
        ang = float(np.arctan2(M[1, 0], M[0, 0]))
        c_a, s_a = np.cos(ang), np.sin(ang)
        R = np.array([[c_a, -s_a], [s_a, c_a]], dtype=float)
        res_vec = gb[inl_mask] - ga[inl_mask] @ R.T
        # IRLS Huber refinement on RANSAC inliers
        t_est = np.median(res_vec, axis=0)
        for _ in range(3):
            err = np.linalg.norm(res_vec - t_est[None, :], axis=1)
            w_irls = 1.0 / np.maximum(err, 0.12)
            t_est = np.average(res_vec, axis=0, weights=w_irls)

        # Ego translation in camera frame = -R^T * t_est
        ego_d = -(R.T @ t_est)
        sp_mps = float(np.hypot(ego_d[0], ego_d[1])) / dt
        if sp_mps > 45.0:
            ego_d[:] = 0.0
            sp_mps = 0.0
            inl_ratio = 0.0
        conf = float(np.clip(inl_ratio * min(1.0, int(inl_mask.sum()) / 24.0), 0.0, 1.0))
        confidences.append(conf)
        translations.append({
            "f0": f0,
            "f1": f1,
            "dx_m": float(ego_d[0]),
            "dy_m": float(ego_d[1]),
            "speed_mps": float(sp_mps),
            "confidence": round(conf, 3),
            "inlier_ratio": round(inl_ratio, 3),
        })

    ego_conf = float(np.median(confidences)) if confidences else 0.0
    cam_stab = float(np.median(stabilities)) if stabilities else 0.85
    speeds = [t["speed_mps"] for t in translations if t["confidence"] >= 0.25]
    med_speed = float(np.median(speeds)) if speeds else 0.0

    return {
        "translations": translations,
        "ego_hood_mask": ego_mask,
        "ego_motion_confidence": round(ego_conf, 3),
        "camera_stability": round(cam_stab, 3),
        "median_speed_mps": round(med_speed, 3),
        "camera_mode": "moving" if med_speed >= 1.0 else "static",
    }


def detect_camera_motion(
    frames_or_video: Any,
    H: np.ndarray | None = None,
    detections_df: Any = None,
    fps: float = 30.0,
    img_w: int = 1280,
    img_h: int = 720,
    active_area: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Classify camera regime ('moving' vs 'static') with ego-hood masking, confidence, and stability."""
    res = estimate_frame_ego_translations(
        frames_or_video, H=H, detections_df=detections_df, fps=fps,
        img_w=img_w, img_h=img_h, active_area=active_area,
    )
    return {
        "camera": res["camera_mode"],
        "median_speed_mps": res["median_speed_mps"],
        "ego_motion_confidence": res["ego_motion_confidence"],
        "camera_stability": res["camera_stability"],
        "ego_hood_mask": res["ego_hood_mask"],
    }



