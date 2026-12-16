"""Ego-camera-aligned directional zone classification for forward-facing dashcams."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ..tracking.tracker import VRU_CLASSES, normalize_class_name
from ..utils.config import get

ZONE_ORDER: tuple[str, ...] = ("front", "left-front", "right-front", "peripheral", "rear")
FORWARD_ZONES: frozenset[str] = frozenset({"front", "left-front", "right-front"})


def _zone_cfg(overrides: dict[str, Any] | None = None) -> dict[str, float]:
    cfg = {
        "ego_lane_half_width_m": float(get("live_guidance", "zones", "ego_lane_half_width_m", default=1.8)),
        "front_angle_deg": float(get("live_guidance", "zones", "front_angle_deg", default=15.0)),
        "side_angle_deg": float(get("live_guidance", "zones", "side_angle_deg", default=55.0)),
        "min_forward_m": float(get("live_guidance", "zones", "min_forward_m", default=0.5)),
        "uncalibrated_fov_deg": float(get("live_guidance", "zones", "uncalibrated_fov_deg", default=70.0)),
        "uncalibrated_left_u": float(get("live_guidance", "zones", "uncalibrated_left_u", default=0.35)),
        "uncalibrated_right_u": float(get("live_guidance", "zones", "uncalibrated_right_u", default=0.65)),
        "lateral_converge_mps": float(get("live_guidance", "zones", "lateral_converge_mps", default=0.3)),
    }
    if overrides:
        for k, v in overrides.items():
            if k in cfg and v is not None:
                cfg[k] = float(v)
    return cfg


def rotate_to_ego_frame(
    dx: float,
    dy: float,
    ego_heading_rad: float,
    *,
    heading_from_plus_y: bool = False,
) -> tuple[float, float]:
    """Rotate world displacement ``(dx, dy)`` into ego-camera-forward frame ``(x_lat, y_fwd)``.

    By default, ``ego_heading_rad`` follows the repository's world-velocity convention
    ``atan2(vy, vx)`` (so ``+pi/2`` points along ``+y`` and ``0`` points along ``+x``).
    The returned ``y_fwd`` points strictly along ego heading, and ``x_lat`` is the signed
    lateral offset (left < 0, right > 0).
    """
    if heading_from_plus_y:
        c = math.cos(-ego_heading_rad)
        s = math.sin(-ego_heading_rad)
        x_lat = dx * c - dy * s
        y_fwd = dx * s + dy * c
        return float(x_lat), float(y_fwd)

    # Standard atan2(vy, vx) heading: forward unit = (cos(psi), sin(psi)),
    # right unit = (sin(psi), -cos(psi)) which equals R(-(psi - pi/2)) rotation.
    c_psi = math.cos(ego_heading_rad)
    s_psi = math.sin(ego_heading_rad)
    y_fwd = dx * c_psi + dy * s_psi
    x_lat = dx * s_psi - dy * c_psi
    return float(x_lat), float(y_fwd)


def classify_zone_calibrated(
    target_x: float,
    target_y: float,
    *,
    ego_x: float = 0.0,
    ego_y: float = 0.0,
    ego_heading_rad: float = 0.5 * math.pi,
    target_vx: float | None = None,
    target_vy: float | None = None,
    ego_vx: float = 0.0,
    ego_vy: float = 0.0,
    heading_from_plus_y: bool = False,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a road user's ground-plane position into forward/side/peripheral/rear zones."""
    cfg = _zone_cfg(config)
    vals = (target_x, target_y, ego_x, ego_y, ego_heading_rad)
    if not all(v is not None and math.isfinite(float(v)) for v in vals):
        return {
            "zone": "unknown",
            "x_lat_m": None,
            "y_fwd_m": None,
            "bearing_deg": None,
            "distance_m": None,
            "closing_speed_mps": None,
            "v_lat_rel_mps": None,
            "v_fwd_rel_mps": None,
            "converging_to_ego_lane": False,
            "is_forward": False,
            "zone_mode": "invalid",
        }

    dx = float(target_x) - float(ego_x)
    dy = float(target_y) - float(ego_y)
    x_lat, y_fwd = rotate_to_ego_frame(
        dx, dy, float(ego_heading_rad), heading_from_plus_y=heading_from_plus_y
    )
    dist_m = math.hypot(x_lat, y_fwd)

    lane_hw = cfg["ego_lane_half_width_m"]
    front_deg = cfg["front_angle_deg"]
    side_deg = cfg["side_angle_deg"]
    min_fwd = cfg["min_forward_m"]

    if y_fwd <= 0.0:
        zone = "rear"
        bearing_deg = math.degrees(math.atan2(x_lat, y_fwd)) if dist_m > 1e-6 else 180.0
        is_forward = False
    else:
        bearing_deg = math.degrees(math.atan2(x_lat, max(y_fwd, min_fwd)))
        if abs(x_lat) <= lane_hw or abs(bearing_deg) <= front_deg:
            zone = "front"
        elif -side_deg <= bearing_deg < -front_deg and x_lat < -lane_hw:
            zone = "left-front"
        elif front_deg < bearing_deg <= side_deg and x_lat > lane_hw:
            zone = "right-front"
        else:
            zone = "peripheral"
        is_forward = zone in FORWARD_ZONES

    closing_speed_mps: float | None = None
    v_lat_rel: float | None = None
    v_fwd_rel: float | None = None
    converging = False
    if (
        target_vx is not None
        and target_vy is not None
        and math.isfinite(float(target_vx))
        and math.isfinite(float(target_vy))
        and math.isfinite(float(ego_vx))
        and math.isfinite(float(ego_vy))
    ):
        dvx = float(target_vx) - float(ego_vx)
        dvy = float(target_vy) - float(ego_vy)
        v_lat_rel, v_fwd_rel = rotate_to_ego_frame(
            dvx, dvy, float(ego_heading_rad), heading_from_plus_y=heading_from_plus_y
        )
        if dist_m > 1e-3:
            closing_speed_mps = -(dx * dvx + dy * dvy) / dist_m
        else:
            closing_speed_mps = -v_fwd_rel
        conv_thr = cfg["lateral_converge_mps"]
        converging = (x_lat < -lane_hw and v_lat_rel > conv_thr) or (
            x_lat > lane_hw and v_lat_rel < -conv_thr
        )

    return {
        "zone": zone,
        "x_lat_m": round(x_lat, 3),
        "y_fwd_m": round(y_fwd, 3),
        "bearing_deg": round(bearing_deg, 2),
        "distance_m": round(dist_m, 3),
        "closing_speed_mps": round(closing_speed_mps, 3) if closing_speed_mps is not None else None,
        "v_lat_rel_mps": round(v_lat_rel, 3) if v_lat_rel is not None else None,
        "v_fwd_rel_mps": round(v_fwd_rel, 3) if v_fwd_rel is not None else None,
        "converging_to_ego_lane": bool(converging),
        "is_forward": is_forward,
        "zone_mode": "calibrated",
    }


def classify_zone_pixel(
    cx_norm: float,
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Uncalibrated pixel-column fallback using normalized horizontal center ``u = cx / W``."""
    cfg = _zone_cfg(config)
    u = float(cx_norm) if (cx_norm is not None and math.isfinite(float(cx_norm))) else 0.5
    u = max(0.0, min(1.0, u))
    left_u = cfg["uncalibrated_left_u"]
    right_u = cfg["uncalibrated_right_u"]
    fov_deg = cfg["uncalibrated_fov_deg"]

    if u < left_u:
        zone = "left-front"
    elif u <= right_u:
        zone = "front"
    else:
        zone = "right-front"

    bearing_deg = (u - 0.5) * fov_deg
    return {
        "zone": zone,
        "x_lat_m": None,
        "y_fwd_m": None,
        "bearing_deg": round(bearing_deg, 2),
        "distance_m": None,
        "closing_speed_mps": None,
        "v_lat_rel_mps": None,
        "v_fwd_rel_mps": None,
        "converging_to_ego_lane": False,
        "is_forward": True,
        "zone_mode": "pixel_fallback",
        "u_norm": round(u, 4),
    }


def _extract_cx_norm(track: dict[str, Any], frame_width: int) -> float:
    if "u_norm" in track and track["u_norm"] is not None:
        return float(track["u_norm"])
    w = max(float(frame_width or 1280), 1.0)
    if "x1" in track and "x2" in track:
        return 0.5 * (float(track["x1"]) + float(track["x2"])) / w
    if "box" in track and isinstance(track["box"], (list, tuple)) and len(track["box"]) >= 4:
        return 0.5 * (float(track["box"][0]) + float(track["box"][2])) / w
    if "cx" in track and track["cx"] is not None:
        return float(track["cx"]) / w
    if "u" in track and track["u"] is not None:
        return float(track["u"]) / w
    return 0.5


def classify_directional_zones(
    tracks: Sequence[dict[str, Any]],
    *,
    ego_state: dict[str, Any] | None = None,
    frame_width: int = 1280,
    calibrated: bool = True,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Classify a list of tracked road users into dashcam directional zones."""
    ego = ego_state or {}
    ego_x = float(ego.get("x", 0.0))
    ego_y = float(ego.get("y", 0.0))
    ego_vx = float(ego.get("vx", 0.0)) if ego.get("vx") is not None else 0.0
    ego_vy = float(ego.get("vy", 0.0)) if ego.get("vy") is not None else 0.0
    ego_hdg_raw = ego.get("heading")
    if ego_hdg_raw is not None and math.isfinite(float(ego_hdg_raw)):
        ego_hdg = float(ego_hdg_raw)
    elif math.hypot(ego_vx, ego_vy) > 0.3:
        ego_hdg = math.atan2(ego_vy, ego_vx)
    else:
        ego_hdg = 0.5 * math.pi
    heading_from_plus_y = bool(ego.get("heading_from_plus_y", False))

    results: list[dict[str, Any]] = []
    for tr in tracks:
        if not isinstance(tr, dict):
            continue
        raw_cls = str(tr.get("cls") or tr.get("class") or "car")
        cls_norm = normalize_class_name(raw_cls) or raw_cls.lower()
        tid = int(tr.get("id", tr.get("track_id", 0)))
        cx_norm = _extract_cx_norm(tr, frame_width)

        tx = tr.get("x", tr.get("gx"))
        ty = tr.get("y", tr.get("gy"))
        has_world = (
            calibrated
            and tx is not None
            and ty is not None
            and math.isfinite(float(tx))
            and math.isfinite(float(ty))
            and math.isfinite(ego_x)
            and math.isfinite(ego_y)
        )
        if has_world:
            zinfo = classify_zone_calibrated(
                float(tx),
                float(ty),
                ego_x=ego_x,
                ego_y=ego_y,
                ego_heading_rad=ego_hdg,
                target_vx=tr.get("vx"),
                target_vy=tr.get("vy"),
                ego_vx=ego_vx,
                ego_vy=ego_vy,
                heading_from_plus_y=heading_from_plus_y,
                config=config,
            )
            zinfo["u_norm"] = round(max(0.0, min(1.0, cx_norm)), 4)
        else:
            zinfo = classify_zone_pixel(cx_norm, config=config)

        results.append({
            **tr,
            "id": tid,
            "cls": cls_norm,
            "vru": bool(tr.get("vru", cls_norm in VRU_CLASSES)),
            **zinfo,
        })
    return results
