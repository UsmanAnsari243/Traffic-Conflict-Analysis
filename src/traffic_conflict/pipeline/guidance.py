"""Validity-gated distance, closing-speed, and safe-speed guidance for dashcam streams."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ..tracking.tracker import VRU_CLASSES, normalize_class_name
from ..utils.config import get
from .directional_zones import FORWARD_ZONES, classify_directional_zones

SEVERITY_RANK: dict[str, int] = {
    "clear": 0,
    "caution": 1,
    "urgent": 2,
    "critical": 3,
}


def _guidance_cfg(overrides: dict[str, Any] | None = None) -> dict[str, float]:
    cfg = {
        "reaction_time_s": float(get("live_guidance", "guidance", "reaction_time_s", default=1.2)),
        "comfort_decel_mps2": float(get("live_guidance", "guidance", "comfort_decel_mps2", default=3.4)),
        "margin_vru_m": float(get("live_guidance", "guidance", "margin_vru_m", default=4.0)),
        "margin_vehicle_m": float(get("live_guidance", "guidance", "margin_vehicle_m", default=2.5)),
        "parked_speed_mps": float(get("live_guidance", "guidance", "parked_speed_mps", default=0.5)),
        "parked_lateral_m": float(get("live_guidance", "guidance", "parked_lateral_m", default=1.8)),
        "critical_ttc_s": float(get("live_guidance", "guidance", "critical_ttc_s", default=1.5)),
        "critical_ttc_vru_s": float(get("live_guidance", "guidance", "critical_ttc_vru_s", default=2.0)),
        "critical_closing_mps": float(get("live_guidance", "guidance", "critical_closing_mps", default=1.0)),
        "critical_min_conf": float(get("live_guidance", "guidance", "critical_min_conf", default=0.45)),
        "critical_encroach_dist_m": float(get("live_guidance", "guidance", "critical_encroach_dist_m", default=6.0)),
        "urgent_ttc_s": float(get("live_guidance", "guidance", "urgent_ttc_s", default=2.8)),
        "urgent_ttc_vru_s": float(get("live_guidance", "guidance", "urgent_ttc_vru_s", default=3.5)),
        "urgent_safe_dist_ratio": float(get("live_guidance", "guidance", "urgent_safe_dist_ratio", default=0.8)),
        "caution_closing_mps": float(get("live_guidance", "guidance", "caution_closing_mps", default=0.5)),
        "opening_closing_mps": float(get("live_guidance", "guidance", "opening_closing_mps", default=0.2)),
        "speed_margin_kmh": float(get("live_guidance", "guidance", "speed_margin_kmh", default=5.0)),
        "closing_speed_ema_alpha": float(get("live_guidance", "guidance", "closing_speed_ema_alpha", default=0.45)),
        "uncalibrated_looming_area_ratio": float(
            get("live_guidance", "guidance", "uncalibrated_looming_area_ratio", default=0.08)
        ),
        "peripheral_closing_speed_mps": float(
            get("live_guidance", "zones", "peripheral_closing_speed_mps", default=2.0)
        ),
        "peripheral_ttc_s": float(get("live_guidance", "zones", "peripheral_ttc_s", default=3.0)),
    }
    if overrides:
        for k, v in overrides.items():
            if k in cfg and v is not None:
                cfg[k] = float(v)
    return cfg


def safe_stopping_distance_m(
    ego_speed_mps: float,
    target_speed_mps: float,
    *,
    vru: bool = False,
    config: dict[str, Any] | None = None,
) -> float:
    """Compute comfortable safe stopping envelope ``d_safe`` in metres."""
    cfg = _guidance_cfg(config)
    v_e = max(0.0, float(ego_speed_mps))
    v_t = max(0.0, float(target_speed_mps))
    m_class = cfg["margin_vru_m"] if vru else cfg["margin_vehicle_m"]
    decel = max(0.5, cfg["comfort_decel_mps2"])
    kinematic_diff = max(0.0, (v_e * v_e) - (v_t * v_t))
    return v_e * cfg["reaction_time_s"] + kinematic_diff / (2.0 * decel) + m_class


def _zone_spoken(zone: str) -> str:
    return {
        "front": "ahead",
        "left-front": "left front",
        "right-front": "right front",
        "peripheral": "cross-path",
        "rear": "behind",
    }.get(zone, zone)


def _cls_spoken(cls_name: str) -> str:
    if cls_name == "person":
        return "pedestrian"
    if cls_name == "bicycle":
        return "cyclist"
    return cls_name


class DirectionalGuidanceEngine:
    """Computes directional distance, closing speed, and speed advisories for dashcam tracks."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config
        self._cfg = _guidance_cfg(config)
        self._prev_dist: dict[int, tuple[float, float]] = {}
        self._smoothed_closing: dict[int, float] = {}

    def reset(self) -> None:
        self._prev_dist.clear()
        self._smoothed_closing.clear()

    def _smooth_closing_speed(
        self,
        tid: int,
        raw_closing: float | None,
        dist_m: float,
        timestamp_s: float,
    ) -> float:
        cand = raw_closing
        if cand is None or not math.isfinite(float(cand)):
            prev = self._prev_dist.get(tid)
            if prev is not None and timestamp_s > prev[0] + 1e-4:
                cand = (prev[1] - dist_m) / (timestamp_s - prev[0])
            else:
                cand = 0.0
        self._prev_dist[tid] = (timestamp_s, dist_m)
        alpha = self._cfg["closing_speed_ema_alpha"]
        prev_ema = self._smoothed_closing.get(tid)
        smoothed = float(cand) if prev_ema is None else (alpha * float(cand) + (1.0 - alpha) * prev_ema)
        self._smoothed_closing[tid] = smoothed
        return smoothed

    def evaluate(
        self,
        tracks: Sequence[dict[str, Any]],
        *,
        ego_state: dict[str, Any] | None = None,
        frame_width: int = 1280,
        frame_height: int = 720,
        calibrated: bool = True,
        timestamp_s: float = 0.0,
    ) -> dict[str, Any]:
        """Classify tracked objects by directional zone and compute actionable speed guidance."""
        cfg = self._cfg
        ego = ego_state or {}
        ego_motion = str(ego.get("ego_motion", "measured"))
        raw_ego_kmh = ego.get("ego_speed_kmh")
        raw_ego_mps = ego.get("speed_mps", ego.get("speed"))
        if raw_ego_mps is not None and math.isfinite(float(raw_ego_mps)):
            ego_spd_mps: float | None = max(0.0, float(raw_ego_mps))
        elif raw_ego_kmh is not None and math.isfinite(float(raw_ego_kmh)):
            ego_spd_mps = max(0.0, float(raw_ego_kmh) / 3.6)
        elif math.isfinite(float(ego.get("vx", 0.0))) and math.isfinite(float(ego.get("vy", 0.0))):
            ego_spd_mps = math.hypot(float(ego.get("vx", 0.0)), float(ego.get("vy", 0.0)))
        else:
            ego_spd_mps = None

        ego_valid = (
            calibrated
            and ego_motion != "unmeasured"
            and ego_spd_mps is not None
            and math.isfinite(ego_spd_mps)
        )

        zoned = classify_directional_zones(
            tracks,
            ego_state=ego,
            frame_width=frame_width,
            calibrated=calibrated,
            config=self.config,
        )

        active_ids: set[int] = set()
        alerts: list[dict[str, Any]] = []
        frame_area = max(float(frame_width or 1280) * float(frame_height or 720), 1.0)

        for item in zoned:
            tid = int(item.get("id", 0))
            active_ids.add(tid)
            cls_name = normalize_class_name(str(item.get("cls", "car"))) or str(item.get("cls", "car")).lower()
            vru = bool(item.get("vru", cls_name in VRU_CLASSES))
            zone = str(item.get("zone", "front"))
            conf = float(item.get("conf", 0.7)) if item.get("conf") is not None else 0.7
            if not math.isfinite(conf):
                conf = 0.0
            meas_val = str(item.get("measurement_validity", "valid"))

            # Target speed in m/s
            if item.get("speed") is not None and math.isfinite(float(item["speed"])):
                tgt_spd_mps = max(0.0, float(item["speed"]))
            elif item.get("speed_kmh") is not None and math.isfinite(float(item["speed_kmh"])):
                tgt_spd_mps = max(0.0, float(item["speed_kmh"]) / 3.6)
            elif (
                item.get("vx") is not None
                and item.get("vy") is not None
                and math.isfinite(float(item["vx"]))
                and math.isfinite(float(item["vy"]))
            ):
                tgt_spd_mps = math.hypot(float(item["vx"]), float(item["vy"]))
            else:
                tgt_spd_mps = 0.0

            # Distance in m
            raw_d = item.get("distance_m")
            d_finite = raw_d is not None and math.isfinite(float(raw_d)) and float(raw_d) >= 0.0
            d_m = float(raw_d) if d_finite else None

            # Filter rear objects from forward advisories
            if zone == "rear":
                alerts.append({
                    "track_id": tid,
                    "cls": cls_name,
                    "cls_spoken": _cls_spoken(cls_name),
                    "vru": vru,
                    "zone": zone,
                    "zone_spoken": _zone_spoken(zone),
                    "severity": "clear",
                    "action": "none",
                    "mode": "filtered_rear",
                    "parked_static": False,
                    "suppressed_reason": "rear",
                    "distance_m": round(d_m, 2) if d_m is not None else None,
                    "closing_speed_mps": None,
                    "ttc_ego_s": None,
                    "d_safe_m": None,
                    "recommended_speed_kmh": None,
                    "confidence": round(conf, 3),
                    "x_lat_m": item.get("x_lat_m"),
                    "y_fwd_m": item.get("y_fwd_m"),
                    "bearing_deg": item.get("bearing_deg"),
                    "instruction": "",
                })
                continue

            metric_ok = bool(ego_valid and meas_val == "valid" and d_m is not None and item.get("zone_mode") == "calibrated")
            if not metric_ok:
                # Spatial pixel-zone proximity awareness only (NO fabricated metres or numeric speed)
                area_ratio = 0.0
                if all(k in item for k in ("x1", "y1", "x2", "y2")):
                    bw = max(0.0, float(item["x2"]) - float(item["x1"]))
                    bh = max(0.0, float(item["y2"]) - float(item["y1"]))
                    area_ratio = (bw * bh) / frame_area
                elif "box" in item and isinstance(item["box"], (list, tuple)) and len(item["box"]) >= 4:
                    bx = item["box"]
                    area_ratio = max(0.0, (float(bx[2]) - float(bx[0])) * (float(bx[3]) - float(bx[1]))) / frame_area
                risk_lvl = str(item.get("risk_level", item.get("level", "safe"))).lower()
                is_close_pixel = area_ratio >= cfg["uncalibrated_looming_area_ratio"] or risk_lvl in ("medium", "high")
                sev = "caution" if (zone in FORWARD_ZONES and is_close_pixel) else "clear"
                act = "monitor" if sev == "caution" else "none"
                instr = (
                    f"{_cls_spoken(cls_name).title()} {_zone_spoken(zone)} (uncalibrated proximity)"
                    if sev == "caution"
                    else ""
                )
                alerts.append({
                    "track_id": tid,
                    "cls": cls_name,
                    "cls_spoken": _cls_spoken(cls_name),
                    "vru": vru,
                    "zone": zone,
                    "zone_spoken": _zone_spoken(zone),
                    "severity": sev,
                    "action": act,
                    "mode": "pixel_proximity",
                    "parked_static": False,
                    "suppressed_reason": "uncalibrated" if not calibrated else (
                        "ego_unmeasured" if ego_motion == "unmeasured" else f"measurement_{meas_val}"
                    ),
                    "distance_m": None,
                    "closing_speed_mps": None,
                    "ttc_ego_s": None,
                    "d_safe_m": None,
                    "recommended_speed_kmh": None,
                    "confidence": round(conf, 3),
                    "x_lat_m": None,
                    "y_fwd_m": None,
                    "bearing_deg": item.get("bearing_deg"),
                    "instruction": instr,
                })
                continue

            assert d_m is not None and ego_spd_mps is not None
            raw_v_close = item.get("closing_speed_mps")
            v_close = self._smooth_closing_speed(tid, raw_v_close, d_m, float(timestamp_s))
            ttc_ego = (d_m / v_close) if v_close > 0.3 else None
            d_safe = safe_stopping_distance_m(ego_spd_mps, tgt_spd_mps, vru=vru, config=self.config)

            x_lat = item.get("x_lat_m")
            converging = bool(item.get("converging_to_ego_lane", False))
            outside_lane = x_lat is not None and abs(float(x_lat)) > cfg["parked_lateral_m"]
            is_static = tgt_spd_mps < cfg["parked_speed_mps"] or bool(item.get("parked", False))
            parked_static = bool(is_static and outside_lane and not converging)

            # Peripheral filtering unless fast cross-path convergence
            if zone == "peripheral":
                fast_cross = (
                    converging
                    and v_close >= cfg["peripheral_closing_speed_mps"]
                    and ttc_ego is not None
                    and ttc_ego < cfg["peripheral_ttc_s"]
                )
                if not fast_cross:
                    alerts.append({
                        "track_id": tid,
                        "cls": cls_name,
                        "cls_spoken": _cls_spoken(cls_name),
                        "vru": vru,
                        "zone": zone,
                        "zone_spoken": _zone_spoken(zone),
                        "severity": "clear",
                        "action": "none",
                        "mode": "metric",
                        "parked_static": parked_static,
                        "suppressed_reason": "peripheral_non_converging",
                        "distance_m": round(d_m, 2),
                        "closing_speed_mps": round(v_close, 2),
                        "ttc_ego_s": round(ttc_ego, 2) if ttc_ego is not None else None,
                        "d_safe_m": round(d_safe, 2),
                        "recommended_speed_kmh": None,
                        "confidence": round(conf, 3),
                        "x_lat_m": x_lat,
                        "y_fwd_m": item.get("y_fwd_m"),
                        "bearing_deg": item.get("bearing_deg"),
                        "instruction": "",
                    })
                    continue

            # Parked/roadside static suppression
            if parked_static:
                alerts.append({
                    "track_id": tid,
                    "cls": cls_name,
                    "cls_spoken": _cls_spoken(cls_name),
                    "vru": vru,
                    "zone": zone,
                    "zone_spoken": _zone_spoken(zone),
                    "severity": "clear",
                    "action": "none",
                    "mode": "metric",
                    "parked_static": True,
                    "suppressed_reason": "parked_static",
                    "distance_m": round(d_m, 2),
                    "closing_speed_mps": round(v_close, 2),
                    "ttc_ego_s": round(ttc_ego, 2) if ttc_ego is not None else None,
                    "d_safe_m": round(d_safe, 2),
                    "recommended_speed_kmh": None,
                    "confidence": round(conf, 3),
                    "x_lat_m": x_lat,
                    "y_fwd_m": item.get("y_fwd_m"),
                    "bearing_deg": item.get("bearing_deg"),
                    "instruction": "",
                })
                continue

            crit_ttc = cfg["critical_ttc_vru_s"] if vru else cfg["critical_ttc_s"]
            urg_ttc = cfg["urgent_ttc_vru_s"] if vru else cfg["urgent_ttc_s"]
            ego_kmh = ego_spd_mps * 3.6
            tgt_kmh = tgt_spd_mps * 3.6
            cls_lbl = _cls_spoken(cls_name)
            zone_lbl = _zone_spoken(zone)

            is_critical = (
                ttc_ego is not None
                and ttc_ego < crit_ttc
                and v_close > cfg["critical_closing_mps"]
                and conf >= cfg["critical_min_conf"]
            ) or (d_m < cfg["critical_encroach_dist_m"] and v_close > cfg["opening_closing_mps"])

            is_urgent = (
                (ttc_ego is not None and ttc_ego < urg_ttc and v_close > cfg["opening_closing_mps"])
                or (d_m < cfg["urgent_safe_dist_ratio"] * d_safe and v_close > cfg["opening_closing_mps"])
            )

            is_caution = (
                (d_m < d_safe and v_close > cfg["caution_closing_mps"])
                or (zone in ("left-front", "right-front") and converging and v_close > cfg["opening_closing_mps"])
            )

            if is_critical:
                severity = "critical"
                action = "brake_now"
                rec_kmh: float | None = 0.0
                instr = f"Brake now! {cls_lbl.title()} {zone_lbl} at {d_m:.0f} metres"
            elif is_urgent:
                severity = "urgent"
                action = "slow_down"
                rec_val = max(0.0, min(ego_kmh, tgt_kmh) - cfg["speed_margin_kmh"])
                if tgt_kmh < 1.0:
                    rec_val = max(0.0, round(0.5 * ego_kmh))
                rec_kmh = float(round(rec_val))
                instr = f"Slow down to {rec_kmh:.0f} km/h, {cls_lbl} {zone_lbl} at {d_m:.0f} metres"
            elif is_caution:
                severity = "caution"
                action = "ease_off"
                rec_val = min(ego_kmh, tgt_kmh) if tgt_kmh >= 1.0 else (0.75 * ego_kmh)
                rec_kmh = float(max(0.0, round(rec_val)))
                instr = f"Ease off, {cls_lbl} {zone_lbl} at {d_m:.0f} metres"
            else:
                severity = "clear"
                action = "none"
                rec_kmh = None
                instr = ""

            alerts.append({
                "track_id": tid,
                "cls": cls_name,
                "cls_spoken": cls_lbl,
                "vru": vru,
                "zone": zone,
                "zone_spoken": zone_lbl,
                "severity": severity,
                "action": action,
                "mode": "metric",
                "parked_static": False,
                "suppressed_reason": None,
                "distance_m": round(d_m, 2),
                "closing_speed_mps": round(v_close, 2),
                "ttc_ego_s": round(ttc_ego, 2) if ttc_ego is not None else None,
                "d_safe_m": round(d_safe, 2),
                "recommended_speed_kmh": rec_kmh,
                "confidence": round(conf, 3),
                "x_lat_m": x_lat,
                "y_fwd_m": item.get("y_fwd_m"),
                "bearing_deg": item.get("bearing_deg"),
                "instruction": instr,
            })

        # Clean stale distance/EMA entries
        for stale_tid in [k for k in self._prev_dist if k not in active_ids]:
            self._prev_dist.pop(stale_tid, None)
            self._smoothed_closing.pop(stale_tid, None)

        alerts.sort(
            key=lambda a: (
                -SEVERITY_RANK.get(a["severity"], 0),
                float(a["distance_m"]) if a["distance_m"] is not None else 9999.0,
            )
        )

        # Build per-sector radar summary for left-front, front, right-front
        zones_summary: dict[str, dict[str, Any]] = {}
        for z in ("left-front", "front", "right-front"):
            z_items = [a for a in alerts if a["zone"] == z and not a.get("parked_static")]
            if not z_items:
                zones_summary[z] = {
                    "zone": z,
                    "severity": "clear",
                    "count": 0,
                    "closest_m": None,
                    "closing_speed_mps": None,
                    "cls": None,
                    "action": "none",
                }
            else:
                top_z = z_items[0]
                dists = [float(a["distance_m"]) for a in z_items if a["distance_m"] is not None]
                zones_summary[z] = {
                    "zone": z,
                    "severity": top_z["severity"],
                    "count": len(z_items),
                    "closest_m": round(min(dists), 1) if dists else None,
                    "closing_speed_mps": top_z["closing_speed_mps"],
                    "cls": top_z["cls"],
                    "action": top_z["action"],
                }

        active_alerts = [a for a in alerts if a["severity"] != "clear"]
        primary = active_alerts[0] if active_alerts else None
        return {
            "timestamp_s": round(float(timestamp_s), 3),
            "calibrated": bool(calibrated),
            "ego_speed_kmh": round(ego_spd_mps * 3.6, 1) if (ego_valid and ego_spd_mps is not None) else None,
            "highest_severity": primary["severity"] if primary else "clear",
            "recommended_speed_kmh": primary["recommended_speed_kmh"] if primary else None,
            "action": primary["action"] if primary else "none",
            "instruction": primary["instruction"] if primary else "Clear ahead",
            "primary_alert": primary,
            "directional_alerts": alerts,
            "zones": zones_summary,
        }


def compute_directional_guidance(
    tracks: Sequence[dict[str, Any]],
    *,
    ego_state: dict[str, Any] | None = None,
    frame_width: int = 1280,
    frame_height: int = 720,
    calibrated: bool = True,
    timestamp_s: float = 0.0,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stateless convenience wrapper around ``DirectionalGuidanceEngine.evaluate()``."""
    engine = DirectionalGuidanceEngine(config=config)
    return engine.evaluate(
        tracks,
        ego_state=ego_state,
        frame_width=frame_width,
        frame_height=frame_height,
        calibrated=calibrated,
        timestamp_s=timestamp_s,
    )
