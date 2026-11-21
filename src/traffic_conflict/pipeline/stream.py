"""Real-time streaming conflict detection for live webcam, RTSP, or video files.

Runs YOLO tracking, maintains rolling vehicle trajectories, estimates velocity and
time-to-collision (TTC), and renders a real-time Heads-Up Display (HUD) with risk scores.
"""
from __future__ import annotations

import collections
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from ..metrics.ttc import ttc_2d
from ..risk.scorer import MLScorer, rule_score
from ..tracking.tracker import VEHICLE_CLASSES

# BGR color palette
COLORS = {
    "safe": (80, 200, 100),       # Green
    "low": (0, 220, 255),        # Cyan / Yellow
    "medium": (0, 150, 255),     # Orange
    "high": (50, 50, 240),       # Red
}


class LiveConflictDetector:
    """Stream processor that ingests frames sequentially and outputs live risk analytics."""

    def __init__(
        self,
        weights: str = "models/detector/yolov8n.pt",
        homography: np.ndarray | None = None,
        model_path: str | None = "models/risk/gbm.joblib",
        conf: float = 0.35,
        history_len: int = 30,
        fps_default: float = 25.0,
    ):
        self.conf = conf
        self.history_len = history_len
        self.fps = fps_default
        self.homography = homography

        # Load YOLO tracker
        if YOLO is None:
            raise ImportError("ultralytics is required for LiveConflictDetector. Install with: pip install ultralytics")
        try:
            self.detector = YOLO(weights)
        except Exception:
            # Fall back to base yolov8n downloaded by ultralytics
            self.detector = YOLO("yolov8n.pt")

        # Load ML Scorer if present
        self.ml_scorer = None
        if model_path and Path(model_path).exists():
            try:
                self.ml_scorer = MLScorer.load(model_path)
            except Exception:
                self.ml_scorer = None

        # State: track_id -> deque of dict(t, x, y, gx, gy)
        self.tracks_history: dict[int, collections.deque] = collections.defaultdict(
            lambda: collections.deque(maxlen=self.history_len)
        )
        self.last_time = time.time()
        self.frame_count = 0
        self.current_fps = fps_default

    def pixel_to_world(self, px: float, py: float) -> tuple[float, float]:
        """Convert image pixel coordinate to ground-plane world coordinate (metres)."""
        if self.homography is not None:
            pt = np.array([[[px, py]]], dtype=np.float32)
            transformed = cv2.perspectiveTransform(pt, self.homography)[0][0]
            return float(transformed[0]), float(transformed[1])
        # Default approximation: 1 pixel ~ 0.05 metres from normalized perspective
        return px * 0.05, py * 0.05

    def process_frame(
        self, frame: np.ndarray, timestamp: float | None = None
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Process a single frame: detect, track, compute kinematics & TTC, render HUD."""
        self.frame_count += 1
        t_now = time.time()
        dt = t_now - self.last_time
        if dt > 0:
            self.current_fps = 0.9 * self.current_fps + 0.1 * (1.0 / dt)
        self.last_time = t_now

        if timestamp is None:
            timestamp = self.frame_count / max(self.fps, 1.0)

        # 1. Run YOLO + ByteTrack
        results = self.detector.track(
            source=frame,
            persist=True,
            conf=self.conf,
            classes=list(VEHICLE_CLASSES),
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]

        active_vehicles: dict[int, dict[str, Any]] = {}
        if results.boxes is not None and results.boxes.id is not None:
            ids = results.boxes.id.int().tolist()
            xyxy = results.boxes.xyxy.tolist()
            classes = results.boxes.cls.int().tolist()

            for tid, (x1, y1, x2, y2), c in zip(ids, xyxy, classes):
                # Bottom-center represents ground contact point
                cx = (x1 + x2) / 2.0
                bottom_y = y2
                gx, gy = self.pixel_to_world(cx, bottom_y)

                hist = self.tracks_history[tid]
                hist.append({"t": timestamp, "px": cx, "py": bottom_y, "gx": gx, "gy": gy})

                # Compute instantaneous velocity (m/s)
                vx, vy, speed = 0.0, 0.0, 0.0
                if len(hist) >= 3:
                    p_old = hist[0]
                    dt_hist = timestamp - p_old["t"]
                    if dt_hist > 0.05:
                        vx = (gx - p_old["gx"]) / dt_hist
                        vy = (gy - p_old["gy"]) / dt_hist
                        speed = float(np.hypot(vx, vy))

                active_vehicles[tid] = {
                    "box": (int(x1), int(y1), int(x2), int(y2)),
                    "class": VEHICLE_CLASSES.get(c, "vehicle"),
                    "gx": gx,
                    "gy": gy,
                    "vx": vx,
                    "vy": vy,
                    "speed": speed,
                    "risk_level": "safe",
                    "max_risk": 0.0,
                }

        # Clean stale tracks
        active_ids = set(active_vehicles.keys())
        stale_ids = [tid for tid in self.tracks_history if tid not in active_ids]
        for tid in stale_ids:
            if len(self.tracks_history[tid]) and (timestamp - self.tracks_history[tid][-1]["t"] > 2.0):
                del self.tracks_history[tid]

        # 2. Pairwise conflict analysis
        conflicts: list[dict[str, Any]] = []
        vids = list(active_vehicles.keys())

        for i in range(len(vids)):
            for j in range(i + 1, len(vids)):
                id_a, id_b = vids[i], vids[j]
                va, vb = active_vehicles[id_a], active_vehicles[id_b]

                dx = vb["gx"] - va["gx"]
                dy = vb["gy"] - va["gy"]
                dist = float(np.hypot(dx, dy))

                # Only evaluate vehicles within interaction distance (e.g. 35m)
                if dist > 35.0:
                    continue

                dvx = vb["vx"] - va["vx"]
                dvy = vb["vy"] - va["vy"]

                # Closing speed along line of sight
                closing_speed = 0.0
                if dist > 1e-3:
                    closing_speed = -(dx * dvx + dy * dvy) / dist

                # 2D Time to collision (circle collision radius ~ 2.5m)
                ttc_val = float(ttc_2d(dx, dy, dvx, dvy, radius=2.5))
                ttc_capped = min(ttc_val, 5.0)

                # Feature dictionary for risk scoring
                feature_row = pd.DataFrame([{
                    "ttc_capped": ttc_capped,
                    "closing_speed": max(closing_speed, 0.0),
                    "distance": dist,
                    "max_decel": 0.0,
                    "lateral_closing": 0.0,
                    "rel_speed": float(np.hypot(dvx, dvy)),
                    "heading_diff": 0.0,
                    "speed_max": max(va["speed"], vb["speed"]),
                    "abs_lat": 0.0,
                    "density": len(active_vehicles),
                    "in_zone": 1,
                }])

                # Compute risk score (0 - 100)
                risk = float(rule_score(feature_row).iloc[0])
                if self.ml_scorer is not None:
                    try:
                        risk = float(self.ml_scorer.score(feature_row)[0])
                    except Exception:
                        pass

                level = "safe"
                if risk >= 60.0 or (ttc_val < 1.8 and closing_speed > 1.0):
                    level = "high"
                elif risk >= 30.0 or (ttc_val < 3.0 and closing_speed > 0.5):
                    level = "medium"
                elif risk >= 15.0:
                    level = "low"

                if level != "safe":
                    conflicts.append({
                        "id_a": id_a,
                        "id_b": id_b,
                        "risk": risk,
                        "level": level,
                        "ttc": ttc_val,
                        "distance": dist,
                        "closing_speed": closing_speed,
                    })

                # Update max risk level on individual vehicles
                for tid in (id_a, id_b):
                    if risk > active_vehicles[tid]["max_risk"]:
                        active_vehicles[tid]["max_risk"] = risk
                        active_vehicles[tid]["risk_level"] = level

        # 3. Render HUD and Overlays on frame
        annotated = self._render_hud(frame.copy(), active_vehicles, conflicts)
        return annotated, conflicts

    def _render_hud(
        self,
        img: np.ndarray,
        vehicles: dict[int, dict[str, Any]],
        conflicts: list[dict[str, Any]],
    ) -> np.ndarray:
        """Render trajectory tails, bounding boxes, labels, and top warning alert bar."""
        h, w = img.shape[:2]

        # Draw trajectory tails
        for tid, v in vehicles.items():
            hist = self.tracks_history[tid]
            if len(hist) >= 2:
                pts = np.array([[int(p["px"]), int(p["py"])] for p in hist], dtype=np.int32)
                color = COLORS.get(v["risk_level"], COLORS["safe"])
                cv2.polylines(img, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        # Draw bounding boxes and vehicle labels
        for tid, v in vehicles.items():
            x1, y1, x2, y2 = v["box"]
            color = COLORS.get(v["risk_level"], COLORS["safe"])
            thick = 3 if v["risk_level"] in ("high", "medium") else 2

            cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)

            speed_kmh = v["speed"] * 3.6
            label = f"#{tid} {v['class']} | {speed_kmh:.0f} km/h"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

            # Badge background
            cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), color, -1)
            cv2.putText(
                img,
                label,
                (x1 + 4, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )

        # Top Telemetry Header
        header_h = 44
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, header_h), (25, 27, 29), -1)
        cv2.addWeighted(overlay, 0.88, img, 0.12, 0, img)

        title = "TRAFFIC CONFLICT ANALYSIS -- LIVE STREAM"
        cv2.putText(img, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 230, 215), 2, cv2.LINE_AA)

        telemetry = f"FPS: {self.current_fps:.1f}  |  VEHICLES: {len(vehicles)}  |  ACTIVE ALERTS: {len(conflicts)}"
        (tw, _), _ = cv2.getTextSize(telemetry, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(img, telemetry, (w - tw - 16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)

        # Active Conflict Warning Banners
        if conflicts:
            conflicts_sorted = sorted(conflicts, key=lambda c: c["risk"], reverse=True)
            top = conflicts_sorted[0]
            ttc_str = f"{top['ttc']:.1f}s" if np.isfinite(top["ttc"]) else ">5s"
            alert_text = (
                f"! WARNING: #{top['id_a']} & #{top['id_b']}  |  "
                f"RISK: {top['risk']:.0f}% ({top['level'].upper()})  |  "
                f"TTC: {ttc_str}  |  GAP: {top['distance']:.1f}m"
            )

            banner_y = header_h + 36
            banner_color = COLORS.get(top["level"], COLORS["high"])
            cv2.rectangle(img, (12, header_h + 8), (w - 12, banner_y), (35, 20, 20), -1)
            cv2.rectangle(img, (12, header_h + 8), (w - 12, banner_y), banner_color, 2)
            cv2.putText(
                img,
                alert_text,
                (24, banner_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return img
