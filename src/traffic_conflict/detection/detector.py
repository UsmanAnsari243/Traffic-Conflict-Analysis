"""Wraps a pretrained YOLO detector (YOLO26 / YOLO11 / traffic_sota) and returns per-frame bounding boxes.

The full pipeline uses tracking.tracker.track_video, which runs detection and BoT-SORT/ByteTrack in one pass.
This class is for detection-only experiments (e.g. notebook 02), multi-scale horizon evaluation, and detector FPS benchmarking.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from ultralytics import YOLO

from .preprocess import is_ego_mount_box
from ..tracking.tracker import (
    VEHICLE_CLASSES,
    _load_yolo_into_detector_dir,
    compute_horizon_crop_rect,
    fuse_multiscale_detections,
    get_device_spec,
    normalize_class_name,
    resolve_model_class_ids,
    resolve_weights,
)


class VehicleDetector:
    """Modernized YOLO26 / YOLO11 vehicle & VRU detector with optional multi-scale horizon fusion & ego-mount filtering."""

    def __init__(
        self,
        weights_path: str | None = None,
        conf_threshold: float = 0.25,
        *,
        imgsz: int = 640,
        multiscale: bool = False,
        filter_ego_mount: bool = True,
        prefer_exported: bool | None = None,
        prefer_finetuned: bool | None = None,
    ):
        resolved = resolve_weights(
            weights_path,
            prefer_exported=prefer_exported,
            prefer_finetuned=prefer_finetuned if weights_path is None else False,
        )
        try:
            self.model = _load_yolo_into_detector_dir(resolved)
            self.weights_path = resolved
        except Exception:
            fallback = resolve_weights("yolo11n.pt", prefer_exported=prefer_exported, prefer_finetuned=False)
            self.model = _load_yolo_into_detector_dir(fallback)
            self.weights_path = fallback

        self.conf_threshold = float(conf_threshold)
        self.imgsz = int(imgsz)
        self.multiscale = bool(multiscale)
        self.filter_ego_mount = bool(filter_ego_mount)
        self.device_spec = get_device_spec(self.weights_path)
        self.target_ids, self.id_to_name = resolve_model_class_ids(self.model)

    def _extract_boxes(self, res: Any) -> tuple[np.ndarray, np.ndarray, list[str]]:
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), []
        xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
        confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
        clss = boxes.cls.cpu().numpy().astype(int) if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls, dtype=int)
        valid_idx: list[int] = []
        names: list[str] = []
        for idx, cid in enumerate(clss.tolist()):
            cname = self.id_to_name.get(int(cid), normalize_class_name(VEHICLE_CLASSES.get(int(cid))))
            if cname is not None:
                valid_idx.append(idx)
                names.append(cname)
        if not valid_idx:
            return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), []
        return (
            np.asarray(xyxy[valid_idx], dtype=np.float32).reshape(-1, 4),
            np.asarray(confs[valid_idx], dtype=np.float32).reshape(-1),
            names,
        )

    def detect(self, frame: np.ndarray) -> list[tuple[float, float, float, float, float, str]]:
        """Return a list of detections: (x1, y1, x2, y2, score, class_name)."""
        h, w = frame.shape[:2] if getattr(frame, "ndim", 0) >= 2 else (0, 0)
        use_crop = self.multiscale and w >= 320 and h >= 200
        if use_crop:
            rect = compute_horizon_crop_rect(w, h)
            x0, y0, x1, y1 = rect
            source: Any = [frame, frame[y0:y1, x0:x1]]
        else:
            rect = (0, 0, w, h)
            source = frame

        pred_kwargs: dict[str, Any] = {
            "source": source,
            "conf": self.conf_threshold,
            "imgsz": self.imgsz,
            "classes": self.target_ids,
            "device": self.device_spec["device"],
            "verbose": False,
        }
        if self.device_spec.get("half"):
            pred_kwargs["half"] = True

        preds = self.model.predict(**pred_kwargs)
        full_boxes, full_confs, full_names = self._extract_boxes(preds[0])
        if use_crop and len(preds) > 1:
            crop_boxes, crop_confs, crop_names = self._extract_boxes(preds[1])
            boxes, confs, names = fuse_multiscale_detections(
                full_boxes, full_confs, full_names,
                crop_boxes, crop_confs, crop_names,
                rect, w,
            )
        else:
            boxes, confs, names = full_boxes, full_confs, full_names

        out: list[tuple[float, float, float, float, float, str]] = []
        for (bx1, by1, bx2, by2), score, cname in zip(boxes.tolist(), confs.tolist(), names):
            if self.filter_ego_mount and w > 0 and h > 0:
                if is_ego_mount_box(bx1, by1, bx2, by2, w, h, cname):
                    continue
            out.append((float(bx1), float(by1), float(bx2), float(by2), float(score), str(cname)))
        return out

