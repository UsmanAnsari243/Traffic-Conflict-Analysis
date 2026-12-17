"""Stages 01-02: SOTA multi-scale YOLO detection + ByteTrack/BoT-SORT tracking -> tracks.csv."""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from ..compute.colab_gpu import detect_runtime_accelerator
from ..detection.preprocess import is_ego_mount_box
from ..trajectory.calibration import detect_camera_motion
from ..utils.config import ROOT, default_path, get

_LOG = logging.getLogger(__name__)

# COCO class IDs covering motor vehicles and Vulnerable Road Users (VRUs)
VEHICLE_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
CANONICAL_CLASSES = ("person", "bicycle", "car", "motorcycle", "bus", "truck")
TRAFFIC_CLASSES = CANONICAL_CLASSES
CLASS_ALIASES = {
    "person": "person",
    "pedestrian": "person",
    "people": "person",
    "person_sitting": "person",
    "walker": "person",
    "rider": "person",
    "bicycle": "bicycle",
    "cyclist": "bicycle",
    "bike": "bicycle",
    "car": "car",
    "van": "car",
    "sedan": "car",
    "suv": "car",
    "taxi": "car",
    "pickup": "car",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "motor": "motorcycle",
    "scooter": "motorcycle",
    "tricycle": "motorcycle",
    "awning-tricycle": "motorcycle",
    "bus": "bus",
    "coach": "bus",
    "tram": "bus",
    "truck": "truck",
    "lorry": "truck",
    "hgv": "truck",
    "trailer": "truck",
    "semi": "truck",
}
VRU_CLASSES = {"person", "bicycle", "motorcycle"}
# Typical footprint dimensions (length_m, width_m) for oriented safety metrics
CLASS_DIMENSIONS_M = {
    "car": (4.5, 1.8),
    "truck": (8.5, 2.5),
    "bus": (11.0, 2.55),
    "motorcycle": (2.1, 0.8),
    "bicycle": (1.8, 0.65),
    "person": (0.6, 0.6),
    "ego_vehicle": (4.5, 1.8),
}
CANONICAL_TO_ID = {name: idx for idx, name in enumerate(CANONICAL_CLASSES)}
_FOUR_WHEEL_GROUP = frozenset({"car", "truck", "bus"})


def normalize_class_name(raw_name: str | None) -> str | None:
    """Normalize detector class labels (COCO, KITTI, VisDrone, custom) onto canonical classes."""
    key = str(raw_name or "").strip().lower().replace("-", "_").replace(" ", "_")
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    raw_lower = str(raw_name or "").strip().lower()
    return CLASS_ALIASES.get(raw_lower)


def configured_traffic_classes() -> set[str]:
    """Return enabled canonical traffic classes from configs/detection.yaml -> classes, falling back to TRAFFIC_CLASSES."""
    raw = get("detection", "classes", default=list(TRAFFIC_CLASSES))
    if not isinstance(raw, (list, tuple)) or not raw:
        return set(TRAFFIC_CLASSES)
    parsed = {norm for item in raw if (norm := normalize_class_name(str(item))) is not None}
    return parsed or set(TRAFFIC_CLASSES)


def resolve_model_class_ids(model: Any) -> tuple[list[int], dict[int, str]]:
    """Discover target class IDs & canonical names dynamically from any YOLO model.names."""
    allowed = configured_traffic_classes()
    names = getattr(model, "names", None)
    if isinstance(names, dict) and names:
        id_map: dict[int, str] = {}
        for k, v in names.items():
            norm = normalize_class_name(str(v))
            if norm is not None and norm in allowed:
                id_map[int(k)] = norm
        if id_map:
            return sorted(id_map.keys()), id_map
    elif isinstance(names, (list, tuple)) and names:
        id_map = {}
        for idx, v in enumerate(names):
            norm = normalize_class_name(str(v))
            if norm is not None and norm in allowed:
                id_map[int(idx)] = norm
        if id_map:
            return sorted(id_map.keys()), id_map
    fallback = {k: v for k, v in VEHICLE_CLASSES.items() if v in allowed} or dict(VEHICLE_CLASSES)
    return list(fallback.keys()), fallback


def stabilize_track_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Eliminate frame-to-frame category flicker (car <-> truck <-> bus) via confidence-weighted voting."""
    if df.empty or "track_id" not in df.columns or "cls" not in df.columns:
        return df

    out = df.copy()
    group_cols = ["scene_id", "track_id"] if "scene_id" in out.columns else ["track_id"]
    has_conf = "conf" in out.columns
    has_box = {"x1", "y1", "x2", "y2"} <= set(out.columns)

    for idx in out.groupby(group_cols, sort=False).groups.values():
        sub = out.loc[idx]
        cls_series = sub["cls"].astype(str)
        if cls_series.nunique() <= 1:
            continue
        confs = sub["conf"].to_numpy(dtype=float) if has_conf else np.ones(len(sub), dtype=float)
        if has_box:
            bw = np.maximum(sub["x2"].to_numpy(dtype=float) - sub["x1"].to_numpy(dtype=float), 1.0)
            bh = np.maximum(sub["y2"].to_numpy(dtype=float) - sub["y1"].to_numpy(dtype=float), 1.0)
            area_w = np.sqrt(np.clip(bw * bh, 1.0, 250_000.0))
        else:
            area_w = np.ones(len(sub), dtype=float)
        weights = np.maximum(confs, 0.05) ** 2 * np.maximum(area_w, 1.0)
        votes: dict[str, float] = {}
        for c_name, w_val in zip(cls_series, weights):
            canon = normalize_class_name(c_name) or c_name
            votes[canon] = votes.get(canon, 0.0) + float(w_val)
        best_cls = max(votes.items(), key=lambda kv: kv[1])[0]
        out.loc[idx, "cls"] = best_cls
    return out


def _densify_strided_tracks(df: pd.DataFrame, stride: int, total_frames: int) -> pd.DataFrame:
    """Linearly fill skipped frames when vid_stride > 1 so rendering & optical-flow sampling stay smooth."""
    if stride <= 1 or df.empty:
        return df
    has_scene = "scene_id" in df.columns
    has_raw = "raw_track_id" in df.columns
    has_disp = "display_id" in df.columns
    group_cols = ["scene_id", "track_id"] if has_scene else ["track_id"]

    out_frames: list[dict] = df.to_dict("records")
    last_seen_frame = int(df["frame"].max())
    for key, grp in df.groupby(group_cols, sort=False):
        sc, tid = (key[0], int(key[1])) if has_scene else ("", int(np.ravel(key)[0]))
        grp = grp.sort_values("frame")
        fr = grp["frame"].to_numpy(dtype=int)
        x1 = grp["x1"].to_numpy(dtype=float)
        y1 = grp["y1"].to_numpy(dtype=float)
        x2 = grp["x2"].to_numpy(dtype=float)
        y2 = grp["y2"].to_numpy(dtype=float)
        conf = grp["conf"].to_numpy(dtype=float)
        cls_vals = grp["cls"].tolist()
        raw_tid = int(grp["raw_track_id"].iloc[0]) if has_raw and pd.notna(grp["raw_track_id"].iloc[0]) else int(tid)
        disp_tid = int(grp["display_id"].iloc[0]) if has_disp and pd.notna(grp["display_id"].iloc[0]) else int(tid)

        def _extra_fields(
            _sc: Any = sc,
            _raw_tid: int = raw_tid,
            _disp_tid: int = disp_tid,
        ) -> dict[str, Any]:
            ex: dict[str, Any] = {}
            if has_scene:
                ex["scene_id"] = _sc
            if has_raw:
                ex["raw_track_id"] = _raw_tid
            if has_disp:
                ex["display_id"] = _disp_tid
            return ex

        for idx in range(len(fr) - 1):
            f0, f1 = int(fr[idx]), int(fr[idx + 1])
            gap = f1 - f0
            if 1 < gap <= stride * 2:
                for step_f in range(f0 + 1, f1):
                    alpha = (step_f - f0) / float(gap)
                    out_frames.append({
                        **_extra_fields(),
                        "frame": step_f,
                        "track_id": int(tid),
                        "cls": cls_vals[idx],
                        "conf": round(float(conf[idx]), 3),
                        "x1": x1[idx] + alpha * (x1[idx + 1] - x1[idx]),
                        "y1": y1[idx] + alpha * (y1[idx + 1] - y1[idx]),
                        "x2": x2[idx] + alpha * (x2[idx + 1] - x2[idx]),
                        "y2": y2[idx] + alpha * (y2[idx + 1] - y2[idx]),
                    })
        # Fill the final stride tail so boxes don't vanish early, but only for tracks still present on the
        # last processed frame; one that left mid-clip must not be frozen in place
        last_f = int(fr[-1])
        tail_end = min(last_f + stride, total_frames) if total_frames > 0 else last_f + stride
        if last_f < last_seen_frame:
            tail_end = last_f + 1
        for step_f in range(last_f + 1, tail_end):
            out_frames.append({
                **_extra_fields(),
                "frame": step_f,
                "track_id": int(tid),
                "cls": cls_vals[-1],
                "conf": round(float(conf[-1]), 3),
                "x1": x1[-1], "y1": y1[-1], "x2": x2[-1], "y2": y2[-1],
            })
    res = pd.DataFrame(out_frames, columns=df.columns)
    if has_raw:
        res["raw_track_id"] = res["raw_track_id"].fillna(res["track_id"]).astype(int)
    if has_disp:
        res["display_id"] = res["display_id"].fillna(res["track_id"]).astype(int)
    sort_cols = ["scene_id", "frame", "track_id"] if has_scene else ["frame", "track_id"]
    return res.sort_values(sort_cols, ignore_index=True)


def get_device_spec(weights: str | None = None) -> dict[str, Any]:
    """Select best CUDA index / MPS / CPU and half precision (FP16 only on CUDA SM >= 7.0)."""
    w_str = str(weights or "")
    w_low = w_str.lower()
    if w_str.endswith("_openvino_model") or (w_str and Path(w_str).is_dir()):
        return {"device": "cpu", "half": False}

    acc = detect_runtime_accelerator()
    cuda_ok = bool(acc["cuda_available"] and torch.cuda.is_available())
    mps_ok = bool(not cuda_ok and acc["mps_available"])
    ultra = acc["ultralytics"]
    ort_info = acc["onnxruntime"]

    if w_low.endswith(".onnx"):
        if cuda_ok and ort_info["cuda_provider"]:
            return {"device": ultra["device"], "half": False}
        if mps_ok and ort_info["coreml_provider"]:
            return {"device": "mps", "half": False}
        return {"device": "cpu", "half": False}

    if w_low.endswith(".engine"):
        if cuda_ok:
            return {"device": ultra["device"], "half": bool(ultra["half"])}
        return {"device": "cpu", "half": False}

    if cuda_ok:
        return {"device": ultra["device"], "half": bool(ultra["half"])}
    if mps_ok:
        return {"device": "mps", "half": False}
    return {"device": "cpu", "half": False}


def _select_exported_sibling(pt_path: Path) -> str | None:
    """Return an exported TensorRT, OpenVINO, or ONNX sibling in models/detector/ when runtime is installed."""
    cuda_ok = bool(torch.cuda.is_available())
    if cuda_ok and find_spec("tensorrt") is not None:
        engine_path = pt_path.with_suffix(".engine")
        if engine_path.is_file():
            return str(engine_path)
    if not cuda_ok and find_spec("openvino") is not None:
        ov_dir = pt_path.with_name(f"{pt_path.stem}_openvino_model")
        if ov_dir.is_dir():
            return str(ov_dir)
    if find_spec("onnxruntime") is not None:
        onnx_path = pt_path.with_suffix(".onnx")
        if onnx_path.is_file():
            if not cuda_ok:
                return str(onnx_path)
            try:
                import onnxruntime as ort

                providers = set(ort.get_available_providers())
                if "CUDAExecutionProvider" in providers or "DmlExecutionProvider" in providers:
                    return str(onnx_path)
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("ONNXRuntime provider check failed: %s", exc)
    return None


def resolve_tracker_config(tracker: str | None = None, profile: str = "balanced") -> str:
    """Resolve tracker YAML path cleanly (preferring traffic-tuned BoT-SORT / ByteTrack configs)."""
    raw = str(tracker or "").strip()
    if not raw:
        p_norm = str(profile or "balanced").lower()
        cand = "configs/traffic_bytetrack.yaml" if p_norm == "fast" else "configs/traffic_botsort.yaml"
        if (ROOT / cand).is_file():
            return str(ROOT / cand)
        trk = str(get("tracking", "tracker", default="botsort"))
        return trk if trk.endswith(".yaml") else f"{trk}.yaml"
    if raw.lower() in ("botsort", "bytetrack"):       # the bare name means the tuned file, not the stock preset
        tuned = ROOT / "configs" / f"traffic_{raw.lower()}.yaml"
        if tuned.is_file():
            return str(tuned)
    p = Path(raw)
    if p.is_file():
        return str(p)
    if (ROOT / raw).is_file():
        return str(ROOT / raw)
    if (ROOT / "configs" / raw).is_file():
        return str(ROOT / "configs" / raw)
    return raw if raw.endswith(".yaml") else f"{raw}.yaml"


def _pick_local_detector_weight(det_dir: Path, candidates: list[str], fallback: str) -> str:
    """Select the first available detector checkpoint in models/detector/, or return fallback."""
    for cand in candidates:
        if (det_dir / cand).is_file():
            return cand
    return fallback


def resolve_weights(
    name: str | None = None,
    prefer_exported: bool | None = None,
    prefer_finetuned: bool | None = None,
) -> str:
    """Resolve detector weight path cleanly inside models/detector/ without cluttering CWD.

    A ``name`` wins over the fine-tuned checkpoint unless the caller passes ``prefer_finetuned=True``;
    with no name, ``prefer_finetuned`` (or the configuration) decides.
    """
    asked_for_finetuned = prefer_finetuned is True
    if prefer_exported is None:
        prefer_exported = bool(get("detection", "prefer_exported", default=False))
    if prefer_finetuned is None:
        prefer_finetuned = bool(get("detection", "prefer_finetuned", default=True))

    det_dir = default_path("models_detector", "models/detector") or (ROOT / "models" / "detector")
    det_dir.mkdir(parents=True, exist_ok=True)

    finetuned_cfg = str(get("detection", "finetuned_model", default="models/detector/traffic_sota.pt"))
    finetuned_path = Path(finetuned_cfg)
    if not finetuned_path.is_absolute():
        finetuned_path = Path(__file__).resolve().parents[3] / finetuned_path

    if (asked_for_finetuned or (name is None and prefer_finetuned)) and finetuned_path.is_file():
        resolved = finetuned_path
    else:
        cfg_w = str(name or get("detection", "model", default="yolo26s.pt"))
        p = Path(cfg_w)
        if p.exists():
            resolved = p
        else:
            local_w = det_dir / p.name
            if local_w.exists():
                resolved = local_w
            else:
                # Local offline fallback to cached YOLO26 checkpoints inside models/detector/
                alt_map = {
                    "yolo26l.pt": "yolo26s.pt",
                    "yolo26m.pt": "yolo26s.pt",
                    "yolo26s.pt": "yolo26n.pt",
                }
                alt_name = alt_map.get(p.name.lower())
                if name is None and alt_name and (det_dir / alt_name).is_file():
                    resolved = det_dir / alt_name
                else:
                    if prefer_exported:
                        exported = _select_exported_sibling(det_dir / p.name)
                        if exported is not None:
                            return exported
                    return cfg_w

    if prefer_exported and resolved.suffix.lower() == ".pt":
        exported = _select_exported_sibling(resolved)
        if exported is not None:
            return exported
    return str(resolved)


def _chosen_detector() -> str | None:
    """Path of the detector a user activated in the registry, if any."""
    from ..models.registry import active_model
    from ..storage.db import get_db_path

    if not get_db_path().is_file():                     # no database yet: nothing was activated
        return None
    entry = active_model("detector")
    if not entry or not entry["chosen"]:
        return None
    path = ROOT / str(entry["path"]).replace("\\", "/")
    return str(path) if path.is_file() else None


def resolve_profile_spec(profile: str = "balanced", prefer_finetuned: bool | None = None) -> dict[str, Any]:
    """Return SOTA hardware-aware detector/tracker profile settings for fast/balanced/accurate/sota."""
    prof = str(profile or "balanced").lower()
    if prof not in ("fast", "balanced", "accurate", "sota"):
        prof = "balanced"

    explicit_preference = prefer_finetuned
    acc = detect_runtime_accelerator()
    cuda_ok = bool(acc["cuda_available"] and torch.cuda.is_available())
    mps_ok = bool(not cuda_ok and acc["mps_available"])
    vram_gb = float(acc["vram_gb"]) if cuda_ok else 0.0
    if prefer_finetuned is None:
        prefer_finetuned = bool(get("detection", "prefer_finetuned", default=True))

    det_dir = ROOT / "models" / "detector"
    finetuned_rel = str(get("detection", "finetuned_model", default="models/detector/traffic_sota.pt"))
    finetuned_path = ROOT / finetuned_rel if not Path(finetuned_rel).is_absolute() else Path(finetuned_rel)
    using_finetuned = prefer_finetuned and finetuned_path.is_file()

    profiles_cfg = get("detection", "profiles", default={}) or {}
    p_cfg = profiles_cfg.get(prof, {}) if isinstance(profiles_cfg, dict) else {}

    cfg_w = str(p_cfg.get("weights", "") or "").strip()
    cfg_w_gpu = str(p_cfg.get("weights_gpu", "") or "").strip()
    cfg_w_fb = str(p_cfg.get("weights_fallback", "") or "").strip()
    cfg_tracker = str(p_cfg.get("tracker", "") or "").strip()

    if prof == "fast":
        cands = [c for c in ([cfg_w_gpu if cuda_ok else cfg_w, cfg_w, "yolo26s.pt" if cuda_ok else "yolo26n.pt", cfg_w_fb, "yolo26s.pt", "yolo26n.pt"]) if c]
        fallback = _pick_local_detector_weight(det_dir, cands, cfg_w_fb or cfg_w or "yolo26n.pt")
        weight_name = str(finetuned_path) if using_finetuned else fallback
        imgsz = int(p_cfg.get("imgsz_gpu", 640) if (cuda_ok or mps_ok) else p_cfg.get("imgsz_cpu", 640))
        tracker = resolve_tracker_config(cfg_tracker or None, profile="fast")
        multiscale = bool(p_cfg.get("multiscale", False))
        conf = float(p_cfg.get("conf", 0.18))
        model_label = "traffic_sota" if using_finetuned else Path(fallback).stem
    elif prof == "balanced":
        if using_finetuned:
            weight_name = str(finetuned_path)
            model_label = "traffic_sota"
        elif cuda_ok:
            if 0.0 < vram_gb <= 6.5:
                cands = [c for c in ([cfg_w_gpu, cfg_w, "yolo26s.pt", cfg_w_fb, "yolo26n.pt"]) if c]
            else:
                cands = [c for c in ([cfg_w_gpu, "yolo26m.pt", cfg_w, "yolo26s.pt", cfg_w_fb, "yolo26n.pt"]) if c]
            weight_name = _pick_local_detector_weight(det_dir, cands, cfg_w_gpu or cfg_w or "yolo26s.pt")
            model_label = Path(weight_name).stem
        else:
            cands = [c for c in ([cfg_w, "yolo26s.pt", cfg_w_fb, "yolo26n.pt"]) if c]
            weight_name = _pick_local_detector_weight(det_dir, cands, cfg_w or "yolo26s.pt")
            model_label = Path(weight_name).stem
        imgsz = int(p_cfg.get("imgsz_gpu", 960) if (cuda_ok or mps_ok) else p_cfg.get("imgsz_cpu", 832))
        if cuda_ok and 0.0 < vram_gb <= 6.5:
            imgsz = min(imgsz, 832)
        tracker = resolve_tracker_config(cfg_tracker or None, profile="balanced")
        multiscale = bool(p_cfg.get("multiscale", True)) if (cuda_ok and (vram_gb == 0.0 or vram_gb > 6.5)) else False
        conf = float(p_cfg.get("conf", 0.16))
    else:  # accurate / sota
        if using_finetuned:
            weight_name = str(finetuned_path)
            model_label = "traffic_sota"
        elif cuda_ok and vram_gb >= 12.0:
            cands = [c for c in (["yolo26l.pt", cfg_w_gpu, cfg_w, "yolo26s.pt", cfg_w_fb, "yolo26n.pt"]) if c]
            weight_name = _pick_local_detector_weight(det_dir, cands, cfg_w_gpu or cfg_w or "yolo26s.pt")
            model_label = Path(weight_name).stem
        elif cuda_ok and (vram_gb == 0.0 or vram_gb > 6.5):
            cands = [c for c in (["yolo26m.pt", cfg_w_gpu, cfg_w, "yolo26s.pt", cfg_w_fb, "yolo26n.pt"]) if c]
            weight_name = _pick_local_detector_weight(det_dir, cands, cfg_w_gpu or cfg_w or "yolo26s.pt")
            model_label = Path(weight_name).stem
        else:
            cands = [c for c in ([cfg_w, "yolo26s.pt", cfg_w_fb, "yolo26n.pt"]) if c]
            weight_name = _pick_local_detector_weight(det_dir, cands, cfg_w or "yolo26s.pt")
            model_label = Path(weight_name).stem
        imgsz = int(p_cfg.get("imgsz_gpu", 1280) if (cuda_ok or mps_ok) else p_cfg.get("imgsz_cpu", 960))
        if (cuda_ok and 0.0 < vram_gb <= 6.5) or mps_ok:
            imgsz = min(imgsz, 960)
        tracker = resolve_tracker_config(cfg_tracker or None, profile=prof)
        multiscale = bool(p_cfg.get("multiscale", True)) if (not cuda_ok or vram_gb == 0.0 or vram_gb > 6.5) else False
        conf = float(p_cfg.get("conf", 0.15))

    if explicit_preference is None:                     # a detector the user activated replaces the profile's own
        chosen = _chosen_detector()
        if chosen:
            weight_name, model_label, using_finetuned = chosen, Path(chosen).stem, False

    resolved_w = resolve_weights(weight_name, prefer_finetuned=False)
    return {
        "profile": prof,
        "weights": resolved_w,
        "model_label": model_label,
        "using_finetuned": using_finetuned,
        "tracker": tracker,
        "tracker_label": "bytetrack" if "bytetrack" in str(tracker).lower() else "botsort",
        "imgsz": imgsz,
        "multiscale": multiscale,
        "conf": conf,
        "device_spec": get_device_spec(resolved_w),
    }


def require_local_weights(weights: str) -> None:
    """Refuse official checkpoint names that are not on disk: Ultralytics would download them."""
    path = Path(weights)
    if not path.exists() and re.fullmatch(r"(yolov?\d+[nsmlx]|rtdetr-[lx])\.pt", path.name):
        raise FileNotFoundError(
            f"Detector weights {path.name} are not installed. Run: python scripts/download_weights.py --all"
        )


def _load_yolo_into_detector_dir(weights: str) -> YOLO:
    """Load detector weights that are on disk, after checking their hash. Nothing is downloaded here."""
    from ..models.trust import verify_weights

    path = Path(weights)
    if not path.exists():
        raise FileNotFoundError(
            f"Detector weights {path.name} are not installed. Run: python scripts/download_weights.py --all")
    verify_weights(path)
    return YOLO(str(path))


class _DetectionsAdapter:
    """NumPy detection wrapper matching Ultralytics BOTSORT/BYTETracker update() contract."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        if len(self.xyxy):
            cx = 0.5 * (self.xyxy[:, 0] + self.xyxy[:, 2])
            cy = 0.5 * (self.xyxy[:, 1] + self.xyxy[:, 3])
            bw = np.maximum(0.0, self.xyxy[:, 2] - self.xyxy[:, 0])
            bh = np.maximum(0.0, self.xyxy[:, 3] - self.xyxy[:, 1])
            self.xywh = np.column_stack([cx, cy, bw, bh]).astype(np.float32)
        else:
            self.xywh = np.empty((0, 4), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, item) -> _DetectionsAdapter:
        return _DetectionsAdapter(self.xyxy[item], self.conf[item], self.cls[item])


def _box_iou_ios(box: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(others):
        empty = np.empty(0, dtype=float)
        return empty, empty
    ix1 = np.maximum(box[0], others[:, 0])
    iy1 = np.maximum(box[1], others[:, 1])
    ix2 = np.minimum(box[2], others[:, 2])
    iy2 = np.minimum(box[3], others[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    area_b = np.maximum(1e-6, (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]))
    union = np.maximum(1e-6, area_a + area_b - inter)
    return inter / union, inter / np.minimum(area_a, area_b)


def suppress_intra_frame_duplicates(
    boxes: np.ndarray,
    confs: np.ndarray,
    names: list[str],
    *,
    iou_thresh: float = 0.62,
    ios_thresh: float = 0.86,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Remove duplicate predictions emitted on the same physical object (e.g. NMS-free end2end double boxes)."""
    if len(boxes) <= 1:
        return boxes, confs, names
    boxes_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    confs_arr = np.asarray(confs, dtype=np.float32).reshape(-1)
    order = np.argsort(-confs_arr)
    keep_idx: list[int] = []
    suppressed = np.zeros(len(boxes_arr), dtype=bool)
    for idx in order:
        i = int(idx)
        if suppressed[i]:
            continue
        keep_idx.append(i)
        suppressed[i] = True
        rem = np.flatnonzero(~suppressed)
        if not len(rem):
            continue
        ious, ioss = _box_iou_ios(boxes_arr[i], boxes_arr[rem])
        ci = names[i]
        bi = boxes_arr[i]
        diag_i = max(1.0, float(np.hypot(bi[2] - bi[0], bi[3] - bi[1])))
        cxi, cyi = 0.5 * (bi[0] + bi[2]), 0.5 * (bi[1] + bi[3])
        for k, r_idx in enumerate(rem.tolist()):
            cj = names[r_idx]
            compatible = (
                ci == cj
                or (ci in _FOUR_WHEEL_GROUP and cj in _FOUR_WHEEL_GROUP)
                or (ci in ("bicycle", "motorcycle") and cj in ("bicycle", "motorcycle"))
            )
            if not compatible:
                continue
            bj = boxes_arr[r_idx]
            cxj, cyj = 0.5 * (bj[0] + bj[2]), 0.5 * (bj[1] + bj[3])
            cd = float(np.hypot(cxi - cxj, cyi - cyj)) / diag_i
            if ious[k] >= iou_thresh or (ioss[k] >= ios_thresh and (ious[k] >= 0.28 or cd <= 0.35)):
                suppressed[r_idx] = True
    return boxes_arr[keep_idx], confs_arr[keep_idx], [names[i] for i in keep_idx]


def compute_horizon_crop_rect(frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """Centre of the upper road, where distant vehicles are smallest. Half the width gives a 2x magnification."""
    x0 = round(0.25 * frame_w)
    x1 = round(0.75 * frame_w)
    y0 = round(0.04 * frame_h)
    y1 = round(0.64 * frame_h)
    return x0, y0, max(x0 + 32, x1), max(y0 + 32, y1)


def fuse_multiscale_detections(
    full_boxes: np.ndarray,
    full_confs: np.ndarray,
    full_cls_names: list[str],
    crop_boxes: np.ndarray,
    crop_confs: np.ndarray,
    crop_cls_names: list[str],
    crop_rect: tuple[int, int, int, int],
    frame_w: int,
    *,
    iou_thresh: float = 0.50,
    ios_thresh: float = 0.78,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Merge full-frame + zoomed horizon-strip detections via Weighted Box Fusion + Class-Aware NMS."""
    x0, y0, x1, y1 = crop_rect
    crop_h = max(1, y1 - y0)

    all_boxes: list[np.ndarray] = []
    all_confs: list[float] = []
    all_names: list[str] = []
    all_from_crop: list[bool] = []
    all_cut: list[bool] = []          # cut off by an edge of the crop that is not an edge of the frame

    if len(full_boxes):
        for b, cf, cn in zip(full_boxes, full_confs, full_cls_names):
            all_boxes.append(np.asarray(b, dtype=np.float32))
            all_confs.append(float(cf))
            all_names.append(str(cn))
            all_from_crop.append(False)
            all_cut.append(False)

    if len(crop_boxes):
        for b, cf, cn in zip(crop_boxes, crop_confs, crop_cls_names):
            bx1, by1, bx2, by2 = map(float, b)
            # Drop large foreground/windshield boxes clipped at the bottom edge of the horizon crop
            if by2 >= crop_h - 3.0 and (by2 - by1) > 0.28 * crop_h:
                continue
            gx1, gy1, gx2, gy2 = bx1 + x0, by1 + y0, bx2 + x0, by2 + y0
            if (gx2 - gx1) > 0.48 * frame_w:
                continue
            all_boxes.append(np.array([gx1, gy1, gx2, gy2], dtype=np.float32))
            all_confs.append(float(cf))
            all_names.append(str(cn))
            all_from_crop.append(True)
            all_cut.append((x0 > 0 and bx1 <= 3.0) or (y0 > 0 and by1 <= 3.0) or by2 >= crop_h - 3.0
                           or (x1 < frame_w and bx2 >= x1 - x0 - 3.0))

    if not all_boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), []

    boxes_arr = np.vstack(all_boxes)
    confs_arr = np.asarray(all_confs, dtype=np.float32)
    order = np.argsort(-confs_arr)
    used = np.zeros(len(boxes_arr), dtype=bool)

    fused_boxes: list[np.ndarray] = []
    fused_confs: list[float] = []
    fused_names: list[str] = []

    for idx in order:
        if used[idx]:
            continue
        cls_i = all_names[idx]
        cluster = [int(idx)]
        used[idx] = True
        remaining = np.flatnonzero(~used)
        if len(remaining):
            ious, ioss = _box_iou_ios(boxes_arr[idx], boxes_arr[remaining])
            for k, r_idx in enumerate(remaining):
                cls_j = all_names[int(r_idx)]
                same_cls = cls_j == cls_i
                both_four_wheel = (cls_i in _FOUR_WHEEL_GROUP) and (cls_j in _FOUR_WHEEL_GROUP)
                if (same_cls and (ious[k] >= iou_thresh or ioss[k] >= ios_thresh)) or (
                    both_four_wheel and ious[k] >= 0.72
                ):
                    cluster.append(int(r_idx))
                    used[int(r_idx)] = True

        w = confs_arr[cluster]
        if any(not all_from_crop[c] for c in cluster):
            w = np.where([all_cut[c] for c in cluster], 0.0, w)      # a cut box says nothing about where it ends
        w_sum = float(w.sum())
        avg_box = (boxes_arr[cluster] * w[:, None]).sum(axis=0) / max(w_sum, 1e-6)
        sources = {all_from_crop[c] for c in cluster}
        peak_conf = float(confs_arr[cluster[0]])
        if len(sources) > 1:
            peak_conf = min(0.99, peak_conf + 0.05)
        fused_boxes.append(avg_box.astype(np.float32))
        fused_confs.append(peak_conf)
        fused_names.append(cls_i)

    return np.vstack(fused_boxes), np.asarray(fused_confs, dtype=np.float32), fused_names


def build_ultralytics_tracker(tracker_cfg: str) -> Any:
    """Instantiate BOTSORT or BYTETracker cleanly from a YAML file or Ultralytics tracker preset."""
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    cfg_path = resolve_tracker_config(tracker_cfg)
    yaml_path = Path(cfg_path)
    if not yaml_path.is_file():
        yaml_path = Path(check_yaml(cfg_path))
    data = YAML.load(str(yaml_path))
    args = IterableSimpleNamespace(**data)
    if str(getattr(args, "tracker_type", "botsort")).lower() == "bytetrack":
        return BYTETracker(args)
    return BOTSORT(args)


class MultiScaleTrafficDetector:
    """Batched full-frame + horizon-ROI detector feeding tuned BoT-SORT / ByteTrack tracking."""

    def __init__(
        self,
        model: YOLO,
        *,
        tracker_cfg: str = "configs/traffic_botsort.yaml",
        conf: float = 0.16,
        imgsz: int = 960,
        multiscale: bool = True,
        device_spec: dict[str, Any] | None = None,
        filter_ego_mount: bool = True,
    ):
        self.model = model
        self.tracker_cfg = resolve_tracker_config(tracker_cfg)
        self.tracker = build_ultralytics_tracker(self.tracker_cfg)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.multiscale = bool(multiscale)
        self.device_spec = device_spec or get_device_spec()
        self.filter_ego_mount = bool(filter_ego_mount)
        self.target_ids, self.id_to_name = resolve_model_class_ids(model)

    def reset_tracker(self) -> None:
        self.tracker.reset()

    def _extract_raw(self, res: Any) -> tuple[np.ndarray, np.ndarray, list[str]]:
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), []
        xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
        confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
        cls_raw = boxes.cls.cpu().numpy().astype(int) if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls, dtype=int)
        names: list[str] = []
        valid_idx: list[int] = []
        for idx, cid in enumerate(cls_raw.tolist()):
            c_name = self.id_to_name.get(int(cid))
            if c_name is not None:
                names.append(c_name)
                valid_idx.append(idx)
        if not valid_idx:
            return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), []
        return (
            np.asarray(xyxy[valid_idx], dtype=np.float32).reshape(-1, 4),
            np.asarray(confs[valid_idx], dtype=np.float32).reshape(-1),
            names,
        )

    def detect_and_track(self, frame: np.ndarray) -> list[dict[str, Any]]:
        """Detect objects (optionally with horizon-strip ROI batching), fuse, filter ego-mount, and update tracker."""
        h, w = frame.shape[:2]
        use_crop = self.multiscale and w >= 320 and h >= 200
        if use_crop:
            rect = compute_horizon_crop_rect(w, h)
            x0, y0, x1, y1 = rect
            crop = frame[y0:y1, x0:x1]
            batch = [frame, crop]
        else:
            rect = (0, 0, w, h)
            batch = [frame]

        pred_kwargs: dict[str, Any] = {
            "source": batch,
            "conf": self.conf,
            "imgsz": self.imgsz,
            "classes": self.target_ids,
            "device": self.device_spec["device"],
            "verbose": False,
        }
        if self.device_spec.get("half"):
            pred_kwargs["half"] = True
        preds = self.model.predict(**pred_kwargs)
        full_boxes, full_confs, full_names = self._extract_raw(preds[0])
        if use_crop and len(preds) > 1:
            crop_boxes, crop_confs, crop_names = self._extract_raw(preds[1])
            boxes, confs, names = fuse_multiscale_detections(
                full_boxes, full_confs, full_names,
                crop_boxes, crop_confs, crop_names,
                rect, w,
            )
        else:
            boxes, confs, names = full_boxes, full_confs, full_names

        if self.filter_ego_mount and len(boxes) > 0:
            keep = [
                idx
                for idx, ((bx1, by1, bx2, by2), cname) in enumerate(zip(boxes.tolist(), names))
                if not is_ego_mount_box(bx1, by1, bx2, by2, w, h, cname)
            ]
            if len(keep) < len(boxes):
                if keep:
                    boxes = boxes[keep]
                    confs = confs[keep]
                    names = [names[i] for i in keep]
                else:
                    boxes = np.empty((0, 4), dtype=np.float32)
                    confs = np.empty(0, dtype=np.float32)
                    names = []

        if len(boxes) > 1:
            boxes, confs, names = suppress_intra_frame_duplicates(boxes, confs, names)

        cls_ids = np.array([CANONICAL_TO_ID.get(n, 2) for n in names], dtype=np.float32)
        adapter = _DetectionsAdapter(boxes, confs, cls_ids)
        tracked = self.tracker.update(adapter, img=frame)
        if tracked is None or len(tracked) == 0:
            return []

        out: list[dict[str, Any]] = []
        for row in tracked:
            bx1, by1, bx2, by2, tid, score, cid = map(float, row[:7])
            cls_name = CANONICAL_CLASSES[int(cid)] if 0 <= int(cid) < len(CANONICAL_CLASSES) else "car"
            if self.filter_ego_mount and is_ego_mount_box(bx1, by1, bx2, by2, w, h, cls_name):
                continue
            out.append({
                "track_id": int(tid),
                "cls": cls_name,
                "conf": round(score, 3),
                "x1": bx1,
                "y1": by1,
                "x2": bx2,
                "y2": by2,
            })
        return out


def filter_ego_and_static_clutter_tracks(
    df: pd.DataFrame,
    frame_w: int,
    frame_h: int,
    *,
    min_static_conf: float = 0.28,
) -> pd.DataFrame:
    """Reject persistent lower-frame ego-mount/handlebar tracks & tiny low-conf static roadside flicker.

    Preserves lateral cut-in vehicles (which translate across the frame) and real stopped/parked vehicles.
    """
    if df.empty or frame_w <= 0 or frame_h <= 0 or "track_id" not in df.columns:
        return df

    has_scene = "scene_id" in df.columns
    group_cols = ["scene_id", "track_id"] if has_scene else ["track_id"]
    drop_keys: set[Any] = set()

    for key, grp in df.groupby(group_cols, sort=False):
        x1 = grp["x1"].to_numpy(dtype=float)
        y1 = grp["y1"].to_numpy(dtype=float)
        x2 = grp["x2"].to_numpy(dtype=float)
        y2 = grp["y2"].to_numpy(dtype=float)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = np.maximum(1.0, x2 - x1)
        bh = np.maximum(1.0, y2 - y1)
        confs = grp["conf"].to_numpy(dtype=float) if "conf" in grp.columns else np.ones(len(grp))
        cls_top = str(grp["cls"].mode().iloc[0]) if "cls" in grp.columns and len(grp) else "car"

        med_x1, med_y1, med_x2, med_y2 = float(np.median(x1)), float(np.median(y1)), float(np.median(x2)), float(np.median(y2))
        y2_std = float(np.std(y2)) if len(y2) > 1 else 0.0
        cx_span = float(np.ptp(cx)) if len(cx) > 1 else 0.0

        # 1. Ego-mount / handlebar / mirror / hood track: sits in ego-mount geometry AND does not translate laterally
        # Use interquartile range (p90 - p10) so bimodal jumps between full handlebar and right-grip don't fool std
        cx_iqr = float(np.percentile(cx, 85) - np.percentile(cx, 15)) if len(cx) >= 4 else cx_span
        is_glued = (len(grp) < 4) or (cx_iqr < 0.14 * frame_w and y2_std < 0.06 * frame_h)
        if is_glued and is_ego_mount_box(med_x1, med_y1, med_x2, med_y2, frame_w, frame_h, cls_top):
            drop_keys.add(key)
            continue

        # 2. Persistent lower-cockpit motorcycle/handlebar crop pinned to lower frame/letterbox border with low jitter
        if (
            len(grp) >= 4
            and y2_std < 0.025 * frame_h
            and med_y2 >= 0.84 * frame_h
            and (med_x2 - med_x1) >= 0.25 * frame_w
            and (cx_iqr < 0.12 * frame_w or (cls_top in ("motorcycle", "bicycle") and (med_x2 - med_x1) >= 0.42 * frame_w))
        ):
            drop_keys.add(key)
            continue

        # 3. Single-frame bottom-border artifact (y2 >= 0.96*H) that never establishes a multi-frame trajectory
        if len(grp) <= 2 and med_y2 >= 0.96 * frame_h:
            drop_keys.add(key)
            continue

        # 4. Tiny stationary low-confidence roadside infrastructure flicker (guardrail post / bush / sign)
        max_conf = float(np.max(confs))
        med_area_frac = float(np.median(bw * bh)) / float(frame_w * frame_h)
        if (
            len(grp) <= 4
            and max_conf < min_static_conf
            and med_area_frac < 0.0025
            and float(np.hypot(np.ptp(cx), np.ptp(cy))) < 4.0
        ):
            drop_keys.add(key)

    if not drop_keys:
        return df

    if has_scene:
        mask = [(sc, tid) not in drop_keys for sc, tid in zip(df["scene_id"], df["track_id"])]
    else:
        mask = [tid not in drop_keys for tid in df["track_id"]]
    return df[mask].reset_index(drop=True)


def assign_sequential_display_ids(
    df: pd.DataFrame,
    *,
    replace_track_id: bool = True,
    preserve_raw_col: bool = False,
) -> pd.DataFrame:
    """Assign deterministic sequential IDs (1, 2, ..., N) ordered by first confirmed appearance frame.

    Eliminates sparse high track IDs (#61, #177, #300, #374) caused by discarded unconfirmed tracker candidates
    so downstream reports and HUD badges display clean sequential #1, #2, #3... identities.
    """
    if df.empty or "track_id" not in df.columns:
        return df

    out = df.copy()
    if preserve_raw_col and "raw_track_id" not in out.columns:
        out["raw_track_id"] = out["track_id"].astype(int)

    has_scene = "scene_id" in out.columns
    if has_scene:
        new_ids = pd.Series(index=out.index, dtype=int)
        for _, scene_grp in out.groupby("scene_id", sort=False):
            # Order tracks by (first_frame, top_to_bottom_y1, raw_track_id)
            first_rows = scene_grp.sort_values(["frame", "track_id"]).groupby("track_id", sort=False).first()
            ordered_tids = (
                first_rows.assign(_tid=first_rows.index)
                .sort_values(["frame", "_tid"])
                .index.tolist()
            )
            id_map = {int(old_tid): new_idx for new_idx, old_tid in enumerate(ordered_tids, start=1)}
            new_ids.loc[scene_grp.index] = scene_grp["track_id"].map(lambda t, m=id_map: m[int(t)])
        if replace_track_id:
            out["track_id"] = new_ids.astype(int)
        if preserve_raw_col:
            out["display_id"] = new_ids.astype(int)
        return out.sort_values(["scene_id", "frame", "track_id"], ignore_index=True)

    first_rows = out.sort_values(["frame", "track_id"]).groupby("track_id", sort=False).first()
    ordered_tids = (
        first_rows.assign(_tid=first_rows.index)
        .sort_values(["frame", "_tid"])
        .index.tolist()
    )
    id_map = {int(old_tid): new_idx for new_idx, old_tid in enumerate(ordered_tids, start=1)}
    mapped = out["track_id"].map(lambda t: id_map[int(t)]).astype(int)
    if replace_track_id:
        out["track_id"] = mapped
    if preserve_raw_col:
        out["display_id"] = mapped
    return out.sort_values(["frame", "track_id"], ignore_index=True)


def stitch_fragmented_tracks(
    df: pd.DataFrame,
    max_gap_frames: int = 12,
    max_scale_ratio: float = 1.85,
) -> pd.DataFrame:
    """Re-link short-occlusion track ID splits matching trajectory projection, size & compatible class."""
    if df.empty or df["track_id"].nunique() < 2:
        return df

    has_scene = "scene_id" in df.columns
    work = df.sort_values(["scene_id", "track_id", "frame"] if has_scene else ["track_id", "frame"]).copy()
    group_cols = ["scene_id", "track_id"] if has_scene else ["track_id"]

    meta: dict[tuple[Any, int], dict[str, Any]] = {}
    for key, g in work.groupby(group_cols, sort=False):
        sc, tid = (key[0], int(key[1])) if has_scene else (0, int(np.ravel(key)[0]))
        fr = g["frame"].to_numpy(dtype=int)
        cx = (0.5 * (g["x1"].to_numpy(dtype=float) + g["x2"].to_numpy(dtype=float)))
        cy = (0.5 * (g["y1"].to_numpy(dtype=float) + g["y2"].to_numpy(dtype=float)))
        bw = np.maximum(1.0, g["x2"].to_numpy(dtype=float) - g["x1"].to_numpy(dtype=float))
        bh = np.maximum(1.0, g["y2"].to_numpy(dtype=float) - g["y1"].to_numpy(dtype=float))
        cls_top = str(g["cls"].mode().iloc[0]) if "cls" in g.columns and len(g) else "car"

        vx_tail = vy_tail = vw_tail = vh_tail = 0.0
        if len(fr) >= 2:
            i0 = max(0, len(fr) - 5)
            dt_t = float(fr[-1] - fr[i0])
            if dt_t > 0:
                vx_tail = float(cx[-1] - cx[i0]) / dt_t
                vy_tail = float(cy[-1] - cy[i0]) / dt_t
                vw_tail = float(bw[-1] - bw[i0]) / dt_t
                vh_tail = float(bh[-1] - bh[i0]) / dt_t
        vx_head = vy_head = 0.0
        if len(fr) >= 2:
            i1 = min(len(fr) - 1, 4)
            dt_h = float(fr[i1] - fr[0])
            if dt_h > 0:
                vx_head = float(cx[i1] - cx[0]) / dt_h
                vy_head = float(cy[i1] - cy[0]) / dt_h

        meta[(sc, tid)] = {
            "sc": sc,
            "tid": tid,
            "f0": int(fr[0]),
            "f1": int(fr[-1]),
            "cx0": float(cx[0]),
            "cy0": float(cy[0]),
            "cx1": float(cx[-1]),
            "cy1": float(cy[-1]),
            "w0": float(bw[0]),
            "h0": float(bh[0]),
            "w1": float(bw[-1]),
            "h1": float(bh[-1]),
            "vx_tail": vx_tail,
            "vy_tail": vy_tail,
            "vw_tail": vw_tail,
            "vh_tail": vh_tail,
            "vx_head": vx_head,
            "vy_head": vy_head,
            "cls": cls_top,
        }

    items = list(meta.values())
    pairs: list[tuple[float, int, Any, int, int]] = []
    for a in items:
        for b in items:
            if a["sc"] != b["sc"] or a["tid"] == b["tid"]:
                continue
            gap = b["f0"] - a["f1"]
            if gap < 1 or gap > max_gap_frames:
                continue
            same_or_4w = (
                a["cls"] == b["cls"]
                or (a["cls"] in _FOUR_WHEEL_GROUP and b["cls"] in _FOUR_WHEEL_GROUP)
                or (a["cls"] in ("bicycle", "motorcycle") and b["cls"] in ("bicycle", "motorcycle"))
            )
            if not same_or_4w:
                continue
            proj_w = max(a["w1"] * 0.5, a["w1"] + a["vw_tail"] * gap * 0.5)
            proj_h = max(a["h1"] * 0.5, a["h1"] + a["vh_tail"] * gap * 0.5)
            wr_raw = b["w0"] / max(a["w1"], 1.0)
            hr_raw = b["h0"] / max(a["h1"], 1.0)
            wr_proj = b["w0"] / max(proj_w, 1.0)
            hr_proj = b["h0"] / max(proj_h, 1.0)
            scale_ok = (
                (1.0 / max_scale_ratio <= wr_raw <= max_scale_ratio and 1.0 / max_scale_ratio <= hr_raw <= max_scale_ratio)
                or (1.0 / max_scale_ratio <= wr_proj <= max_scale_ratio and 1.0 / max_scale_ratio <= hr_proj <= max_scale_ratio)
            )
            if not scale_ok:
                continue
            px_fwd = a["cx1"] + a["vx_tail"] * gap
            py_fwd = a["cy1"] + a["vy_tail"] * gap
            px_bwd = b["cx0"] - b["vx_head"] * gap
            py_bwd = b["cy0"] - b["vy_head"] * gap
            dist_fwd = float(np.hypot(b["cx0"] - px_fwd, b["cy0"] - py_fwd))
            dist_bwd = float(np.hypot(a["cx1"] - px_bwd, a["cy1"] - py_bwd))
            dist = min(dist_fwd, 0.5 * (dist_fwd + dist_bwd))
            gate = max(32.0, 1.75 * max(a["w1"], a["h1"], b["w0"], b["h0"]))
            if dist > gate:
                continue
            sp_a = float(np.hypot(a["vx_tail"], a["vy_tail"]))
            sp_b = float(np.hypot(b["vx_head"], b["vy_head"]))
            if sp_a > 1.5 and sp_b > 1.5:
                cos_dir = (a["vx_tail"] * b["vx_head"] + a["vy_tail"] * b["vy_head"]) / (sp_a * sp_b)
                if cos_dir < -0.45:
                    continue
            pairs.append((dist / max(gate, 1.0), gap, a["sc"], a["tid"], b["tid"]))

    if not pairs:
        return df

    pairs.sort()
    parent: dict[tuple[Any, int], tuple[Any, int]] = {}
    used_prev: set[tuple[Any, int]] = set()
    used_next: set[tuple[Any, int]] = set()

    def _find(node: tuple[Any, int]) -> tuple[Any, int]:
        while node in parent:
            node = parent[node]
        return node

    for _, _, sc, ta, tb in pairs:
        ka, kb = (sc, ta), (sc, tb)
        if ka in used_prev or kb in used_next:
            continue
        root_a = _find(ka)
        if root_a == kb:
            continue
        parent[kb] = root_a
        used_prev.add(ka)
        used_next.add(kb)

    if not parent:
        return df

    if has_scene:
        work["track_id"] = [
            _find((sc, int(tid)))[1] for sc, tid in zip(work["scene_id"], work["track_id"])
        ]
        work = work.drop_duplicates(subset=["scene_id", "track_id", "frame"], keep="first")
        return work.sort_values(["scene_id", "frame", "track_id"], ignore_index=True)

    work["track_id"] = [_find((0, int(tid)))[1] for tid in work["track_id"]]
    work = work.drop_duplicates(subset=["track_id", "frame"], keep="first")
    return work.sort_values(["frame", "track_id"], ignore_index=True)


def _camera_stands_still(video_path, fps: float, frame_w: int, frame_h: int) -> bool:
    """True only when the background was actually measured and did not move."""
    motion = detect_camera_motion(str(video_path), fps=fps, img_w=frame_w or 1280, img_h=frame_h or 720)
    return motion["camera"] == "static" and motion["ego_motion_confidence"] >= 0.25


def track_video(
    video_path: str,
    scene_id: str,
    weights: str | None = None,
    conf: float | None = None,
    tracker: str | None = None,
    *,
    imgsz: int = 640,
    vid_stride: int = 1,
    min_track_conf: float | None = None,
    model: YOLO | None = None,
    densify: bool = True,
    progress_cb: Callable[[int, int], None] | None = None,
    max_frames: int | None = None,
    prefer_exported: bool | None = None,
    prefer_finetuned: bool | None = None,
    multiscale: bool = False,
    stabilize_classes: bool = True,
    filter_ego_mount: bool | None = None,
    assign_display_ids: bool | None = None,
) -> tuple[pd.DataFrame, float]:
    """Run SOTA detector + tracker over a video. Returns (tracks dataframe, effective FPS)."""
    resolved_weights = resolve_weights(
        weights,
        prefer_exported=prefer_exported,
        prefer_finetuned=prefer_finetuned if weights is None else False,
    )
    dev_spec = get_device_spec(resolved_weights)
    if conf is None:
        conf = float(get("detection", "conf_threshold", default=0.16))
    if min_track_conf is None:
        min_track_conf = float(get("detection", "min_track_conf", default=0.25))
    if filter_ego_mount is None:
        filter_ego_mount = bool(get("detection", "filter_ego_mount", default=True))
    if assign_display_ids is None:
        assign_display_ids = bool(get("detection", "assign_display_ids", default=True))
    resolved_tracker = resolve_tracker_config(tracker)

    stride = max(1, int(vid_stride))
    cap = cv2.VideoCapture(str(video_path))
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0) if cap.isOpened() else 30.0
    if not np.isfinite(vid_fps) or vid_fps <= 1.0:
        vid_fps = 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) if cap.isOpened() else 0
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) if cap.isOpened() else 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0

    if max_frames is not None and total_frames > 0:
        total_frames = min(total_frames, int(max_frames))

    if model is None:
        model = _load_yolo_into_detector_dir(resolved_weights)
    elif getattr(model, "predictor", None) is not None:
        # Reset tracker state on reused cached model so track IDs never carry across videos
        model.predictor = None

    rows, n_frames, t0 = [], 0, time.time()
    use_unified_detector = cap.isOpened() and (multiscale or isinstance(model, YOLO))
    if use_unified_detector:
        ms_det = MultiScaleTrafficDetector(
            model,
            tracker_cfg=resolved_tracker,
            conf=conf,
            imgsz=int(imgsz),
            multiscale=bool(multiscale),
            device_spec=dev_spec,
            # one frame cannot tell a car crossing the foreground from a hood, so for a camera that stands
            # still the mount is judged per track below; a moving camera carries its mount with it
            filter_ego_mount=bool(filter_ego_mount) and not _camera_stands_still(video_path, vid_fps, frame_w, frame_h),
        )
        frame_idx = 0
        yield_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_w <= 0 or frame_h <= 0:
                frame_h, frame_w = frame.shape[:2]
            if frame_idx % stride == 0:
                n_frames += 1
                if progress_cb is not None and (yield_idx % 4 == 0):
                    progress_cb(min(frame_idx + stride, total_frames or (frame_idx + stride)), total_frames)
                dets = ms_det.detect_and_track(frame)
                for d in dets:
                    rows.append({"scene_id": scene_id, "frame": frame_idx, **d})
                yield_idx += 1
            frame_idx += 1
            if max_frames is not None and frame_idx >= max_frames:
                break
        cap.release()
    else:
        cap.release()
        target_ids, id_to_name = resolve_model_class_ids(model)
        track_kwargs: dict[str, Any] = {
            "source": video_path,
            "stream": True,
            "persist": True,
            "conf": conf,
            "imgsz": int(imgsz),
            "vid_stride": stride,
            "classes": target_ids,
            "tracker": resolved_tracker,
            "device": dev_spec["device"],
            "verbose": False,
        }
        if dev_spec.get("half"):
            track_kwargs["half"] = True
        results = model.track(**track_kwargs)
        for yield_idx, r in enumerate(results):
            frame_idx = yield_idx * stride
            n_frames += 1
            if (frame_w <= 0 or frame_h <= 0) and getattr(r, "orig_shape", None):
                frame_h, frame_w = int(r.orig_shape[0]), int(r.orig_shape[1])
            if progress_cb is not None and (yield_idx % 4 == 0):
                progress_cb(min(frame_idx + stride, total_frames or (frame_idx + stride)), total_frames)
            if r.boxes is not None and r.boxes.id is not None:
                ids = r.boxes.id.int().tolist()
                xyxy = r.boxes.xyxy.tolist()
                cls = r.boxes.cls.int().tolist()
                confs = r.boxes.conf.tolist()
                for tid, (x1, y1, x2, y2), c, s in zip(ids, xyxy, cls, confs):
                    cls_name = id_to_name.get(c, normalize_class_name(VEHICLE_CLASSES.get(c, "car")) or "car")
                    rows.append({
                        "scene_id": scene_id, "frame": frame_idx, "track_id": tid,
                        "cls": cls_name, "conf": round(s, 3),
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    })
            if max_frames is not None and (frame_idx + stride) >= max_frames:
                break

    if progress_cb is not None:
        progress_cb(total_frames or (n_frames * stride), total_frames or (n_frames * stride))

    fps = (n_frames * stride) / max(time.time() - t0, 1e-6)
    cols = ["scene_id", "frame", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"]
    df = pd.DataFrame(rows, columns=cols)
    if not df.empty and filter_ego_mount and frame_w > 0 and frame_h > 0:
        df = filter_ego_and_static_clutter_tracks(df, frame_w, frame_h)
    if not df.empty and min_track_conf > 0:
        grp_key = ["scene_id", "track_id"] if "scene_id" in df.columns else "track_id"
        peak = df.groupby(grp_key)["conf"].transform("max")
        df = df[peak >= min_track_conf].reset_index(drop=True)
    if not df.empty:
        df = deduplicate_overlapping_tracks(df)
        df = fuse_rider_tracks(df)
        max_stitch_s = float(get("tracking", "max_stitch_gap_s", default=1.0))
        gap_frames = max(8, min(60, round(max_stitch_s * vid_fps)))
        df = stitch_fragmented_tracks(df, max_gap_frames=gap_frames)
        df = deduplicate_overlapping_tracks(df)
        if stabilize_classes:
            df = stabilize_track_categories(df)
        if assign_display_ids:
            df = assign_sequential_display_ids(df, replace_track_id=True, preserve_raw_col=True)
    if stride > 1 and densify and not df.empty:
        df = _densify_strided_tracks(df, stride, total_frames)
        if assign_display_ids:
            df = assign_sequential_display_ids(df, replace_track_id=True, preserve_raw_col=True)
    return df, fps


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


def deduplicate_overlapping_tracks(
    df: pd.DataFrame,
    min_shared: int = 3,
    iou_thresh: float = 0.45,
    ios_thresh: float = 0.72,
) -> pd.DataFrame:
    """Suppress redundant track IDs spawned on the same physical object.

    Low confidence thresholds increase recall for occluded vehicles but can
    yield co-occurring duplicate boxes on the same object; merging only when
    co-occurring median overlap stays high preserves genuine passing vehicles.
    """
    if df.empty or "track_id" not in df.columns:
        return df

    has_scene = "scene_id" in df.columns
    if has_scene and df["scene_id"].nunique() > 1:
        parts = [
            deduplicate_overlapping_tracks(
                grp,
                min_shared=min_shared,
                iou_thresh=iou_thresh,
                ios_thresh=ios_thresh,
            )
            for _, grp in df.groupby("scene_id", sort=False)
        ]
        return pd.concat(parts, ignore_index=True)

    if df["track_id"].nunique() < 2:
        return df
    has_conf = "conf" in df.columns
    n_rows = len(df)
    frame_groups: dict[tuple, list[tuple]] = {}
    track_confs: dict = {}

    for scene_id, frame, tid, conf, x1, y1, x2, y2 in zip(
        df["scene_id"] if has_scene else [0] * n_rows,
        df["frame"],
        df["track_id"],
        df["conf"] if has_conf else [1.0] * n_rows,
        df["x1"],
        df["y1"],
        df["x2"],
        df["y2"],
    ):
        track_confs.setdefault(tid, []).append(float(conf))
        frame_groups.setdefault((scene_id, int(frame)), []).append(
            (tid, float(x1), float(y1), float(x2), float(y2))
        )

    pair_overlaps: dict[tuple, list[tuple[float, float, float]]] = {}
    for boxes in frame_groups.values():
        if len(boxes) < 2:
            continue
        for i in range(len(boxes)):
            ta, ax1, ay1, ax2, ay2 = boxes[i]
            aw, ah = max(0.0, ax2 - ax1), max(0.0, ay2 - ay1)
            area_a = aw * ah
            diag_a = float(np.hypot(aw, ah))
            for j in range(i + 1, len(boxes)):
                tb, bx1, by1, bx2, by2 = boxes[j]
                if ta == tb:
                    continue
                bw, bh = max(0.0, bx2 - bx1), max(0.0, by2 - by1)
                area_b = bw * bh
                min_area = min(area_a, area_b)
                min_diag = max(1.0, min(diag_a, float(np.hypot(bw, bh))))
                c_dist = float(np.hypot(0.5 * (ax1 + ax2) - 0.5 * (bx1 + bx2), 0.5 * (ay1 + ay2) - 0.5 * (by1 + by2))) / min_diag
                if min_area <= 0.0:
                    iou, ios = 0.0, 0.0
                else:
                    iw = min(ax2, bx2) - max(ax1, bx1)
                    ih = min(ay2, by2) - max(ay1, by1)
                    if iw <= 0.0 or ih <= 0.0:
                        iou, ios = 0.0, 0.0
                    else:
                        inter = iw * ih
                        union = area_a + area_b - inter
                        iou = inter / union if union > 0.0 else 0.0
                        ios = inter / min_area
                pair_overlaps.setdefault((ta, tb) if ta < tb else (tb, ta), []).append((iou, ios, c_dist))

    def _tie_key(tid) -> int:
        try:
            return -int(tid)
        except (TypeError, ValueError):
            return 0

    track_rank = {
        tid: (len(confs), _median(confs), _tie_key(tid))
        for tid, confs in track_confs.items()
    }
    candidates = []
    for (ta, tb), vals in pair_overlaps.items():
        min_len = min(len(track_confs.get(ta, ())), len(track_confs.get(tb, ())))
        short_ghost = (2 <= min_len <= 4) and len(vals) >= max(2, int(np.ceil(0.60 * min_len)))
        if len(vals) < min_shared and not short_ghost:
            continue
        med_iou = _median([v[0] for v in vals])
        med_ios = _median([v[1] for v in vals])
        med_cd = _median([v[2] for v in vals])
        if med_iou >= iou_thresh or (med_ios >= ios_thresh and (med_iou >= 0.24 or med_cd <= 0.42)):
            keep, drop = (ta, tb) if track_rank[ta] >= track_rank[tb] else (tb, ta)
            candidates.append((track_rank[keep], track_rank[drop], keep, drop))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    dropped: set = set()
    renamed: dict = {}
    frames = {tid: {int(f) for f in grp} for tid, grp in df.groupby("track_id")["frame"]}
    for _, _, keep, drop in candidates:
        if keep not in dropped and drop not in dropped:
            dropped.add(drop)
            if len(frames[drop] & frames[keep]) < 0.60 * len(frames[drop]):
                # the same object for a moment only: the rest of the track is its own history, so keep it
                renamed[drop] = keep
    if not dropped:
        return df
    out = df[~df["track_id"].isin(dropped - set(renamed))].copy()
    if renamed:
        kept_frames = {keep: set(frames[keep]) for keep in renamed.values()}
        take = []
        for i, frame, tid in zip(out.index, out["frame"], out["track_id"]):
            if tid in renamed:
                if int(frame) in kept_frames[renamed[tid]]:
                    continue                                   # the kept track already has this frame
                kept_frames[renamed[tid]].add(int(frame))
            take.append(i)
        out = out.loc[take]
        out["track_id"] = out["track_id"].map(lambda t: renamed.get(t, t)).astype(df["track_id"].dtype)
        out = out.sort_values(["frame", "track_id"], kind="mergesort")
    return out.reset_index(drop=True)


MIN_RIDING_FRAMES = 15


def fuse_rider_tracks(
    df: pd.DataFrame,
    min_shared: int = 3,
    horiz_overlap_thresh: float = 0.50,
    stack_gap_frac: float = 0.30,
) -> pd.DataFrame:
    """Fuse person tracks riding on bicycles or motorcycles into the vehicle track.

    When a person box co-occurs across >= min_shared frames overlapping or resting above
    a bicycle/motorcycle box with matching displacement, drop the phantom person track and
    extend the vehicle box top (y1) to include the rider while keeping wheel ground contact (y2).
    """
    if df.empty or "cls" not in df.columns or df["track_id"].nunique() < 2:
        return df

    has_scene = "scene_id" in df.columns
    scene_vals = df["scene_id"].tolist() if has_scene else [0] * len(df)
    persons: dict[tuple, dict[int, tuple[int, float, float, float, float]]] = {}
    bikes: dict[tuple, dict[int, tuple[int, float, float, float, float]]] = {}

    for idx, sc, fr, tid, cls_name, x1, y1, x2, y2 in zip(
        df.index, scene_vals, df["frame"], df["track_id"], df["cls"],
        df["x1"], df["y1"], df["x2"], df["y2"],
    ):
        cls_s = str(cls_name)
        if cls_s == "person":
            persons.setdefault((sc, tid), {})[int(fr)] = (idx, float(x1), float(y1), float(x2), float(y2))
        elif cls_s in ("bicycle", "motorcycle"):
            bikes.setdefault((sc, tid), {})[int(fr)] = (idx, float(x1), float(y1), float(x2), float(y2))

    if not persons or not bikes:
        return df

    bikes_by_scene: dict[Any, list[tuple[Any, dict]]] = {}
    for (sc, b_tid), f_map in bikes.items():
        bikes_by_scene.setdefault(sc, []).append((b_tid, f_map))

    candidates: list[tuple[int, float, Any, Any, Any, list[tuple[int, float]]]] = []
    for (sc, p_tid), p_map in persons.items():
        for b_tid, b_map in bikes_by_scene.get(sc, []):
            shared = sorted(set(p_map.keys()) & set(b_map.keys()))
            if len(shared) < min_shared:
                continue
            horiz_ratios: list[float] = []
            matched = 0
            ref_sizes: list[float] = []
            p_centers: list[tuple[float, float]] = []
            b_centers: list[tuple[float, float]] = []
            y1_updates: list[tuple[int, float]] = []
            for f in shared:
                _, px1, py1, px2, py2 = p_map[f]
                b_idx, bx1, by1, bx2, by2 = b_map[f]
                pw, ph = max(1e-6, px2 - px1), max(1e-6, py2 - py1)
                bw, bh = max(1e-6, bx2 - bx1), max(1e-6, by2 - by1)
                horiz_ov = max(0.0, min(px2, bx2) - max(px1, bx1))
                hr = horiz_ov / min(pw, bw)
                horiz_ratios.append(hr)
                ref_sizes.append(max(bw, bh))
                v_ov = min(py2, by2) - max(py1, by1)
                py_mid = 0.5 * (py1 + py2)
                vert_ok = (
                    v_ov >= -stack_gap_frac * max(ph, bh)
                    and py_mid <= by2 + 0.08 * bh
                    and py1 <= by1 + 0.40 * bh
                )
                if hr >= horiz_overlap_thresh and vert_ok:
                    matched += 1
                    y1_updates.append((b_idx, min(by1, py1)))
                p_centers.append((0.5 * (px1 + px2), py_mid))
                b_centers.append((0.5 * (bx1 + bx2), 0.5 * (by1 + by2)))

            if matched < min_shared or (matched / len(shared)) < 0.60:
                continue
            med_hr = _median(horiz_ratios)
            if med_hr < horiz_overlap_thresh:
                continue

            dpx = p_centers[-1][0] - p_centers[0][0]
            dpy = p_centers[-1][1] - p_centers[0][1]
            dbx = b_centers[-1][0] - b_centers[0][0]
            dby = b_centers[-1][1] - b_centers[0][1]
            disp_p = float(np.hypot(dpx, dpy))
            disp_b = float(np.hypot(dbx, dby))
            disp_err = float(np.hypot(dpx - dbx, dpy - dby))
            ref_scale = _median(ref_sizes)
            if disp_err > max(0.45 * ref_scale, 0.35 * max(disp_p, disp_b)):
                continue
            if disp_p > max(10.0, 0.3 * ref_scale) and disp_b > max(10.0, 0.3 * ref_scale):
                cos_sim = (dpx * dbx + dpy * dby) / (disp_p * disp_b)
                if cos_sim < 0.45:
                    continue

            # a few matching frames out of a long walk are a pedestrian going past, not a rider
            if matched < min(MIN_RIDING_FRAMES, 0.60 * len(p_map)):
                continue
            candidates.append((matched, med_hr, sc, p_tid, b_tid, y1_updates))

    if not candidates:
        return df

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    fused_persons: set[tuple[Any, Any]] = set()
    out = df.copy()
    for _, _, sc, p_tid, b_tid, y1_updates in candidates:
        if (sc, p_tid) in fused_persons:
            continue
        fused_persons.add((sc, p_tid))
        for b_idx, new_y1 in y1_updates:
            if new_y1 < float(out.at[b_idx, "y1"]):
                out.at[b_idx, "y1"] = new_y1

    if not fused_persons:
        return df
    keep_mask = [
        (sc, tid) not in fused_persons
        for sc, tid in zip(scene_vals, out["track_id"])
    ]
    return out[keep_mask].reset_index(drop=True)
