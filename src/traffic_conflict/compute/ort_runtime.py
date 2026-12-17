"""ONNX Runtime multi-provider execution engine for CPU, DirectML, CoreML, and CUDA inference."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from ..risk.features import EXTENDED_FEATURES, ensure_feature_columns
from ..risk.gpu_trainer import apply_isotonic_payload

COCO_VEHICLE_CLASS_MAP: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
CANONICAL_CLASS_MAP: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "bus",
    5: "truck",
}
_CLASS_ALIASES: dict[str, str] = {
    "person": "person",
    "pedestrian": "person",
    "rider": "person",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "cyclist": "bicycle",
    "car": "car",
    "van": "car",
    "suv": "car",
    "taxi": "car",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "motor": "motorcycle",
    "bus": "bus",
    "truck": "truck",
}


def default_intra_op_threads(cpu_count: int | None = None) -> int:
    """Bounded intra-op thread count (`min(6, cpu_count // 2)`) to prevent laptop CPU thermal throttling."""
    logical = int(cpu_count if cpu_count is not None else (os.cpu_count() or 4))
    return max(1, min(6, max(1, logical // 2)))


def select_ort_providers(*, prefer_gpu: bool = True) -> list[str]:
    """Select ordered ONNX Runtime execution providers based on installed runtime & hardware."""
    import onnxruntime as ort

    available = [str(p) for p in (ort.get_available_providers() or [])]
    if not prefer_gpu:
        return ["CPUExecutionProvider"] if "CPUExecutionProvider" in available or not available else available

    cuda_ok = False
    mps_ok = False
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        mps_mod = getattr(torch.backends, "mps", None)
        mps_ok = bool(not cuda_ok and mps_mod is not None and mps_mod.is_available())
    except Exception:  # noqa: BLE001
        cuda_ok = False
        mps_ok = False

    ordered: list[str] = []
    if cuda_ok and "CUDAExecutionProvider" in available:
        ordered.append("CUDAExecutionProvider")
    if "DmlExecutionProvider" in available:
        ordered.append("DmlExecutionProvider")
    if mps_ok and "CoreMLExecutionProvider" in available:
        ordered.append("CoreMLExecutionProvider")
    if "CPUExecutionProvider" in available or not ordered:
        ordered.append("CPUExecutionProvider")
    return ordered


def create_ort_session(
    model_or_bytes: str | Path | bytes,
    *,
    providers: list[str] | None = None,
    prefer_gpu: bool = True,
    intra_op_num_threads: int | None = None,
    inter_op_num_threads: int = 1,
    graph_opt_level: str = "all",
) -> Any:
    """Create an optimized `onnxruntime.InferenceSession` with bounded threads and CPU fallback."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opt_map = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    opts.graph_optimization_level = opt_map.get(
        str(graph_opt_level).lower(),
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    )
    opts.intra_op_num_threads = (
        default_intra_op_threads()
        if intra_op_num_threads is None
        else max(1, int(intra_op_num_threads))
    )
    opts.inter_op_num_threads = max(1, int(inter_op_num_threads))

    target: str | bytes = model_or_bytes if isinstance(model_or_bytes, (bytes, bytearray)) else str(model_or_bytes)
    if isinstance(target, bytearray):
        target = bytes(target)

    chosen_providers = list(providers) if providers is not None else select_ort_providers(prefer_gpu=prefer_gpu)
    try:
        return ort.InferenceSession(target, sess_options=opts, providers=chosen_providers)
    except Exception:
        if chosen_providers == ["CPUExecutionProvider"]:
            raise
        return ort.InferenceSession(target, sess_options=opts, providers=["CPUExecutionProvider"])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _prior_shift(prob: np.ndarray, keep_rate: float) -> np.ndarray:
    if not (0.0 < keep_rate < 1.0):
        return prob
    p = np.clip(prob, 0.0, 1.0)
    return (p * keep_rate) / np.maximum(p * keep_rate + (1.0 - p), 1e-12)


def _load_ort_sidecar(path: Path) -> dict[str, Any]:
    for cand in (Path(f"{path}.json"), path.with_suffix(".json")):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict) and str(data.get("format", "")).startswith("onnx"):
                    return data
            except (OSError, ValueError):
                continue
    return {}


class OrtRiskRunner:
    """ONNX Runtime wrapper for tabular risk scoring models."""

    def __init__(
        self,
        model_or_bytes: str | Path | bytes,
        *,
        feature_cols: list[str] | None = None,
        iso: dict[str, Any] | None = None,
        neg_keep_rate: float = 1.0,
        output_kind: str = "logits",
        providers: list[str] | None = None,
        prefer_gpu: bool = False,
        intra_op_num_threads: int | None = None,
    ) -> None:
        sidecar: dict[str, Any] = {}
        if isinstance(model_or_bytes, (str, Path)):
            sidecar = _load_ort_sidecar(Path(model_or_bytes))

        self.session = create_ort_session(
            model_or_bytes,
            providers=providers,
            prefer_gpu=prefer_gpu,
            intra_op_num_threads=intra_op_num_threads,
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        self.input_name = str(inputs[0].name)
        self.output_name = str(outputs[0].name)
        self.active_providers = list(self.session.get_providers())

        meta_map: dict[str, str] = {}
        try:
            meta_map = dict(self.session.get_modelmeta().custom_metadata_map or {})
        except Exception:  # noqa: BLE001
            meta_map = {}

        if feature_cols is not None:
            self.feature_cols = [str(c) for c in feature_cols]
        elif sidecar.get("feature_cols"):
            self.feature_cols = [str(c) for c in sidecar["feature_cols"]]
        elif meta_map.get("feature_cols"):
            self.feature_cols = [str(c) for c in json.loads(meta_map["feature_cols"])]
        else:
            in_shape = inputs[0].shape
            in_dim = int(in_shape[-1]) if (in_shape and isinstance(in_shape[-1], int)) else len(EXTENDED_FEATURES)
            self.feature_cols = list(EXTENDED_FEATURES[:in_dim])

        if iso is not None:
            self.iso = iso
        elif sidecar.get("iso") is not None:
            self.iso = sidecar["iso"]
        elif meta_map.get("iso"):
            self.iso = json.loads(meta_map["iso"])
        else:
            self.iso = None

        self.neg_keep_rate = float(sidecar.get("neg_keep_rate", neg_keep_rate))
        self.output_kind = str(sidecar.get("output_kind", meta_map.get("output_kind", output_kind))).lower()

    def predict_raw_logits(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return raw model outputs as 1-D float64 array."""
        if isinstance(X, pd.DataFrame):
            if X.empty:
                return np.zeros(0, dtype=np.float64)
            prepared = ensure_feature_columns(X, self.feature_cols)[self.feature_cols]
            arr = prepared.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=True)
        else:
            arr = np.asarray(X, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
        if not len(arr):
            return np.zeros(0, dtype=np.float64)
        arr = np.ascontiguousarray(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
        out = self.session.run([self.output_name], {self.input_name: arr})[0]
        return np.asarray(out, dtype=np.float64).reshape(-1)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return prior-shifted probabilities in [0, 1]."""
        raw_out = self.predict_raw_logits(X)
        if not len(raw_out):
            return raw_out
        if self.output_kind in ("prob", "proba", "probability", "probabilities"):
            probs = np.clip(raw_out, 0.0, 1.0)
        else:
            probs = _sigmoid(raw_out)
        return _prior_shift(probs, self.neg_keep_rate)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Compute 0-100 calibrated conflict risk scores matching `MLScorer.score()`."""
        if not len(df):
            return np.array([], dtype=float)
        raw = self.predict_proba(df)
        if self.iso is not None:
            prob = 0.88 * apply_isotonic_payload(self.iso, raw) + 0.12 * raw
        else:
            prob = raw
        risk = 100.0 * prob
        if "ttc_2d" in df and "miss_distance" in df:
            t2d = df["ttc_2d"].to_numpy()
            miss = df["miss_distance"].to_numpy()
            closing = df["closing_speed"].to_numpy() if "closing_speed" in df else np.zeros(len(df))
            wide_pass = np.isinf(t2d) & (miss > 3.8) & (closing < 15.0)
            risk = np.where(wide_pass, np.minimum(risk, 25.0), risk)
        return np.clip(risk, 0.0, 100.0)


def _parse_names_metadata(meta_map: dict[str, str], sidecar: dict[str, Any]) -> dict[int, str]:
    raw_names = sidecar.get("names") or meta_map.get("names")
    parsed: dict[int, str] = {}
    if isinstance(raw_names, str) and raw_names.strip():
        try:
            raw_names = ast.literal_eval(raw_names)
        except (ValueError, SyntaxError):
            try:
                raw_names = json.loads(raw_names)
            except ValueError:
                raw_names = None
    if isinstance(raw_names, dict):
        for k, v in raw_names.items():
            canon = _CLASS_ALIASES.get(str(v).strip().lower())
            if canon is not None:
                parsed[int(k)] = canon
    elif isinstance(raw_names, (list, tuple)):
        for idx, v in enumerate(raw_names):
            canon = _CLASS_ALIASES.get(str(v).strip().lower())
            if canon is not None:
                parsed[int(idx)] = canon
    return parsed


def _letterbox(
    image: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = image.shape[:2]
    target_h, target_w = int(new_shape[0]), int(new_shape[1])
    ratio = min(target_h / max(h, 1), target_w / max(w, 1))
    new_unpad = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    dw = (target_w - new_unpad[0]) / 2.0
    dh = (target_h - new_unpad[1]) / 2.0
    resized = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR) if (w, h) != new_unpad else image
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    if padded.shape[:2] != (target_h, target_w):
        padded = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return padded, ratio, (dw, dh)


class OrtDetectorRunner:
    """Lightweight ONNX Runtime wrapper for YOLO26 / traffic object detection."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: list[str] | None = None,
        prefer_gpu: bool = True,
        intra_op_num_threads: int | None = None,
        default_imgsz: int = 640,
    ) -> None:
        self.model_path = Path(model_path)
        sidecar = _load_ort_sidecar(self.model_path)

        self.session = create_ort_session(
            self.model_path,
            providers=providers,
            prefer_gpu=prefer_gpu,
            intra_op_num_threads=intra_op_num_threads,
        )
        inp = self.session.get_inputs()[0]
        self.input_name = str(inp.name)
        self.output_names = [str(o.name) for o in self.session.get_outputs()]
        self.active_providers = list(self.session.get_providers())
        self.input_type = str(inp.type)

        in_shape = list(inp.shape)
        self.static_hw: tuple[int, int] | None = None
        if len(in_shape) == 4 and isinstance(in_shape[2], int) and isinstance(in_shape[3], int):
            self.static_hw = (int(in_shape[2]), int(in_shape[3]))
        self.default_imgsz = int(self.static_hw[0] if self.static_hw else default_imgsz)

        meta_map: dict[str, str] = {}
        try:
            meta_map = dict(self.session.get_modelmeta().custom_metadata_map or {})
        except Exception:  # noqa: BLE001
            meta_map = {}
        self.class_map = _parse_names_metadata(meta_map, sidecar)

    def _resolve_class_map(self, num_classes: int) -> dict[int, str]:
        if self.class_map:
            return self.class_map
        if num_classes <= 6:
            return {k: v for k, v in CANONICAL_CLASS_MAP.items() if k < num_classes}
        return COCO_VEHICLE_CLASS_MAP

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run detection on a BGR frame and return canonical traffic detections."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        orig_h, orig_w = frame_bgr.shape[:2]
        target_hw = self.static_hw or (int(imgsz or self.default_imgsz), int(imgsz or self.default_imgsz))

        padded, ratio, (pad_w, pad_h) = _letterbox(frame_bgr, target_hw)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        dtype = np.float16 if "float16" in self.input_type else np.float32
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...], dtype=dtype) / dtype(255.0)

        raw = self.session.run([self.output_names[0]], {self.input_name: tensor})[0]
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.size == 0:
            return []

        # Case 1: End-to-end post-NMS output [N, 6] -> [x1, y1, x2, y2, score, cls_id]
        if arr.shape[1] == 6:
            valid_mask = arr[:, 4] >= float(conf)
            rows = arr[valid_mask]
            if not len(rows):
                return []
            cls_ids = rows[:, 5].astype(int)
            cmap = self._resolve_class_map(max(80, int(cls_ids.max()) + 1))
            detections: list[dict[str, Any]] = []
            for x1, y1, x2, y2, score, cid in rows:
                cname = cmap.get(int(cid))
                if cname is None:
                    continue
                bx1 = float(np.clip((x1 - pad_w) / max(ratio, 1e-6), 0.0, orig_w))
                by1 = float(np.clip((y1 - pad_h) / max(ratio, 1e-6), 0.0, orig_h))
                bx2 = float(np.clip((x2 - pad_w) / max(ratio, 1e-6), 0.0, orig_w))
                by2 = float(np.clip((y2 - pad_h) / max(ratio, 1e-6), 0.0, orig_h))
                if bx2 > bx1 + 1.0 and by2 > by1 + 1.0:
                    detections.append({
                        "x1": bx1,
                        "y1": by1,
                        "x2": bx2,
                        "y2": by2,
                        "conf": float(score),
                        "cls_id": int(cid),
                        "cls": cname,
                    })
            return detections

        # Case 2: Standard YOLO output [4+nc, N] -> transpose to [N, 4+nc]
        if arr.shape[0] >= 5 and (arr.shape[0] < arr.shape[1] or arr.shape[1] < 5):
            arr = arr.T
        if arr.shape[1] < 5:
            return []

        num_classes = arr.shape[1] - 4
        cmap = self._resolve_class_map(num_classes)
        target_ids = sorted(k for k in cmap if 0 <= k < num_classes)
        if not target_ids:
            return []

        scores_mat = arr[:, 4:]
        sub_scores = scores_mat[:, target_ids]
        best_col = np.argmax(sub_scores, axis=1)
        best_scores = sub_scores[np.arange(len(arr)), best_col]
        keep = best_scores >= float(conf)
        if not np.any(keep):
            return []

        kept_boxes = arr[keep, :4]
        kept_scores = best_scores[keep]
        kept_cids = np.array([target_ids[i] for i in best_col[keep]], dtype=int)

        cx, cy, bw, bh = kept_boxes[:, 0], kept_boxes[:, 1], kept_boxes[:, 2], kept_boxes[:, 3]
        x1 = np.clip((cx - 0.5 * bw - pad_w) / max(ratio, 1e-6), 0.0, orig_w)
        y1 = np.clip((cy - 0.5 * bh - pad_h) / max(ratio, 1e-6), 0.0, orig_h)
        w_box = np.clip(bw / max(ratio, 1e-6), 1.0, orig_w)
        h_box = np.clip(bh / max(ratio, 1e-6), 1.0, orig_h)

        nms_boxes = np.stack([x1, y1, w_box, h_box], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, kept_scores.tolist(), float(conf), float(iou))
        if len(indices) == 0:
            return []

        flat_idx = np.asarray(indices).reshape(-1).tolist()
        detections = []
        for idx in flat_idx:
            cid = int(kept_cids[idx])
            cname = cmap.get(cid)
            if cname is None:
                continue
            bx1 = float(x1[idx])
            by1 = float(y1[idx])
            bx2 = float(min(orig_w, bx1 + w_box[idx]))
            by2 = float(min(orig_h, by1 + h_box[idx]))
            if bx2 > bx1 + 1.0 and by2 > by1 + 1.0:
                detections.append({
                    "x1": bx1,
                    "y1": by1,
                    "x2": bx2,
                    "y2": by2,
                    "conf": float(kept_scores[idx]),
                    "cls_id": cid,
                    "cls": cname,
                })
        return detections
