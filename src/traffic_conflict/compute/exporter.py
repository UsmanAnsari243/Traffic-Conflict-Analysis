"""ONNX FP32/FP16/INT8 & optional TensorRT model exporter with parity checks and AGPL-3.0 sidecars."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..models import registry
from ..models.trust import read_verified
from ..risk.gpu_trainer import (
    TabularRiskMLP,
    load_pt_risk_model_bytes,
    serialize_isotonic,
)
from .ort_runtime import OrtRiskRunner, create_ort_session

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_USAGE_SCOPE = "agpl_commercial_clean"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _sidecar_path_for(target: Path) -> Path:
    """Return sidecar JSON path, avoiding collisions with an existing sibling .pt/.joblib sidecar."""
    if target.suffix.lower() in (".onnx", ".engine") and (
        target.with_suffix(".pt").is_file()
        or target.with_suffix(".pth").is_file()
        or target.with_suffix(".joblib").is_file()
    ):
        return Path(f"{target}.json")
    return target.with_suffix(".json")


def _read_sidecar_for(path: Path) -> dict[str, Any]:
    for cand in (Path(f"{path}.json"), path.with_suffix(".json")):
        data = _read_json_if_exists(cand)
        if data:
            return data
    return {}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _ensure_onnx_available() -> None:
    if importlib.util.find_spec("onnx") is None:
        raise RuntimeError(
            "The 'onnx' package (>=1.16, Apache-2.0) is required for ONNX/INT8 quantization. "
            "Install it via: pip install 'onnx>=1.16'"
        )


def _realistic_mlp_samples(model: TabularRiskMLP, n_samples: int = 256, seed: int = 42) -> np.ndarray:
    mean = model.feature_mean.detach().cpu().numpy().astype(np.float32)
    std = np.maximum(model.feature_std.detach().cpu().numpy().astype(np.float32), 1e-3)
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(mean + rng.standard_normal((n_samples, len(mean))) * std, dtype=np.float32)


def export_risk_mlp_onnx(
    source: str | Path | TabularRiskMLP,
    out_path: str | Path,
    *,
    feature_cols: list[str] | None = None,
    iso: Any = None,
    neg_keep_rate: float = 1.0,
    opset: int = 17,
    expected_sha256: str | None = None,
    usage_scope: str | None = None,
    simplify: bool = True,
    register: bool = False,
    calib_samples: np.ndarray | None = None,
) -> dict[str, Any]:
    """Export a `TabularRiskMLP` (.pt or live module) to FP32 ONNX with parity verification & `.json` sidecar."""
    src_meta: dict[str, Any] = {}
    source_sha = ""
    if isinstance(source, (str, Path)):
        src_path = Path(source)
        raw_bytes = read_verified(src_path, expected_sha256=expected_sha256)
        source_sha = hashlib.sha256(raw_bytes).hexdigest()
        model, pt_meta = load_pt_risk_model_bytes(raw_bytes, device="cpu")
        src_meta = _read_json_if_exists(src_path.with_suffix(".json"))
        resolved_cols = list(feature_cols or pt_meta["feature_cols"])
        resolved_iso = iso if iso is not None else pt_meta.get("iso")
        resolved_keep = float(pt_meta.get("neg_keep_rate", neg_keep_rate))
    else:
        model = source.to("cpu").eval()
        resolved_cols = list(feature_cols or getattr(model, "_tc_feature_cols", []))
        if not resolved_cols:
            raise ValueError("feature_cols must be provided when exporting an in-memory TabularRiskMLP")
        resolved_iso = serialize_isotonic(iso) if iso is not None else None
        resolved_keep = float(neg_keep_rate)

    resolved_scope = str(usage_scope or src_meta.get("usage_scope") or DEFAULT_USAGE_SCOPE)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((4, len(resolved_cols)), dtype=torch.float32)

    tmp_onnx = target.with_name(f".{target.name}.{os.getpid()}.tmp.onnx")
    try:
        model.eval()
        torch.onnx.export(
            model,
            (dummy,),
            str(tmp_onnx),
            opset_version=int(opset),
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
            dynamo=False,
        )
        if simplify and importlib.util.find_spec("onnxslim") is not None:
            try:
                import onnx
                import onnxslim

                slimmed = onnxslim.slim(onnx.load(str(tmp_onnx)))
                onnx.save(slimmed, str(tmp_onnx))
            except Exception as exc:  # noqa: BLE001
                import logging

                logging.getLogger(__name__).debug("onnxslim simplification skipped: %s", exc)
        os.replace(tmp_onnx, target)
    finally:
        if tmp_onnx.exists():
            tmp_onnx.unlink(missing_ok=True)

    # Parity verification against PyTorch reference
    samples = (
        np.ascontiguousarray(calib_samples, dtype=np.float32)
        if calib_samples is not None
        else _realistic_mlp_samples(model, n_samples=128)
    )
    with torch.no_grad():
        ref_logits = model(torch.from_numpy(samples)).detach().cpu().numpy().astype(np.float64).reshape(-1)
    runner = OrtRiskRunner(
        target,
        feature_cols=resolved_cols,
        iso=serialize_isotonic(resolved_iso) if resolved_iso is not None else None,
        neg_keep_rate=resolved_keep,
        output_kind="logits",
        prefer_gpu=False,
    )
    ort_logits = runner.predict_raw_logits(samples)
    ref_probs = _sigmoid(ref_logits)
    ort_probs = _sigmoid(ort_logits)
    max_abs_logit_diff = float(np.max(np.abs(ref_logits - ort_logits))) if len(samples) else 0.0
    max_abs_prob_diff = float(np.max(np.abs(ref_probs - ort_probs))) if len(samples) else 0.0
    mae_prob = float(np.mean(np.abs(ref_probs - ort_probs))) if len(samples) else 0.0

    artifact_sha = _sha256_file(target)
    sidecar = {
        "format": "onnx_fp32",
        "precision": "fp32",
        "opset": int(opset),
        "backend": "onnx_mlp",
        "output_kind": "logits",
        "license": "AGPL-3.0",
        "usage_scope": resolved_scope,
        "artifact_sha256": artifact_sha,
        "source_model_sha256": source_sha,
        "parity_max_abs_diff": round(max_abs_prob_diff, 8),
        "parity_max_abs_logit_diff": round(max_abs_logit_diff, 8),
        "parity_prob_mae": round(mae_prob, 8),
        "feature_cols": resolved_cols,
        "in_features": len(resolved_cols),
        "neg_keep_rate": resolved_keep,
        "iso": serialize_isotonic(resolved_iso) if resolved_iso is not None else None,
        "feature_mean": model.feature_mean.detach().cpu().tolist(),
        "feature_std": model.feature_std.detach().cpu().tolist(),
        "metrics": dict(src_meta.get("metrics") or {}),
    }
    sidecar_path = _atomic_write_json(_sidecar_path_for(target), sidecar)

    reg_entry = None
    if register:
        reg_entry = registry.register_model(
            target,
            model_type="risk",
            provenance=str(src_meta.get("data_provenance") or "onnx_export"),
            expected_sha256=artifact_sha,
            run_smoke=True,
        )

    return {
        "artifact_path": target,
        "sidecar_path": sidecar_path,
        "artifact_sha256": artifact_sha,
        "source_model_sha256": source_sha,
        "parity_max_abs_diff": max_abs_prob_diff,
        "parity_prob_mae": mae_prob,
        "sidecar": sidecar,
        "registry_entry": reg_entry,
    }


def quantize_risk_onnx_int8(
    fp32_onnx_path: str | Path,
    out_int8_path: str | Path,
    *,
    calib_samples: np.ndarray | None = None,
    method: str = "qdq",
    usage_scope: str | None = None,
    register: bool = False,
) -> dict[str, Any]:
    """Quantize an FP32 ONNX risk model to INT8 (QDQ static or dynamic) and verify parity."""
    _ensure_onnx_available()
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quant_pre_process,
        quantize_dynamic,
        quantize_static,
    )

    src = Path(fp32_onnx_path)
    if not src.is_file():
        raise FileNotFoundError(f"FP32 ONNX risk model not found: {src}")
    src_meta = _read_sidecar_for(src)
    fp32_sha = _sha256_file(src)
    source_sha = str(src_meta.get("source_model_sha256") or fp32_sha)
    resolved_scope = str(usage_scope or src_meta.get("usage_scope") or DEFAULT_USAGE_SCOPE)

    fp32_runner = OrtRiskRunner(src, prefer_gpu=False)
    n_feat = len(fp32_runner.feature_cols)
    if calib_samples is None:
        mean = np.asarray(src_meta.get("feature_mean") or np.zeros(n_feat), dtype=np.float32)
        std = np.maximum(np.asarray(src_meta.get("feature_std") or np.ones(n_feat), dtype=np.float32), 1e-3)
        rng = np.random.default_rng(7)
        samples = np.ascontiguousarray(mean + rng.standard_normal((256, n_feat)) * std, dtype=np.float32)
    else:
        samples = np.ascontiguousarray(calib_samples, dtype=np.float32)

    target = Path(out_int8_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = target.with_name(f".{target.name}.{os.getpid()}.tmp.onnx")

    class _ArrayCalibReader(CalibrationDataReader):
        def __init__(self, input_name: str, data: np.ndarray) -> None:
            self.input_name = input_name
            self.data = data
            self._done = False

        def get_next(self) -> dict[str, np.ndarray] | None:
            if self._done:
                return None
            self._done = True
            return {self.input_name: self.data}

    try:
        if str(method).lower() == "dynamic":
            quantize_dynamic(str(src), str(tmp_out), weight_type=QuantType.QInt8)
            quant_label = "dynamic_int8"
        else:
            with tempfile.TemporaryDirectory() as td:
                pre_path = Path(td) / "preprocessed.onnx"
                quant_pre_process(str(src), str(pre_path))
                try:
                    quantize_static(
                        str(pre_path),
                        str(tmp_out),
                        _ArrayCalibReader(fp32_runner.input_name, samples),
                        quant_format=QuantFormat.QDQ,
                        weight_type=QuantType.QInt8,
                        activation_type=QuantType.QUInt8,
                    )
                    quant_label = "qdq_int8"
                except Exception:  # noqa: BLE001
                    quantize_dynamic(str(src), str(tmp_out), weight_type=QuantType.QInt8)
                    quant_label = "dynamic_int8"
        os.replace(tmp_out, target)
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)

    int8_runner = OrtRiskRunner(
        target,
        feature_cols=fp32_runner.feature_cols,
        iso=fp32_runner.iso,
        neg_keep_rate=fp32_runner.neg_keep_rate,
        output_kind=fp32_runner.output_kind,
        prefer_gpu=False,
    )
    ref_probs = fp32_runner.predict_proba(samples)
    q_probs = int8_runner.predict_proba(samples)
    max_abs_diff = float(np.max(np.abs(ref_probs - q_probs))) if len(samples) else 0.0
    mae_prob = float(np.mean(np.abs(ref_probs - q_probs))) if len(samples) else 0.0
    mae_risk_100 = mae_prob * 100.0

    artifact_sha = _sha256_file(target)
    sidecar = {
        "format": "onnx_int8",
        "precision": "int8",
        "quant_method": quant_label,
        "opset": int(src_meta.get("opset") or 17),
        "backend": "onnx_mlp",
        "output_kind": fp32_runner.output_kind,
        "license": "AGPL-3.0",
        "usage_scope": resolved_scope,
        "artifact_sha256": artifact_sha,
        "source_model_sha256": source_sha,
        "fp32_onnx_sha256": fp32_sha,
        "parity_max_abs_diff": round(max_abs_diff, 8),
        "parity_prob_mae": round(mae_prob, 8),
        "parity_risk_mae": round(mae_risk_100, 6),
        "feature_cols": fp32_runner.feature_cols,
        "in_features": n_feat,
        "neg_keep_rate": fp32_runner.neg_keep_rate,
        "iso": fp32_runner.iso,
        "metrics": dict(src_meta.get("metrics") or {}),
    }
    sidecar_path = _atomic_write_json(_sidecar_path_for(target), sidecar)

    reg_entry = None
    if register:
        reg_entry = registry.register_model(
            target,
            model_type="risk",
            provenance="onnx_int8",
            expected_sha256=artifact_sha,
            run_smoke=True,
        )

    return {
        "artifact_path": target,
        "sidecar_path": sidecar_path,
        "artifact_sha256": artifact_sha,
        "source_model_sha256": source_sha,
        "parity_max_abs_diff": max_abs_diff,
        "parity_prob_mae": mae_prob,
        "parity_risk_mae": mae_risk_100,
        "sidecar": sidecar,
        "registry_entry": reg_entry,
    }


def export_risk_bundle(
    pt_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    opset: int = 17,
    expected_sha256: str | None = None,
    usage_scope: str | None = None,
    register: bool = False,
) -> dict[str, Any]:
    """Export a `.pt` risk model to `<dir>/mlp_gpu.onnx` (FP32) and `<dir>/mlp_cpu_int8.onnx` (INT8)."""
    src = Path(pt_path)
    dest_dir = Path(out_dir) if out_dir is not None else src.parent
    fp32_name = f"{src.stem}.onnx" if src.stem != "mlp_gpu" else "mlp_gpu.onnx"
    fp32_res = export_risk_mlp_onnx(
        src,
        dest_dir / fp32_name,
        opset=opset,
        expected_sha256=expected_sha256,
        usage_scope=usage_scope,
        register=register,
    )
    int8_res: dict[str, Any] | None = None
    if importlib.util.find_spec("onnx") is not None:
        int8_res = quantize_risk_onnx_int8(
            fp32_res["artifact_path"],
            dest_dir / "mlp_cpu_int8.onnx",
            usage_scope=usage_scope,
            register=register,
        )
    return {"fp32": fp32_res, "int8": int8_res}


def quantize_detector_onnx_int8(
    fp32_onnx_path: str | Path,
    out_int8_path: str | Path,
    *,
    imgsz: int = 640,
    calib_images: list[np.ndarray] | None = None,
    usage_scope: str | None = None,
    register: bool = False,
) -> dict[str, Any]:
    """Quantize an exported detector `.onnx` to INT8 (QDQ static with fallback to dynamic INT8)."""
    _ensure_onnx_available()
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    src = Path(fp32_onnx_path)
    if not src.is_file():
        raise FileNotFoundError(f"Detector ONNX model not found: {src}")
    src_meta = _read_sidecar_for(src)
    fp32_sha = _sha256_file(src)
    source_sha = str(src_meta.get("source_model_sha256") or fp32_sha)
    resolved_scope = str(usage_scope or src_meta.get("usage_scope") or DEFAULT_USAGE_SCOPE)

    sess = create_ort_session(src, prefer_gpu=False)
    inp = sess.get_inputs()[0]
    in_name = str(inp.name)
    in_shape = list(inp.shape)
    h = int(in_shape[2]) if len(in_shape) == 4 and isinstance(in_shape[2], int) else int(imgsz)
    w = int(in_shape[3]) if len(in_shape) == 4 and isinstance(in_shape[3], int) else int(imgsz)
    out_name = str(sess.get_outputs()[0].name)

    rng = np.random.default_rng(11)
    if calib_images:
        tensors = [np.asarray(im, dtype=np.float32) for im in calib_images[:8]]
    else:
        tensors = [rng.uniform(0.0, 1.0, size=(1, 3, h, w)).astype(np.float32) for _ in range(4)]

    class _DetCalibReader(CalibrationDataReader):
        def __init__(self, key: str, items: list[np.ndarray]) -> None:
            self.key = key
            self._iter = iter(items)

        def get_next(self) -> dict[str, np.ndarray] | None:
            try:
                return {self.key: next(self._iter)}
            except StopIteration:
                return None

    target = Path(out_int8_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = target.with_name(f".{target.name}.{os.getpid()}.tmp.onnx")

    try:
        try:
            quantize_static(
                str(src),
                str(tmp_out),
                _DetCalibReader(in_name, tensors),
                quant_format=QuantFormat.QDQ,
                weight_type=QuantType.QInt8,
                activation_type=QuantType.QUInt8,
                op_types_to_quantize=["Conv", "MatMul"],
            )
            quant_label = "qdq_int8"
        except Exception:  # noqa: BLE001
            quantize_dynamic(str(src), str(tmp_out), weight_type=QuantType.QInt8)
            quant_label = "dynamic_int8"
        os.replace(tmp_out, target)
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)

    probe = tensors[0]
    ref_out = np.asarray(sess.run([out_name], {in_name: probe})[0], dtype=np.float32)
    q_sess = create_ort_session(target, prefer_gpu=False)
    q_out = np.asarray(q_sess.run([q_sess.get_outputs()[0].name], {in_name: probe})[0], dtype=np.float32)
    max_diff = float(np.max(np.abs(ref_out - q_out))) if ref_out.shape == q_out.shape else float("nan")

    artifact_sha = _sha256_file(target)
    sidecar = {
        "format": "onnx_int8",
        "precision": "int8",
        "quant_method": quant_label,
        "opset": int(src_meta.get("opset") or 17),
        "backend": "onnx",
        "license": "AGPL-3.0",
        "usage_scope": resolved_scope,
        "artifact_sha256": artifact_sha,
        "source_model_sha256": source_sha,
        "fp32_onnx_sha256": fp32_sha,
        "parity_max_abs_diff": None if not np.isfinite(max_diff) else round(max_diff, 6),
        "imgsz": [h, w],
    }
    sidecar_path = _atomic_write_json(_sidecar_path_for(target), sidecar)

    reg_entry = None
    if register:
        reg_entry = registry.register_model(
            target,
            model_type="detector",
            provenance="onnx_int8",
            expected_sha256=artifact_sha,
            run_smoke=True,
        )

    return {
        "artifact_path": target,
        "sidecar_path": sidecar_path,
        "artifact_sha256": artifact_sha,
        "source_model_sha256": source_sha,
        "parity_max_abs_diff": sidecar["parity_max_abs_diff"],
        "sidecar": sidecar,
        "registry_entry": reg_entry,
    }


def _measure_detector_onnx_parity(pt_path: Path, onnx_path: Path, imgsz: int) -> float | None:
    """Measure max absolute output difference between PyTorch detector and exported FP32 ONNX."""
    if not pt_path.is_file() or not onnx_path.is_file():
        return None
    try:
        from ultralytics import YOLO

        sess = create_ort_session(onnx_path, prefer_gpu=False)
        inp = sess.get_inputs()[0]
        in_name = str(inp.name)
        in_shape = list(inp.shape)
        h = int(in_shape[2]) if len(in_shape) == 4 and isinstance(in_shape[2], int) else int(imgsz)
        w = int(in_shape[3]) if len(in_shape) == 4 and isinstance(in_shape[3], int) else int(imgsz)
        out_name = str(sess.get_outputs()[0].name)

        probe_np = np.random.default_rng(17).uniform(0.0, 1.0, size=(1, 3, h, w)).astype(np.float32)
        ort_out = np.asarray(sess.run([out_name], {in_name: probe_np})[0], dtype=np.float32)

        yolo = YOLO(str(pt_path))
        pt_model = getattr(yolo, "model", None)
        if not isinstance(pt_model, torch.nn.Module):
            return None
        pt_model = pt_model.to("cpu").eval()
        with torch.no_grad():
            raw = pt_model(torch.from_numpy(probe_np))
        ref_tensor = raw[0] if isinstance(raw, (tuple, list)) else raw
        if not isinstance(ref_tensor, torch.Tensor):
            return None
        ref_out = ref_tensor.detach().cpu().numpy().astype(np.float32)
        if ref_out.shape != ort_out.shape:
            return None
        diff = float(np.max(np.abs(ref_out - ort_out)))
        return round(diff, 6) if np.isfinite(diff) else None
    except Exception:  # noqa: BLE001
        return None


def export_detector_artifacts(
    weights_path: str | Path,
    *,
    fmt: str = "onnx",
    imgsz: int = 640,
    half: bool = False,
    dynamic: bool = True,
    quantize_int8: bool = False,
    device: str | int | None = None,
    sha256: str | None = None,
    usage_scope: str | None = None,
    register: bool = False,
) -> dict[str, Any]:
    """Delegate detector export to `scripts/export_detector.py`, write sidecars, and optionally quantize INT8."""
    import sys

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.export_detector import export_model

    pt_path = Path(weights_path)
    src_meta = _read_json_if_exists(pt_path.with_suffix(".json")) if pt_path.is_file() else {}
    source_sha = _sha256_file(pt_path) if pt_path.is_file() else ""
    resolved_scope = str(usage_scope or src_meta.get("usage_scope") or DEFAULT_USAGE_SCOPE)
    has_onnxslim = importlib.util.find_spec("onnxslim") is not None

    exported_path = export_model(
        str(weights_path),
        fmt=fmt,
        imgsz=int(imgsz),
        half=bool(half),
        dynamic=bool(dynamic),
        simplify=bool(fmt == "onnx" and has_onnxslim),
        device=device,
        sha256=sha256,
    )
    artifact_sha = _sha256_file(exported_path)
    precision = "fp16" if half else "fp32"
    fmt_label = "tensorrt_engine" if fmt == "engine" else f"{fmt}_{precision}"
    parity_diff = (
        _measure_detector_onnx_parity(pt_path, exported_path, int(imgsz))
        if (fmt == "onnx" and not half)
        else None
    )
    sidecar = {
        "format": fmt_label,
        "precision": precision,
        "opset": 17 if fmt == "onnx" else None,
        "backend": fmt,
        "license": "AGPL-3.0",
        "usage_scope": resolved_scope,
        "artifact_sha256": artifact_sha,
        "source_model_sha256": source_sha,
        "parity_max_abs_diff": parity_diff,
        "imgsz": int(imgsz),
        "dynamic": bool(dynamic),
    }
    sidecar_path = _atomic_write_json(_sidecar_path_for(exported_path), sidecar)

    reg_entry = None
    if register and exported_path.suffix.lower() in (".onnx", ".engine"):
        reg_entry = registry.register_model(
            exported_path,
            model_type="detector",
            provenance=fmt_label,
            expected_sha256=artifact_sha,
            run_smoke=True,
        )

    out: dict[str, Any] = {
        "artifact_path": exported_path,
        "sidecar_path": sidecar_path,
        "artifact_sha256": artifact_sha,
        "source_model_sha256": source_sha,
        "sidecar": sidecar,
        "registry_entry": reg_entry,
        "int8": None,
    }
    if quantize_int8 and fmt == "onnx" and importlib.util.find_spec("onnx") is not None:
        int8_path = exported_path.with_name(f"{exported_path.stem}_int8.onnx")
        out["int8"] = quantize_detector_onnx_int8(
            exported_path,
            int8_path,
            imgsz=int(imgsz),
            usage_scope=resolved_scope,
            register=register,
        )
    return out
