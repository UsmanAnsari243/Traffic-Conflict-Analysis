"""CLI: Export lightweight/quantized ONNX (FP32/FP16/INT8) & optional TensorRT artifacts for CPU & GPU tiers.

Usage:
  python scripts/export_artifacts.py --risk-model models/risk/mlp_gpu.pt --detector-weights models/detector/yolo26n.pt
  python scripts/export_artifacts.py --risk-model models/risk/mlp_gpu.pt --skip-detector
  python scripts/export_artifacts.py --detector-weights models/detector/yolo26n.pt --detector-format onnx --quantize-int8
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Export ONNX FP32/FP16/INT8 and TensorRT runtime artifacts with parity sidecars"
    )
    ap.add_argument(
        "--risk-model",
        default="models/risk/mlp_gpu.pt",
        help="Path to PyTorch risk model (.pt) to export (default: models/risk/mlp_gpu.pt)",
    )
    ap.add_argument(
        "--risk-out-dir",
        default=None,
        help="Output directory for risk ONNX artifacts (default: parent of --risk-model)",
    )
    ap.add_argument(
        "--skip-risk",
        action="store_true",
        help="Skip exporting the risk model",
    )
    ap.add_argument(
        "--detector-weights",
        default="models/detector/yolo26n.pt",
        help="Path to YOLO detector weights (.pt) to export (default: models/detector/yolo26n.pt)",
    )
    ap.add_argument(
        "--skip-detector",
        action="store_true",
        help="Skip exporting the detector weights",
    )
    ap.add_argument(
        "--detector-format",
        choices=["onnx", "engine"],
        default="onnx",
        help="Detector export format passed to export_detector.py (default: onnx)",
    )
    ap.add_argument("--imgsz", type=int, default=640, help="Detector export image size (default: 640)")
    ap.add_argument("--half", action="store_true", help="Enable FP16 export when supported")
    ap.add_argument(
        "--no-dynamic",
        action="store_true",
        help="Disable dynamic batch/spatial axes on detector ONNX export",
    )
    ap.add_argument(
        "--quantize-int8",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Quantize exported ONNX artifacts to INT8 when `onnx` is installed (default: true)",
    )
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset version for risk export (default: 17)")
    ap.add_argument("--usage-scope", default=None, help="Override usage_scope metadata field")
    ap.add_argument("--sha256", default=None, help="Expected SHA-256 of input model when unregistered")
    ap.add_argument("--register", action="store_true", help="Register exported artifacts in models/registry")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    return ap.parse_args(argv)


def _resolve_repo_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (ROOT / p)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from traffic_conflict.compute.exporter import (
        export_detector_artifacts,
        export_risk_bundle,
        export_risk_mlp_onnx,
    )

    summary: dict[str, Any] = {"risk": None, "detector": None}
    has_onnx = importlib.util.find_spec("onnx") is not None

    if not args.skip_risk:
        risk_path = _resolve_repo_path(args.risk_model)
        if not risk_path.is_file():
            print(f"[Error] Risk model not found: {risk_path}", file=sys.stderr)
            return 1
        out_dir = _resolve_repo_path(args.risk_out_dir) if args.risk_out_dir else risk_path.parent
        if args.quantize_int8 and has_onnx:
            res = export_risk_bundle(
                risk_path,
                out_dir=out_dir,
                opset=int(args.opset),
                expected_sha256=args.sha256,
                usage_scope=args.usage_scope,
                register=bool(args.register),
            )
            summary["risk"] = {
                "fp32_path": str(res["fp32"]["artifact_path"]),
                "fp32_parity_max_abs_diff": res["fp32"]["parity_max_abs_diff"],
                "int8_path": str(res["int8"]["artifact_path"]) if res["int8"] else None,
                "int8_prob_mae": res["int8"]["parity_prob_mae"] if res["int8"] else None,
            }
        else:
            if args.quantize_int8 and not has_onnx:
                print("[Warning] `onnx` package not installed; exporting FP32 ONNX only.", file=sys.stderr)
            fp32_name = f"{risk_path.stem}.onnx" if risk_path.stem != "mlp_gpu" else "mlp_gpu.onnx"
            fp32_res = export_risk_mlp_onnx(
                risk_path,
                out_dir / fp32_name,
                opset=int(args.opset),
                expected_sha256=args.sha256,
                usage_scope=args.usage_scope,
                register=bool(args.register),
            )
            summary["risk"] = {
                "fp32_path": str(fp32_res["artifact_path"]),
                "fp32_parity_max_abs_diff": fp32_res["parity_max_abs_diff"],
                "int8_path": None,
                "int8_prob_mae": None,
            }

    if not args.skip_detector:
        det_path = _resolve_repo_path(args.detector_weights)
        if not det_path.is_file():
            print(f"[Error] Detector weights not found: {det_path}", file=sys.stderr)
            return 1
        do_int8 = bool(args.quantize_int8 and has_onnx and args.detector_format == "onnx")
        det_res = export_detector_artifacts(
            det_path,
            fmt=args.detector_format,
            imgsz=int(args.imgsz),
            half=bool(args.half),
            dynamic=not bool(args.no_dynamic),
            quantize_int8=do_int8,
            sha256=args.sha256,
            usage_scope=args.usage_scope,
            register=bool(args.register),
        )
        summary["detector"] = {
            "artifact_path": str(det_res["artifact_path"]),
            "format": det_res["sidecar"]["format"],
            "int8_path": str(det_res["int8"]["artifact_path"]) if det_res.get("int8") else None,
        }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        if summary["risk"]:
            print(
                f"[Risk ONNX] fp32={summary['risk']['fp32_path']} "
                f"(max_diff={summary['risk']['fp32_parity_max_abs_diff']:.2e}), "
                f"int8={summary['risk']['int8_path']}"
            )
        if summary["detector"]:
            print(
                f"[Detector Export] artifact={summary['detector']['artifact_path']} "
                f"({summary['detector']['format']}), int8={summary['detector']['int8_path']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
