"""CLI: Export YOLO26 detector weights (yolo26n.pt / yolo26s.pt) to ONNX, OpenVINO, or TensorRT.

Usage:
  python scripts/export_detector.py --weights models/detector/yolo26n.pt --format onnx --dynamic
  python scripts/export_detector.py --weights models/detector/yolo26s.pt --format openvino --half
  python scripts/export_detector.py --all --format onnx --half --dynamic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.models.trust import read_verified, verify_weights
from traffic_conflict.tracking.tracker import get_device_spec, resolve_weights


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export YOLO detector weights for accelerated inference")
    ap.add_argument(
        "--weights",
        default="models/detector/yolo26n.pt",
        help="Path or filename of .pt detector weights (default: models/detector/yolo26n.pt)",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="Export all standard detector weights present in models/detector/ (traffic_sota.pt, yolo26n.pt, yolo26s.pt)",
    )
    ap.add_argument(
        "--format",
        choices=["onnx", "openvino", "engine"],
        default="onnx",
        help="Target export backend (default: onnx)",
    )
    ap.add_argument("--imgsz", type=int, default=640, help="Input image size (default: 640)")
    ap.add_argument("--half", action="store_true", help="Enable FP16 half-precision export")
    ap.add_argument("--dynamic", action="store_true", help="Enable dynamic batch/spatial axes")
    ap.add_argument("--simplify", action="store_true", help="Simplify ONNX graph via onnxslim/onnxsim")
    ap.add_argument("--device", default=None, help="Device override (e.g. '0' or 'cpu'); auto-detected by default")
    ap.add_argument("--sha256", default=None, help="Hash of an unregistered weights file you trust")
    return ap.parse_args(argv)


def export_model(
    weights_path: str,
    fmt: str = "onnx",
    imgsz: int = 640,
    half: bool = False,
    dynamic: bool = False,
    simplify: bool = False,
    device: str | int | None = None,
    sha256: str | None = None,
) -> Path:
    """Export a single YOLO .pt model using Ultralytics and return the exported artifact path."""
    from ultralytics import YOLO

    resolved = resolve_weights(weights_path, prefer_exported=False)
    pt_path = Path(resolved)
    if not pt_path.exists():
        raise FileNotFoundError(f"Detector weights not found: {resolved}")

    if device is None:
        dev_spec = get_device_spec(str(pt_path))
        device = dev_spec["device"]
        if fmt == "onnx" and half and device == "cpu":
            print("[Warning] ONNX FP16 (--half) requires CUDA; falling back to FP32 on CPU.", file=sys.stderr)
            half = False

    if sha256:
        read_verified(pt_path, sha256.lower())
    else:
        verify_weights(pt_path)
    model = YOLO(str(pt_path))
    export_kwargs = {
        "format": fmt,
        "imgsz": int(imgsz),
        "half": bool(half),
        "dynamic": bool(dynamic),
        "device": device,
    }
    if fmt == "onnx":
        export_kwargs["simplify"] = bool(simplify)

    exported = model.export(**export_kwargs)
    return Path(str(exported))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.dynamic:
        print(f"Note: a static export always runs at {args.imgsz}px, whatever size a profile asks for. "
              "Use --dynamic to keep profile sizes.")
    det_dir = ROOT / "models" / "detector"
    if args.all:
        candidates = (
            "traffic_sota.pt",
            "yolo26n.pt",
            "yolo26s.pt",
            "yolo26m.pt",
            "yolo26l.pt",
        )
        targets = [str(det_dir / name) for name in candidates if (det_dir / name).is_file()]
        if not targets:
            print(f"No standard yolo26*/traffic_sota.pt weights found in {det_dir}", file=sys.stderr)
            return 1
    else:
        targets = [args.weights]

    for target in targets:
        try:
            out_path = export_model(
                target,
                fmt=args.format,
                imgsz=args.imgsz,
                half=args.half,
                dynamic=args.dynamic,
                simplify=args.simplify,
                device=args.device,
                sha256=args.sha256,
            )
            print(f"[Exported] {target} -> {out_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"[Export failed] {target} ({args.format}): {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
