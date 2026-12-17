"""CLI: Benchmark PyTorch CPU vs ONNX Runtime FP32 vs ONNX INT8 latency, FPS, and peak RSS."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Benchmark CPU PyTorch vs ONNX FP32/INT8 runtime latency, FPS & RSS")
    ap.add_argument(
        "--out",
        default="outputs/benchmarks/runtime_cpu_vs_onnx.json",
        help="Output JSON report path (default: outputs/benchmarks/runtime_cpu_vs_onnx.json)",
    )
    ap.add_argument("--frames", type=int, default=20, help="Measured frames per detector tier (default: 20)")
    ap.add_argument("--warmup", type=int, default=3, help="Warmup frames per tier (default: 3)")
    ap.add_argument("--imgsz", type=int, default=640, help="Detector input size (default: 640)")
    ap.add_argument("--threads", type=int, default=None, help="ORT intra_op_num_threads override")
    ap.add_argument("--risk-model", default="models/risk/mlp_gpu.pt", help="PyTorch risk model path")
    ap.add_argument("--detector-weights", default="models/detector/yolo26n.pt", help="PyTorch detector path")
    ap.add_argument(
        "--export-missing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically export missing ONNX FP32/INT8 artifacts before benchmarking (default: true)",
    )
    ap.add_argument("--skip-detector", action="store_true", help="Benchmark risk models only")
    ap.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    return ap.parse_args(argv)


def _resolve_repo_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (ROOT / p)


def _latency_stats(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(arr.mean()), 3),
    }


def _current_rss_mb(proc: psutil.Process) -> float:
    return round(float(proc.memory_info().rss) / (1024 * 1024), 2)


def _synthetic_frames(count: int, height: int = 480, width: int = 640) -> list[np.ndarray]:
    rng = np.random.default_rng(123)
    frames: list[np.ndarray] = []
    for idx in range(count):
        img = np.full((height, width, 3), 85, dtype=np.uint8)
        # Road polygon + moving vehicle rectangles
        x_off = (idx * 17) % max(1, width - 140)
        img[int(height * 0.52) :, :, :] = 60
        img[220:300, x_off : x_off + 90, :] = (40, 120, 210)
        img[240:310, max(0, width - x_off - 80) : max(1, width - x_off), :] = (190, 190, 200)
        noise = rng.integers(0, 12, size=img.shape, dtype=np.uint8)
        frames.append(np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    return frames


def _synthetic_risk_df(feature_cols: list[str], n_rows: int = 16) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    data = {col: rng.uniform(0.0, 5.0, size=n_rows).astype(np.float32) for col in feature_cols}
    if "distance" in data:
        data["distance"] = rng.uniform(3.0, 30.0, size=n_rows).astype(np.float32)
    if "ttc_capped" in data:
        data["ttc_capped"] = rng.uniform(0.5, 8.0, size=n_rows).astype(np.float32)
    if "closing_speed" in data:
        data["closing_speed"] = rng.uniform(0.0, 14.0, size=n_rows).astype(np.float32)
    return pd.DataFrame(data)


def benchmark_risk_tier(
    name: str,
    fn,
    df: pd.DataFrame,
    *,
    warmup_iters: int = 15,
    iters: int = 200,
    proc: psutil.Process,
) -> dict[str, Any]:
    t_w0 = time.perf_counter()
    for _ in range(max(1, warmup_iters)):
        fn(df)
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0

    lat_ms: list[float] = []
    peak_rss = _current_rss_mb(proc)
    for _ in range(max(1, iters)):
        t0 = time.perf_counter()
        fn(df)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_rss = max(peak_rss, _current_rss_mb(proc))

    stats = _latency_stats(lat_ms)
    mean_ms = max(stats["mean_ms"], 1e-6)
    return {
        "tier": name,
        "batch_rows": len(df),
        "iterations": iters,
        "warmup_ms": round(warmup_ms, 2),
        **stats,
        "batches_per_sec": round(1000.0 / mean_ms, 2),
        "peak_rss_mb": round(peak_rss, 2),
    }


def benchmark_e2e_tier(
    name: str,
    detect_fn,
    risk_fn,
    frames: list[np.ndarray],
    risk_df: pd.DataFrame,
    *,
    warmup: int = 3,
    proc: psutil.Process,
) -> dict[str, Any]:
    t_w0 = time.perf_counter()
    for i in range(max(1, warmup)):
        detect_fn(frames[i % len(frames)])
        risk_fn(risk_df)
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0

    detect_ms: list[float] = []
    risk_ms: list[float] = []
    total_ms: list[float] = []
    peak_rss = _current_rss_mb(proc)

    t_all0 = time.perf_counter()
    for frame in frames:
        t0 = time.perf_counter()
        detect_fn(frame)
        t1 = time.perf_counter()
        risk_fn(risk_df)
        t2 = time.perf_counter()

        d_ms = (t1 - t0) * 1000.0
        r_ms = (t2 - t1) * 1000.0
        detect_ms.append(d_ms)
        risk_ms.append(r_ms)
        total_ms.append(d_ms + r_ms)
        peak_rss = max(peak_rss, _current_rss_mb(proc))
    wall_s = max(time.perf_counter() - t_all0, 1e-6)

    det_stats = _latency_stats(detect_ms)
    rsk_stats = _latency_stats(risk_ms)
    tot_stats = _latency_stats(total_ms)
    return {
        "tier": name,
        "frames": len(frames),
        "warmup_ms": round(warmup_ms, 2),
        "detect_ms": det_stats,
        "risk_ms": rsk_stats,
        "total_ms": tot_stats,
        "p50_ms": tot_stats["p50_ms"],
        "p95_ms": tot_stats["p95_ms"],
        "p99_ms": tot_stats["p99_ms"],
        "fps": round(len(frames) / wall_s, 2),
        "peak_rss_mb": round(peak_rss, 2),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import importlib.util

    from traffic_conflict.compute.exporter import (
        export_detector_artifacts,
        export_risk_bundle,
        export_risk_mlp_onnx,
    )
    from traffic_conflict.compute.ort_runtime import (
        OrtDetectorRunner,
        OrtRiskRunner,
        default_intra_op_threads,
    )
    from traffic_conflict.risk.features import EXTENDED_FEATURES
    from traffic_conflict.risk.scorer import MLScorer

    proc = psutil.Process(os.getpid())
    threads = args.threads if args.threads is not None else default_intra_op_threads()
    has_onnx = importlib.util.find_spec("onnx") is not None

    risk_pt = _resolve_repo_path(args.risk_model)
    risk_fp32_onnx = risk_pt.with_name("mlp_gpu.onnx" if risk_pt.stem == "mlp_gpu" else f"{risk_pt.stem}.onnx")
    risk_int8_onnx = risk_pt.with_name("mlp_cpu_int8.onnx")

    if args.export_missing and risk_pt.is_file() and (
        not risk_fp32_onnx.is_file() or (has_onnx and not risk_int8_onnx.is_file())
    ):
        if has_onnx:
            export_risk_bundle(risk_pt, out_dir=risk_pt.parent)
        elif not risk_fp32_onnx.is_file():
            export_risk_mlp_onnx(risk_pt, risk_fp32_onnx)

    det_pt = _resolve_repo_path(args.detector_weights)
    det_fp32_onnx = det_pt.with_suffix(".onnx")
    det_int8_onnx = det_pt.with_name(f"{det_pt.stem}_int8.onnx")

    if not args.skip_detector and args.export_missing and det_pt.is_file() and (
        not det_fp32_onnx.is_file() or (has_onnx and not det_int8_onnx.is_file())
    ):
        export_detector_artifacts(
            det_pt,
            fmt="onnx",
            imgsz=int(args.imgsz),
            half=False,
            dynamic=True,
            quantize_int8=has_onnx,
            device="cpu",
        )

    risk_results: dict[str, Any] = {}
    pt_scorer = None
    ort_risk_fp32 = None
    ort_risk_int8 = None
    feature_cols = list(EXTENDED_FEATURES)

    if risk_pt.is_file():
        pt_scorer = MLScorer.load(risk_pt)
        feature_cols = list(pt_scorer.feature_cols or EXTENDED_FEATURES)
    risk_df = _synthetic_risk_df(feature_cols, n_rows=16)

    if pt_scorer is not None:
        risk_results["pytorch_cpu"] = benchmark_risk_tier("pytorch_cpu", pt_scorer.score, risk_df, proc=proc)
    if risk_fp32_onnx.is_file():
        ort_risk_fp32 = OrtRiskRunner(risk_fp32_onnx, prefer_gpu=False, intra_op_num_threads=threads)
        risk_results["onnx_fp32_cpu"] = benchmark_risk_tier("onnx_fp32_cpu", ort_risk_fp32.score, risk_df, proc=proc)
    if risk_int8_onnx.is_file():
        ort_risk_int8 = OrtRiskRunner(risk_int8_onnx, prefer_gpu=False, intra_op_num_threads=threads)
        risk_results["onnx_int8_cpu"] = benchmark_risk_tier("onnx_int8_cpu", ort_risk_int8.score, risk_df, proc=proc)

    e2e_results: dict[str, Any] = {}
    if not args.skip_detector:
        frames = _synthetic_frames(max(1, int(args.frames)))
        noop_risk = lambda df: np.zeros(len(df), dtype=float)

        if det_pt.is_file():
            from ultralytics import YOLO

            from traffic_conflict.models.trust import verify_weights

            verify_weights(det_pt)
            yolo_pt = YOLO(str(det_pt))
            e2e_results["pytorch_cpu"] = benchmark_e2e_tier(
                "pytorch_cpu",
                lambda f: yolo_pt.predict(f, imgsz=int(args.imgsz), device="cpu", verbose=False),
                pt_scorer.score if pt_scorer is not None else noop_risk,
                frames,
                risk_df,
                warmup=int(args.warmup),
                proc=proc,
            )

        if det_fp32_onnx.is_file():
            ort_det_fp32 = OrtDetectorRunner(
                det_fp32_onnx,
                prefer_gpu=False,
                intra_op_num_threads=threads,
                default_imgsz=int(args.imgsz),
            )
            e2e_results["onnx_fp32_cpu"] = benchmark_e2e_tier(
                "onnx_fp32_cpu",
                lambda f: ort_det_fp32.detect(f, imgsz=int(args.imgsz)),
                ort_risk_fp32.score if ort_risk_fp32 is not None else noop_risk,
                frames,
                risk_df,
                warmup=int(args.warmup),
                proc=proc,
            )

        if det_int8_onnx.is_file():
            ort_det_int8 = OrtDetectorRunner(
                det_int8_onnx,
                prefer_gpu=False,
                intra_op_num_threads=threads,
                default_imgsz=int(args.imgsz),
            )
            e2e_results["onnx_int8_cpu"] = benchmark_e2e_tier(
                "onnx_int8_cpu",
                lambda f: ort_det_int8.detect(f, imgsz=int(args.imgsz)),
                ort_risk_int8.score if ort_risk_int8 is not None else (ort_risk_fp32.score if ort_risk_fp32 is not None else noop_risk),
                frames,
                risk_df,
                warmup=int(args.warmup),
                proc=proc,
            )

    peak_rss_mb = max(
        [_current_rss_mb(proc)]
        + [float(v.get("peak_rss_mb", 0.0)) for v in risk_results.values()]
        + [float(v.get("peak_rss_mb", 0.0)) for v in e2e_results.values()]
    )

    report = {
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor() or platform.machine(),
            "cpu_logical": os.cpu_count(),
            "ort_intra_op_num_threads": threads,
            "imgsz": int(args.imgsz),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "risk_benchmarks": risk_results,
        "e2e_benchmarks": e2e_results,
        "peak_rss_mb": round(peak_rss_mb, 2),
        "rss_under_1500mb_budget": bool(peak_rss_mb < 1500.0),
    }

    out_path = _resolve_repo_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"[Benchmark] Wrote {out_path} | peak_rss_mb={report['peak_rss_mb']} (<1500MB={report['rss_under_1500mb_budget']})")
        for tier, row in e2e_results.items():
            print(
                f"  e2e[{tier}]: fps={row['fps']} | p50={row['p50_ms']}ms | p95={row['p95_ms']}ms | "
                f"detect_mean={row['detect_ms']['mean_ms']}ms | risk_mean={row['risk_ms']['mean_ms']}ms | rss={row['peak_rss_mb']}MB"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
