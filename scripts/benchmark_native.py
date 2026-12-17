"""Reproducible before-vs-after benchmarks for pure-Python, pandas, and Tier-1 (NumPy/Polars) kernels.

Usage:
    python scripts/benchmark_native.py [--n-vec 50000] [--repeats 3] [--json-out outputs/benchmarks/native_bench.json]
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.compute.polars_accel import (
    accel_capabilities,
    cache_feature_corpus,
    ensure_extended_features_polars,
    scan_and_filter_corpus,
    summarize_scenes_corpus,
)
from traffic_conflict.metrics.fast_ops import (
    NATIVE_AVAILABLE,
    collision_probability_2d_vec,
    drac_2d_vec,
    future_min_ttc_arrays,
    mttc_2d_vec,
    psd_2d_vec,
    ref_collision_probability_2d,
    ref_drac_2d,
    ref_future_min_ttc,
    ref_mttc_2d,
    ref_psd_2d,
    ref_ttc_2d,
    ref_ttc_obb_2d,
    ttc_2d_vec,
    ttc_obb_2d_vec,
)
from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.risk.features import (
    EXTENDED_FEATURES,
    add_features,
    add_future_label,
)


def _time_fn(fn: Callable[[], Any], *, repeats: int = 3, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return float(statistics.median(samples))


def _make_traj(n_scenes: int = 4, n_frames: int = 120, n_vehicles: int = 25, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    classes = np.array(["car", "car", "truck", "person", "bicycle", "motorcycle"])
    t_grid = np.arange(n_frames, dtype=np.float64) * 0.1
    parts: list[pd.DataFrame] = []
    for s_idx in range(n_scenes):
        sid = f"bench_scene_{s_idx}"
        for vid in range(1, n_vehicles + 1):
            x0 = rng.uniform(-30.0, 30.0)
            y0 = rng.uniform(-10.0, 10.0)
            vx0 = rng.uniform(-12.0, 12.0)
            vy0 = rng.uniform(-2.5, 2.5)
            ax = rng.normal(0.0, 0.35)
            vx = vx0 + ax * t_grid
            vy = np.full(n_frames, vy0)
            parts.append(
                pd.DataFrame(
                    {
                        "scene_id": sid,
                        "source": "benchmark",
                        "frame": np.arange(n_frames, dtype=np.int64),
                        "t": t_grid,
                        "track_id": vid,
                        "cls": str(classes[vid % len(classes)]),
                        "x": x0 + vx0 * t_grid + 0.5 * ax * (t_grid**2),
                        "y": y0 + vy0 * t_grid,
                        "vx": vx,
                        "vy": vy,
                        "speed": np.hypot(vx, vy),
                        "accel": np.full(n_frames, ax),
                        "heading": np.arctan2(vy, vx),
                        "pos_sigma_m": np.full(n_frames, 0.3),
                        "vel_sigma_mps": np.full(n_frames, 0.2),
                        "pos_confidence": np.full(n_frames, 0.92),
                        "near_horizon": np.zeros(n_frames, dtype=bool),
                        "parked": np.zeros(n_frames, dtype=bool),
                        "measurement_validity": "valid",
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


def _legacy_pandas_corpus_scan(paths: list[Path], scene_ids: list[str], min_cs: float) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for p in paths:
        df = pd.read_parquet(p)
        df = df[df["scene_id"].isin(scene_ids) & (df["closing_speed"] >= min_cs)]
        if not df.empty:
            parts.append(df[["scene_id", "pair_id", "t", "ttc", "distance", "closing_speed"]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _legacy_pandas_corpus_summarize(paths: list[Path]) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    rows = []
    for sid, grp in df.groupby("scene_id", sort=True):
        rows.append(
            {
                "scene_id": sid,
                "row_count": len(grp),
                "frame_count": grp["frame"].nunique(),
                "positive_count": int(grp["label"].sum()),
                "min_ttc": float(grp["ttc"].min()),
                "mean_distance": float(grp["distance"].mean()),
            }
        )
    return pd.DataFrame(rows)


def run_benchmarks(*, n_vec: int = 50_000, repeats: int = 3) -> dict[str, Any]:
    rng = np.random.default_rng(123)
    dx = rng.uniform(-28.0, 28.0, n_vec)
    dy = rng.uniform(-12.0, 12.0, n_vec)
    dvx = rng.uniform(-14.0, 14.0, n_vec)
    dvy = rng.uniform(-5.0, 5.0, n_vec)
    ha = rng.uniform(-np.pi, np.pi, n_vec)
    hb = rng.uniform(-np.pi, np.pi, n_vec)
    dist = np.hypot(dx, dy)
    closing = -(dx * dvx + dy * dvy) / np.maximum(dist, 0.1)
    rel_acc = rng.uniform(-3.0, 3.0, n_vec)
    miss = rng.uniform(0.0, 8.0, n_vec)
    tc = rng.uniform(0.0, 5.0, n_vec)
    t2d = ttc_2d_vec(dx, dy, dvx, dvy, 2.5)

    # Pure-Python reference lists
    dx_l, dy_l = dx.tolist(), dy.tolist()
    dvx_l, dvy_l = dvx.tolist(), dvy.tolist()
    ha_l, hb_l = ha.tolist(), hb.tolist()
    dist_l, closing_l = dist.tolist(), closing.tolist()
    acc_l, miss_l, tc_l, t2d_l = rel_acc.tolist(), miss.tolist(), tc.tolist(), t2d.tolist()

    gid = np.repeat(np.arange(max(1, n_vec // 50), dtype=np.int32), 50)[:n_vec]
    t_arr = np.tile(np.arange(50, dtype=np.float64) * 0.1, max(1, n_vec // 50 + 1))[:n_vec]
    ttc_arr = rng.uniform(0.2, 12.0, n_vec)
    gid_l, t_l, ttc_l = gid.tolist(), t_arr.tolist(), ttc_arr.tolist()

    results: list[dict[str, Any]] = []

    def _rec(name: str, before_label: str, before_s: float, after_label: str, after_s: float) -> None:
        speedup = before_s / max(after_s, 1e-9)
        results.append(
            {
                "benchmark": name,
                "before_engine": before_label,
                "before_ms": round(before_s * 1000.0, 3),
                "after_engine": after_label,
                "after_ms": round(after_s * 1000.0, 3),
                "speedup": round(speedup, 2),
            }
        )

    _rec(
        f"ttc_2d ({n_vec:,} pairs)",
        "Pure-Python loop",
        _time_fn(lambda: ref_ttc_2d(dx_l, dy_l, dvx_l, dvy_l, 2.5), repeats=repeats),
        "fast_ops (NumPy)",
        _time_fn(lambda: ttc_2d_vec(dx, dy, dvx, dvy, 2.5), repeats=repeats),
    )
    _rec(
        f"ttc_obb_2d ({n_vec:,} pairs)",
        "Pure-Python loop",
        _time_fn(lambda: ref_ttc_obb_2d(dx_l, dy_l, dvx_l, dvy_l, ha_l, hb_l), repeats=repeats),
        "fast_ops (NumPy)",
        _time_fn(lambda: ttc_obb_2d_vec(dx, dy, dvx, dvy, ha, hb), repeats=repeats),
    )
    _rec(
        f"mttc_2d ({n_vec:,} pairs)",
        "Pure-Python loop",
        _time_fn(lambda: ref_mttc_2d(dist_l, closing_l, acc_l, t2d_l, miss_l, 2.5), repeats=repeats),
        "fast_ops (NumPy)",
        _time_fn(lambda: mttc_2d_vec(dist, closing, rel_acc, t2d, miss, 2.5), repeats=repeats),
    )
    _rec(
        f"drac_2d ({n_vec:,} pairs)",
        "Pure-Python loop",
        _time_fn(lambda: ref_drac_2d(dist_l, closing_l, t2d_l, miss_l, 2.5), repeats=repeats),
        "fast_ops (NumPy)",
        _time_fn(lambda: drac_2d_vec(dist, closing, t2d, miss, 2.5), repeats=repeats),
    )
    _rec(
        f"psd_2d ({n_vec:,} pairs)",
        "Pure-Python loop",
        _time_fn(lambda: ref_psd_2d(dist_l, closing_l, 2.5), repeats=repeats),
        "fast_ops (NumPy)",
        _time_fn(lambda: psd_2d_vec(dist, closing, 2.5), repeats=repeats),
    )
    _rec(
        f"collision_prob ({n_vec:,} pairs)",
        "Pure-Python loop",
        _time_fn(lambda: ref_collision_probability_2d(t2d_l, miss_l, tc_l, closing_l, 2.5), repeats=repeats),
        "fast_ops (NumPy)",
        _time_fn(lambda: collision_probability_2d_vec(t2d, miss, tc, closing, 2.5), repeats=repeats),
    )
    _rec(
        f"future_min_ttc ({n_vec:,} rows)",
        "Pure-Python loop",
        _time_fn(lambda: ref_future_min_ttc(gid_l, t_l, ttc_l, 20, 2.0), repeats=repeats),
        "fast_ops (NumPy)",
        _time_fn(lambda: future_min_ttc_arrays(gid, t_arr, ttc_arr, 20, 2.0), repeats=repeats),
    )

    # Corpus Parquet & Polars benchmarks
    traj = _make_traj(n_scenes=4, n_frames=80, n_vehicles=20)
    pairs = build_pairs(traj)
    feats = add_features(pairs)
    labeled = add_future_label(feats)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pq_paths: list[Path] = []
        for sid, grp in labeled.groupby("scene_id"):
            p = tmp / f"{sid}.parquet"
            grp.to_parquet(p, index=False)
            pq_paths.append(p)
        target_scenes = ["bench_scene_0", "bench_scene_2"]

        _rec(
            f"corpus scan+filter ({len(labeled):,} rows)",
            "pandas read_parquet",
            _time_fn(lambda: _legacy_pandas_corpus_scan(pq_paths, target_scenes, 1.0), repeats=repeats),
            "polars_accel (Polars)",
            _time_fn(
                lambda: scan_and_filter_corpus(
                    pq_paths,
                    columns=["scene_id", "pair_id", "t", "ttc", "distance", "closing_speed"],
                    scene_ids=target_scenes,
                    min_closing_speed=1.0,
                ),
                repeats=repeats,
            ),
        )
        _rec(
            f"corpus scene summary ({len(labeled):,} rows)",
            "pandas groupby",
            _time_fn(lambda: _legacy_pandas_corpus_summarize(pq_paths), repeats=repeats),
            "polars_accel (Polars)",
            _time_fn(lambda: summarize_scenes_corpus(pq_paths), repeats=repeats),
        )
        cache_out = tmp / "cached_corpus.parquet"
        t_cache = _time_fn(
            lambda: cache_feature_corpus(pq_paths, cache_out, columns=["scene_id", "pair_id", "t", *EXTENDED_FEATURES]),
            repeats=repeats,
        )
        results.append(
            {
                "benchmark": f"corpus streaming cache ({len(labeled):,} rows)",
                "before_engine": "—",
                "before_ms": None,
                "after_engine": "polars_accel (sink_parquet)",
                "after_ms": round(t_cache * 1000.0, 3),
                "speedup": None,
            }
        )

    # Polars vs pandas extended feature materialization
    raw_pairs = pairs.copy()
    t_feat_pd = _time_fn(lambda: add_features(raw_pairs), repeats=repeats)
    t_feat_pl = _time_fn(lambda: ensure_extended_features_polars(raw_pairs, EXTENDED_FEATURES), repeats=repeats)
    _rec(
        f"extended features ({len(raw_pairs):,} pairs)",
        "features.add_features",
        t_feat_pd,
        "polars_accel (Polars)",
        t_feat_pl,
    )

    # Live per-frame post-processing throughput (150 frames x 18 objects/frame)
    single_frame = traj[(traj["scene_id"] == "bench_scene_0") & (traj["frame"] == 0)].copy()
    t_live = _time_fn(
        lambda: [add_features(build_pairs(single_frame.assign(frame=i, t=i * 0.1))) for i in range(150)],
        repeats=2,
        warmup=1,
    )

    return {
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
        },
        "toolchain": {
            "rustc": shutil.which("rustc") is not None,
            "cargo": shutil.which("cargo") is not None,
            "maturin": shutil.which("maturin") is not None,
            "tca_native_loaded": NATIVE_AVAILABLE,
            **accel_capabilities(),
        },
        "live_postproc_150f_ms": round(t_live * 1000.0, 2),
        "live_per_frame_ms": round(t_live * 1000.0 / 150.0, 2),
        "benchmarks": results,
    }


def format_markdown_table(report: dict[str, Any]) -> str:
    lines = [
        "| Benchmark | Before (Engine) | Before (ms) | After (Engine) | After (ms) | Speedup |",
        "|---|---|---:|---|---:|---:|",
    ]
    for row in report["benchmarks"]:
        b_ms = f"{row['before_ms']:.2f}" if row["before_ms"] is not None else "—"
        sp = f"{row['speedup']:.2f}x" if row["speedup"] is not None else "—"
        lines.append(
            f"| {row['benchmark']} | {row['before_engine']} | {b_ms} | "
            f"{row['after_engine']} | {row['after_ms']:.2f} | {sp} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark pure-Python/pandas vs Tier-1 NumPy/Polars kernels.")
    ap.add_argument("--n-vec", type=int, default=50_000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    report = run_benchmarks(n_vec=args.n_vec, repeats=args.repeats)
    print("=== Native & Tier-1 Acceleration Benchmarks ===")
    print(f"Toolchain: {report['toolchain']}")
    print(f"Live 150-frame build_pairs+add_features: {report['live_postproc_150f_ms']:.2f} ms "
          f"({report['live_per_frame_ms']:.2f} ms/frame)")
    print()
    print(format_markdown_table(report))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote benchmark JSON to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
