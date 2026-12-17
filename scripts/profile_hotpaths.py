"""Profile CPU hot paths across pairwise SSMs, feature engineering, corpus loading, and live post-processing.

Usage:
    python scripts/profile_hotpaths.py [--rows 12000] [--top 20] [--json-out outputs/benchmarks/hotpaths_profile.json]
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.metrics.ttc import (
    collision_probability_2d,
    drac_2d,
    mttc_2d,
    psd_2d_array,
    ttc_2d,
    ttc_obb_2d,
    ttc_uncertainty_2d,
)
from traffic_conflict.risk.evt import enrich_safety_indicators
from traffic_conflict.risk.features import add_features, add_future_label
from traffic_conflict.risk.scorer import kinematic_adjust, rule_score


def detect_native_toolchain() -> dict[str, Any]:
    """Check whether Rust/Maturin/Polars/DuckDB native toolchains are available."""
    tools = {
        "rustc": shutil.which("rustc") is not None,
        "cargo": shutil.which("cargo") is not None,
        "maturin": shutil.which("maturin") is not None,
    }
    pkgs: dict[str, str | None] = {}
    for mod in ("numpy", "pandas", "polars", "duckdb", "onnxruntime", "tca_native"):
        try:
            m = __import__(mod)
            pkgs[mod] = getattr(m, "__version__", "installed")
        except ImportError:
            pkgs[mod] = None
    return {
        "tools": tools,
        "packages": pkgs,
        "rust_build_eligible": bool(tools["rustc"] and tools["cargo"] and tools["maturin"]),
    }


def make_synthetic_trajectories(
    *,
    n_scenes: int = 4,
    n_frames: int = 120,
    n_vehicles: int = 24,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic multi-scene 10 Hz trajectories matching TRAJ_COLUMNS."""
    rng = np.random.default_rng(seed)
    classes = np.array(["car", "car", "car", "truck", "person", "bicycle", "motorcycle"])
    rows: list[pd.DataFrame] = []
    for s_idx in range(n_scenes):
        sid = f"prof_scene_{s_idx}"
        t_grid = np.arange(n_frames, dtype=np.float64) * 0.1
        for vid in range(1, n_vehicles + 1):
            x0 = rng.uniform(-35.0, 35.0)
            y0 = rng.uniform(-12.0, 12.0)
            vx0 = rng.uniform(-14.0, 14.0)
            vy0 = rng.uniform(-3.0, 3.0)
            ax = rng.normal(0.0, 0.4)
            cls = str(classes[vid % len(classes)])
            vx = vx0 + ax * t_grid
            vy = np.full(n_frames, vy0)
            x = x0 + vx0 * t_grid + 0.5 * ax * (t_grid**2)
            y = y0 + vy0 * t_grid
            spd = np.hypot(vx, vy)
            hdg = np.arctan2(vy, vx)
            rows.append(
                pd.DataFrame(
                    {
                        "scene_id": sid,
                        "source": "synthetic_profile",
                        "frame": np.arange(n_frames, dtype=np.int64),
                        "t": t_grid,
                        "track_id": vid,
                        "cls": cls,
                        "x": x,
                        "y": y,
                        "vx": vx,
                        "vy": vy,
                        "speed": spd,
                        "accel": np.full(n_frames, ax),
                        "heading": hdg,
                        "pos_sigma_m": np.full(n_frames, 0.35),
                        "vel_sigma_mps": np.full(n_frames, 0.25),
                        "pos_confidence": np.full(n_frames, 0.92),
                        "near_horizon": np.zeros(n_frames, dtype=bool),
                        "parked": spd < 0.3,
                        "measurement_validity": "valid",
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def profile_stages(traj: pd.DataFrame, *, top_n: int = 20) -> dict[str, Any]:
    """Profile CPU stages (clean wall-clock timings + cProfile hotspot breakdown)."""
    stage_timings: dict[str, float] = {}

    def _run_once() -> int:
        t0 = time.perf_counter()
        pairs = build_pairs(traj, max_dist=30.0, radius=2.5)
        stage_timings["build_pairs_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        feats = add_features(pairs)
        stage_timings["add_features_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        labeled = add_future_label(feats, horizon_s=2.0, hz=10.0, ttc_threshold=1.5)
        stage_timings["add_future_label_s"] = time.perf_counter() - t0

        # Micro-profile standalone SSM kernels on 100k pair vectors
        rng = np.random.default_rng(7)
        n_vec = 100_000
        dx = rng.uniform(-30.0, 30.0, n_vec)
        dy = rng.uniform(-15.0, 15.0, n_vec)
        dvx = rng.uniform(-15.0, 15.0, n_vec)
        dvy = rng.uniform(-5.0, 5.0, n_vec)
        ha = rng.uniform(-np.pi, np.pi, n_vec)
        hb = rng.uniform(-np.pi, np.pi, n_vec)
        dist = np.hypot(dx, dy)
        closing = -(dx * dvx + dy * dvy) / np.maximum(dist, 0.1)
        rel_acc = rng.uniform(-3.0, 3.0, n_vec)

        t0 = time.perf_counter()
        t2d = ttc_2d(dx, dy, dvx, dvy, radius=2.5)
        stage_timings["ttc_2d_100k_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = ttc_obb_2d(dx, dy, dvx, dvy, ha, hb, 4.5, 1.8, 4.8, 2.0)
        stage_timings["ttc_obb_2d_100k_s"] = time.perf_counter() - t0

        miss = rng.uniform(0.0, 8.0, n_vec)
        tc = rng.uniform(0.0, 5.0, n_vec)
        t0 = time.perf_counter()
        _ = mttc_2d(dist, closing, rel_acc, t2d, miss, radius=2.5)
        stage_timings["mttc_2d_100k_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = drac_2d(dist, closing, t2d, miss, radius=2.5)
        stage_timings["drac_2d_100k_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = psd_2d_array(dist, closing, radius=2.5)
        stage_timings["psd_2d_100k_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = collision_probability_2d(t2d, miss, tc, closing, radius=2.5)
        stage_timings["collision_prob_100k_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = ttc_uncertainty_2d(dist, closing, ttc_val=t2d)
        stage_timings["ttc_uncertainty_100k_s"] = time.perf_counter() - t0

        # Live per-frame post-processing simulation (150 frames)
        single_frame = traj[traj["scene_id"] == traj["scene_id"].iloc[0]]
        single_frame = single_frame[single_frame["frame"] == 0].copy()
        t0 = time.perf_counter()
        for f_idx in range(150):
            frame_df = single_frame.copy()
            frame_df["frame"] = f_idx
            frame_df["t"] = f_idx * 0.1
            p_live = build_pairs(frame_df)
            if len(p_live):
                f_live = add_features(p_live)
                f_live = enrich_safety_indicators(f_live)
                r_live = rule_score(f_live).to_numpy()
                _ = kinematic_adjust(f_live, r_live)
        stage_timings["live_postproc_150f_s"] = time.perf_counter() - t0
        return len(labeled)

    # Pass 1: uninstrumented wall-clock timings
    pair_count = _run_once()
    clean_timings = dict(stage_timings)

    # Pass 2: cProfile hotspot breakdown
    pr = cProfile.Profile()
    pr.enable()
    _run_once()
    pr.disable()
    stage_timings = clean_timings

    s_buf = io.StringIO()
    ps = pstats.Stats(pr, stream=s_buf).sort_stats("tottime")
    ps.print_stats(top_n)

    total_tottime = sum(stat[2] for stat in ps.stats.values()) or 1e-9
    hotspots: list[dict[str, Any]] = []
    sorted_stats = sorted(ps.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:top_n]
    for (filename, line, funcname), (cc, nc, tt, ct, _callers) in sorted_stats:
        hotspots.append(
            {
                "function": f"{Path(filename).name}:{line}:{funcname}",
                "file": filename,
                "ncalls": nc,
                "tottime_s": round(tt, 6),
                "cumtime_s": round(ct, 6),
                "pct_total": round(100.0 * tt / total_tottime, 2),
            }
        )

    pipeline_total = (
        stage_timings["build_pairs_s"]
        + stage_timings["add_features_s"]
        + stage_timings["add_future_label_s"]
        + stage_timings["live_postproc_150f_s"]
    )
    stage_shares = {
        k: round(100.0 * v / max(pipeline_total, 1e-9), 2)
        for k, v in stage_timings.items()
        if k in ("build_pairs_s", "add_features_s", "add_future_label_s", "live_postproc_150f_s")
    }

    return {
        "traj_rows": len(traj),
        "pair_rows": pair_count,
        "stage_timings_s": {k: round(v, 5) for k, v in stage_timings.items()},
        "pipeline_stage_shares_pct": stage_shares,
        "top_hotspots": hotspots,
        "pstats_text": s_buf.getvalue(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Profile CPU hot paths in Traffic-Conflict-Analysis.")
    ap.add_argument("--scenes", type=int, default=4)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--vehicles", type=int, default=24)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--real-csv", type=Path, default=None, help="Optional real trajectory CSV (first 15000 rows)")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    toolchain = detect_native_toolchain()
    if args.real_csv and args.real_csv.is_file():
        traj = pd.read_csv(args.real_csv, nrows=15_000)
        dataset_label = f"real:{args.real_csv.name} ({len(traj)} rows)"
    else:
        traj = make_synthetic_trajectories(
            n_scenes=args.scenes,
            n_frames=args.frames,
            n_vehicles=args.vehicles,
        )
        dataset_label = f"synthetic({args.scenes}x{args.frames}x{args.vehicles}={len(traj)} rows)"

    report = profile_stages(traj, top_n=args.top)
    payload = {
        "dataset": dataset_label,
        "toolchain": toolchain,
        **{k: v for k, v in report.items() if k != "pstats_text"},
    }

    print(f"=== Traffic-Conflict-Analysis Hot-Path Profile ({dataset_label}) ===")
    print(f"Pair rows generated: {report['pair_rows']:,}")
    print(f"Toolchain: rustc={toolchain['tools']['rustc']}, cargo={toolchain['tools']['cargo']}, "
          f"maturin={toolchain['tools']['maturin']}, polars={toolchain['packages']['polars']}, "
          f"duckdb={toolchain['packages']['duckdb']}, tca_native={toolchain['packages']['tca_native']}")
    print("\n--- Stage Timings (seconds) ---")
    for k, v in report["stage_timings_s"].items():
        share = report["pipeline_stage_shares_pct"].get(k)
        suffix = f" ({share:.1f}% of pipeline)" if share is not None else ""
        print(f"  {k:<28s}: {v:.5f} s{suffix}")

    print("\n--- Top cProfile Hotspots (by tottime) ---")
    for h in report["top_hotspots"][:15]:
        print(f"  {h['pct_total']:5.1f}%  tot={h['tottime_s']:.4f}s  cum={h['cumtime_s']:.4f}s  "
              f"calls={h['ncalls']:<8d}  {h['function']}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote profile JSON to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
