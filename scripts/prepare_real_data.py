"""CLI: prepare open-access real-world trajectory benchmarks (USDOT NGSIM & Zenodo Songdo).

Stages adapted 10 Hz trajectory parquets, feature parquets, DEAD-4 QA audits, and
SHA-256 provenance JSON into gitignored ``data/real/<source>/`` directories.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.risk.real_datasets import (
    NGSIM_LOCATIONS,
    ZENODO_RECORD_ID,
    fetch_ngsim_trajectories,
    fetch_zenodo_traffic_sample,
)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ngsim", action="store_true", help="Fetch USDOT NGSIM trajectories (Socrata 8ect-6jqj)")
    ap.add_argument("--zenodo", action="store_true", help="Fetch Zenodo open-access trajectories (10.5281/zenodo.13828383)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "real", help="Root directory for staged real data")
    ap.add_argument("--max-rows", type=int, default=24_000, help="Max raw rows per NGSIM location / Zenodo scene")
    ap.add_argument("--max-files", type=int, default=4, help="Max Zenodo archives to sample across distinct intersections")
    ap.add_argument("--locations", nargs="+", default=list(NGSIM_LOCATIONS), help="NGSIM locations to fetch")
    ap.add_argument("--record-id", type=str, default=ZENODO_RECORD_ID, help="Zenodo record ID")
    ap.add_argument("--no-features", action="store_true", help="Only write 10 Hz trajectories (skip pair feature build)")
    args = ap.parse_args(argv)

    run_ngsim = args.ngsim or (not args.ngsim and not args.zenodo)
    run_zenodo = args.zenodo or (not args.ngsim and not args.zenodo)
    out_root = Path(args.out_dir)

    if run_ngsim:
        ng_dir = out_root / "ngsim"
        prov = fetch_ngsim_trajectories(
            ng_dir,
            locations=args.locations,
            max_rows_per_location=args.max_rows,
            build_features=not args.no_features,
        )
        qa = prov["trajectory_quality_audit"]
        print(
            f"[ngsim] accepted={qa['accepted_scene_count']} rejected={qa['rejected_scene_count']} "
            f"traj_rows={qa['total_trajectory_rows']:,} feat_rows={qa['total_feature_rows']:,} -> {ng_dir / 'provenance.json'}"
        )

    if run_zenodo:
        zn_dir = out_root / "zenodo"
        prov = fetch_zenodo_traffic_sample(
            zn_dir,
            record_id=args.record_id,
            max_files=args.max_files,
            max_rows_per_scene=args.max_rows,
            build_features=not args.no_features,
        )
        qa = prov["trajectory_quality_audit"]
        print(
            f"[zenodo] accepted={qa['accepted_scene_count']} rejected={qa['rejected_scene_count']} "
            f"traj_rows={qa['total_trajectory_rows']:,} feat_rows={qa['total_feature_rows']:,} -> {zn_dir / 'provenance.json'}"
        )


if __name__ == "__main__":
    main()
