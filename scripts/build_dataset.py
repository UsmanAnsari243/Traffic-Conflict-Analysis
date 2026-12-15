"""CLI: turn each training / validation / test scene into a labelled feature table (one small file per scene).

Supports --include-extra (multi-topology SUMO scenes from FCD/trajectories), --ind-dir (inD/highD CSV ingestion),
--roco-dir (ROCO roundabout ingestion), and --real-benchmark.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from traffic_conflict.risk.dataset import FEATURE_DIR, build_scene_features, save_scene
from traffic_conflict.risk.features import feature_semantics_report
from traffic_conflict.risk.ground_truth import load_ground_truth
from traffic_conflict.risk.manifest import DEFAULT_MANIFEST_PATH, build_dataset_manifest
from traffic_conflict.simulation.sumo_runner import (fcd_to_trajectories, junction_zones, parse_ground_truth,
                                                renumber_vehicle_zero, vtype_lengths)
from traffic_conflict.trajectory.benchmark_adapter import adapt_ind_highd, adapt_roco, generate_benchmark_suite
from traffic_conflict.utils.config import cfg, scenes_for


def _extra_scenes_all() -> list[str]:
    s = cfg("splits")
    extra_sc = s.get("extra_train_scenarios") or []
    seeds = list(dict.fromkeys(
        (s.get("extra_train_seeds") or [])
        + (s.get("extra_val_seeds") or [])
        + (s.get("extra_test_seeds") or [])
    ))
    return [f"{sc}_s{sd}" for sc in extra_sc for sd in seeds]


def _zone_for_scene(scene: str, zone_cache: dict[str, list]):
    if scene.startswith("highway_cutin"):
        key, net, half = "highway", ROOT / "simulation/sumo/networks/highway.net.xml", 15.0
    elif scene.startswith("rural_opposing"):
        key, net, half = "rural", ROOT / "simulation/sumo/networks/rural.net.xml", 15.0
    elif scene.startswith("arterial_cross"):
        key, net, half = "arterial", ROOT / "simulation/sumo/networks/arterial.net.xml", 15.0
    else:
        key, net, half = "grid", ROOT / "simulation/sumo/networks/grid.net.xml", None
    if key not in zone_cache:
        zone_cache[key] = junction_zones(str(net), half=half) if net.exists() else None
    return zone_cache[key]


def _write_scene(scene: str, df: pd.DataFrame, feature_dir: Path) -> None:
    if feature_dir == FEATURE_DIR:
        save_scene(scene, df)
    else:
        feature_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(feature_dir / f"{scene}.parquet", index=False)


def _merge_semantics(agg: dict | None, part: dict) -> dict:
    if agg is None:
        return dict(part)
    d_min, p_min = agg.get("density_min"), part.get("density_min")
    d_max, p_max = agg.get("density_max"), part.get("density_max")
    merged_min = min(v for v in (d_min, p_min) if v is not None) if (d_min is not None or p_min is not None) else None
    merged_max = max(v for v in (d_max, p_max) if v is not None) if (d_max is not None or p_max is not None) else None
    return {
        "in_zone_source": part["in_zone_source"] if agg.get("in_zone_source") == part["in_zone_source"] else "mixed",
        "density_semantics": part["density_semantics"],
        "density_min": merged_min,
        "density_max": merged_max,
        "row_count": int(agg.get("row_count", 0)) + int(part.get("row_count", 0)),
    }


def _build_one(
    scene: str,
    zone_cache: dict[str, list],
    force: bool = False,
    *,
    feature_dir: Path = FEATURE_DIR,
    zone_mode: str = "polygon",
    semantics_out: list[dict] | None = None,
) -> str | None:
    out_pq = feature_dir / f"{scene}.parquet"
    if out_pq.exists() and not force:
        return None
    traj_csv = ROOT / f"data/processed/trajectories/{scene}.csv"
    fcd_xml = ROOT / f"data/raw/simulation/{scene}.fcd.xml"
    if traj_csv.exists():
        traj = renumber_vehicle_zero(pd.read_csv(traj_csv))
        gt = renumber_vehicle_zero(load_ground_truth(scene))
        if gt is None:
            ssm = ROOT / f"data/raw/simulation/{scene}.ssm.xml"
            coll = ROOT / f"data/raw/simulation/{scene}.collisions.xml"
            gt = parse_ground_truth(str(ssm), str(coll), scene) if ssm.exists() else None
    elif fcd_xml.exists():
        name = scene.rsplit("_s", 1)[0]
        traj = fcd_to_trajectories(str(fcd_xml), scene,
                                   lengths=vtype_lengths(str(ROOT / f"simulation/sumo/scenarios/{name}/{name}.sumocfg")))
        ssm = ROOT / f"data/raw/simulation/{scene}.ssm.xml"
        coll = ROOT / f"data/raw/simulation/{scene}.collisions.xml"
        gt = (parse_ground_truth(str(ssm), str(coll), scene) if ssm.exists()
              else renumber_vehicle_zero(load_ground_truth(scene)))
    else:
        return f"missing trajectories/fcd, skipped: {scene}"

    zone = None if zone_mode == "kinematic_proxy" else _zone_for_scene(scene, zone_cache)
    f = build_scene_features(traj, zone, gt)
    if semantics_out is not None:
        has_poly = bool(zone is not None and len(zone) > 0 and zone_mode == "polygon")
        semantics_out.append(feature_semantics_report(f, has_zone_polygon=has_poly))
    _write_scene(scene, f, feature_dir)
    msg = f"{scene}: {len(f):>8} pair rows, conflict rate {f.label.mean():.4f}, SUMO-labelled {f.label_ssm.mean():.4f}"
    del traj, gt, f
    gc.collect()
    return msg


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=None)
    ap.add_argument("--include-extra", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--force", action="store_true", help="rebuild feature parquets even if already cached")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--ind-dir", type=str, default=None, help="optional directory of inD/highD track CSVs")
    ap.add_argument("--roco-dir", type=str, default=None, help="optional directory of ROCO/INTERACTION roundabout conflict CSVs")
    ap.add_argument("--real-benchmark", action="store_true", help="also cache canonical benchmark suite features")
    ap.add_argument("--zone-mode", choices=["polygon", "kinematic_proxy"], default="polygon",
                    help="junction zone feature source (default: polygon)")
    ap.add_argument("--feature-dir", type=str, default=None,
                    help="override output directory for per-scene feature parquets")
    ap.add_argument("--manifest-out", type=str, default=None,
                    help="override output path for dataset_manifest.json")
    ap.add_argument("--no-manifest", action="store_true",
                    help="do not write dataset_manifest.json to disk")
    args = ap.parse_args(argv)

    feature_dir = Path(args.feature_dir) if args.feature_dir else FEATURE_DIR
    manifest_out = Path(args.manifest_out) if args.manifest_out else DEFAULT_MANIFEST_PATH

    scenes = list(args.scenes) if args.scenes else (scenes_for("train") + scenes_for("val") + scenes_for("test"))
    if args.include_extra and not args.scenes:
        scenes = list(dict.fromkeys(scenes + _extra_scenes_all()))

    zone_cache: dict[str, list] = {}
    if args.zone_mode == "polygon":
        # Pre-warm zone cache before threading
        for sc in scenes:
            _zone_for_scene(sc, zone_cache)

    semantics_parts: list[dict] = []
    workers = max(1, int(args.workers))
    if workers == 1:
        for sc in scenes:
            msg = _build_one(sc, zone_cache, force=args.force, feature_dir=feature_dir,
                             zone_mode=args.zone_mode, semantics_out=semantics_parts)
            if msg:
                print(msg, flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for msg in pool.map(
                lambda s: _build_one(s, zone_cache, force=args.force, feature_dir=feature_dir,
                                     zone_mode=args.zone_mode, semantics_out=semantics_parts),
                scenes,
            ):
                if msg:
                    print(msg, flush=True)

    if args.ind_dir:
        ind_p = Path(args.ind_dir)
        for csv_file in sorted(ind_p.glob("*tracks*.csv")) or sorted(ind_p.glob("*.csv")):
            scene = f"ind_{csv_file.stem}"
            traj = adapt_ind_highd(pd.read_csv(csv_file), scene_id=scene)
            f = build_scene_features(traj)
            f["label_ssm"] = f["label"]
            semantics_parts.append(feature_semantics_report(f, has_zone_polygon=False))
            _write_scene(scene, f, feature_dir)
            print(f"{scene}: {len(f):>8} real-world rows, conflict rate {f.label.mean():.4f}")

    if args.roco_dir:
        roco_p = Path(args.roco_dir)
        for csv_file in sorted(roco_p.rglob("*.csv")):
            scene = f"roco_{csv_file.stem}"
            traj = adapt_roco(pd.read_csv(csv_file), scene_id=scene)
            if traj.empty:
                continue
            f = build_scene_features(traj)
            if len(f):
                f["label_ssm"] = f["label"]
                semantics_parts.append(feature_semantics_report(f, has_zone_polygon=False))
                _write_scene(scene, f, feature_dir)
                print(f"{scene}: {len(f):>8} ROCO/roundabout rows, conflict rate {f.label.mean():.4f}")

    if args.real_benchmark:
        suite = generate_benchmark_suite(ROOT / "data/processed/benchmark")
        for name, (traj, gt) in suite.items():
            f = build_scene_features(traj, gt=gt)
            semantics_parts.append(feature_semantics_report(f, has_zone_polygon=False))
            _write_scene(name, f, feature_dir)
            print(f"{name}: {len(f):>8} benchmark rows, conflict rate {f.label.mean():.4f}")

    agg_semantics: dict | None = None
    for part in semantics_parts:
        agg_semantics = _merge_semantics(agg_semantics, part)
    if agg_semantics is None:
        agg_semantics = feature_semantics_report(None, has_zone_polygon=(args.zone_mode == "polygon"))

    manifest = build_dataset_manifest(
        feature_dir=feature_dir,
        out_path=manifest_out,
        persist=not args.no_manifest,
        feature_semantics=agg_semantics,
    )
    if args.no_manifest:
        print(
            f"manifest generated in-memory (--no-manifest; not saved) "
            f"(provenance={manifest['data_provenance']}, "
            f"synthetic_scenes={manifest['synthetic_scene_count']}, "
            f"real_trajectory_scenes={manifest['real_world_trajectory_scene_count']}, "
            f"leakage_check={manifest['split_validation']['leakage_check_passed']})"
        )
    else:
        try:
            disp_path = manifest_out.resolve().relative_to(ROOT.resolve())
        except ValueError:
            disp_path = manifest_out
        print(
            f"manifest saved to {disp_path} "
            f"(provenance={manifest['data_provenance']}, "
            f"synthetic_scenes={manifest['synthetic_scene_count']}, "
            f"real_trajectory_scenes={manifest['real_world_trajectory_scene_count']}, "
            f"real_eval_videos={manifest['real_world_video_eval_count']}, "
            f"leakage_check={manifest['split_validation']['leakage_check_passed']})"
        )


if __name__ == "__main__":
    main()
