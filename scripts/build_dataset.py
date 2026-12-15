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
from traffic_conflict.risk.ground_truth import load_ground_truth
from traffic_conflict.risk.manifest import DEFAULT_MANIFEST_PATH, build_dataset_manifest
from traffic_conflict.simulation.sumo_runner import (fcd_to_trajectories, junction_zones, parse_ground_truth,
                                                renumber_vehicle_zero, vtype_lengths)
from traffic_conflict.trajectory.benchmark_adapter import adapt_ind_highd, adapt_roco, generate_benchmark_suite
from traffic_conflict.utils.config import cfg, extra_train_scenes, scenes_for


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


def _build_one(scene: str, zone_cache: dict[str, list], force: bool = False) -> str | None:
    out_pq = FEATURE_DIR / f"{scene}.parquet"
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

    zone = _zone_for_scene(scene, zone_cache)
    f = build_scene_features(traj, zone, gt)
    save_scene(scene, f)
    msg = f"{scene}: {len(f):>8} pair rows, conflict rate {f.label.mean():.4f}, SUMO-labelled {f.label_ssm.mean():.4f}"
    del traj, gt, f
    gc.collect()
    return msg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=None)
    ap.add_argument("--include-extra", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--force", action="store_true", help="rebuild feature parquets even if already cached")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--ind-dir", type=str, default=None, help="optional directory of inD/highD track CSVs")
    ap.add_argument("--roco-dir", type=str, default=None, help="optional directory of ROCO/INTERACTION roundabout conflict CSVs")
    ap.add_argument("--real-benchmark", action="store_true", help="also cache canonical benchmark suite features")
    args = ap.parse_args()

    scenes = list(args.scenes) if args.scenes else (scenes_for("train") + scenes_for("val") + scenes_for("test"))
    if args.include_extra and not args.scenes:
        scenes = list(dict.fromkeys(scenes + _extra_scenes_all()))

    zone_cache: dict[str, list] = {}
    # Pre-warm zone cache before threading
    for sc in scenes:
        _zone_for_scene(sc, zone_cache)

    workers = max(1, int(args.workers))
    if workers == 1:
        for sc in scenes:
            msg = _build_one(sc, zone_cache, force=args.force)
            if msg:
                print(msg, flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for msg in pool.map(lambda s: _build_one(s, zone_cache, force=args.force), scenes):
                if msg:
                    print(msg, flush=True)

    if args.ind_dir:
        ind_p = Path(args.ind_dir)
        for csv_file in sorted(ind_p.glob("*tracks*.csv")) or sorted(ind_p.glob("*.csv")):
            scene = f"ind_{csv_file.stem}"
            traj = adapt_ind_highd(pd.read_csv(csv_file), scene_id=scene)
            f = build_scene_features(traj)
            f["label_ssm"] = f["label"]
            save_scene(scene, f)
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
                save_scene(scene, f)
                print(f"{scene}: {len(f):>8} ROCO/roundabout rows, conflict rate {f.label.mean():.4f}")

    if args.real_benchmark:
        suite = generate_benchmark_suite(ROOT / "data/processed/benchmark")
        for name, (traj, gt) in suite.items():
            f = build_scene_features(traj, gt=gt)
            save_scene(name, f)
            print(f"{name}: {len(f):>8} benchmark rows, conflict rate {f.label.mean():.4f}")

    manifest = build_dataset_manifest()
    print(
        f"manifest saved to {DEFAULT_MANIFEST_PATH.relative_to(ROOT)} "
        f"(provenance={manifest['data_provenance']}, "
        f"synthetic_scenes={manifest['synthetic_scene_count']}, "
        f"real_trajectory_scenes={manifest['real_world_trajectory_scene_count']}, "
        f"real_eval_videos={manifest['real_world_video_eval_count']}, "
        f"leakage_check={manifest['split_validation']['leakage_check_passed']})"
    )


if __name__ == "__main__":
    main()
