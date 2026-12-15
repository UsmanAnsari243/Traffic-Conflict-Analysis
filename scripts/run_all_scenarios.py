"""CLI: run every scenario for every seed listed in configs/splits.yaml (two at a time).

python scripts/run_all_scenarios.py                              # train + val + test seeds, trajectories and ground truth only
python scripts/run_all_scenarios.py --split test --analyse       # analyse held-out test scenes for Studio baseline
python scripts/run_all_scenarios.py --force                      # redo scenes that already exist
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from traffic_conflict.simulation.sumo_runner import (fcd_to_trajectories, junction_zones, parse_ground_truth,  # noqa: E402
                                                renumber_vehicle_zero, vtype_lengths)
from traffic_conflict.utils.config import cfg, scenes_for  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
ap.add_argument("--include-extra", action="store_true", help="also include extra highway/rural/arterial topologies")
ap.add_argument("--scenes", nargs="+", help="run exactly these scenes instead of whole splits")
ap.add_argument("--force", action="store_true")
ap.add_argument("--analyse", action="store_true", help="also run stages 04-08 (needs a trained model)")
args = ap.parse_args()

s_cfg = cfg("splits")
extra_sc = s_cfg.get("extra_train_scenarios") or []
scenes = list(args.scenes) if args.scenes else [s for sp in args.split for s in scenes_for(sp)]
if args.include_extra and not args.scenes:
    for sp in args.split:
        for sc in extra_sc:
            for sd in (s_cfg.get(f"extra_{sp}_seeds") or []):
                scenes.append(f"{sc}_s{sd}")
    scenes = list(dict.fromkeys(scenes))


def _needs_run(scene: str) -> bool:
    if args.force:
        return True
    has_raw = (
        (ROOT / f"data/processed/ground_truth/{scene}.csv").exists()
        or (ROOT / f"data/raw/simulation/{scene}.fcd.xml").exists()
    )
    if args.analyse:
        return not (has_raw and (ROOT / f"outputs/{scene}/events.csv").exists())
    return not (ROOT / f"data/processed/ground_truth/{scene}.csv").exists()


todo = [s for s in scenes if _needs_run(s)]
print(f"{len(todo)} of {len(scenes)} scenes to run")


def _zone_for(scene: str):
    if scene.startswith("highway_cutin"):
        net = ROOT / "simulation/sumo/networks/highway.net.xml"
        return junction_zones(str(net), half=15.0) if net.exists() else None
    if scene.startswith("rural_opposing"):
        net = ROOT / "simulation/sumo/networks/rural.net.xml"
        return junction_zones(str(net), half=15.0) if net.exists() else None
    if scene.startswith("arterial_cross"):
        net = ROOT / "simulation/sumo/networks/arterial.net.xml"
        return junction_zones(str(net), half=15.0) if net.exists() else None
    return junction_zones()


def run(scene: str) -> None:
    traj_p = ROOT / f"data/processed/trajectories/{scene}.csv"
    gt_p = ROOT / f"data/processed/ground_truth/{scene}.csv"
    fcd_p = ROOT / f"data/raw/simulation/{scene}.fcd.xml"
    ssm_p = ROOT / f"data/raw/simulation/{scene}.ssm.xml"
    coll_p = ROOT / f"data/raw/simulation/{scene}.collisions.xml"
    if not args.force and args.analyse and ((traj_p.exists() and gt_p.exists()) or fcd_p.exists()):
        from traffic_conflict.pipeline.run_pipeline import analyse

        name = scene.rsplit("_s", 1)[0]
        cfg_p = ROOT / f"simulation/sumo/scenarios/{name}/{name}.sumocfg"
        traj = (renumber_vehicle_zero(pd.read_csv(traj_p)) if traj_p.exists()
                else fcd_to_trajectories(str(fcd_p), scene, lengths=vtype_lengths(str(cfg_p))))
        gt = (renumber_vehicle_zero(pd.read_csv(gt_p)) if gt_p.exists()
              else parse_ground_truth(str(ssm_p), str(coll_p), scene) if ssm_p.exists() else None)
        _, events = analyse(traj, "active", str(ROOT / "outputs" / scene), zone=_zone_for(scene), ground_truth=gt)
        print(f"{scene}: analysed cached simulation -> events: {len(events)}", flush=True)
        return

    scenario, seed = scene.rsplit("_s", 1)
    cmd = [sys.executable, "scripts/run_simulation.py", "--scenario", scenario, "--seed", seed]
    if not args.analyse:
        cmd.append("--no-analyse")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print(r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else f"FAILED {scene}\n{r.stderr[-400:]}",
          flush=True)


with ThreadPoolExecutor(max_workers=2) as ex:
    list(ex.map(run, todo))
