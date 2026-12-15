"""CLI: python scripts/run_simulation.py --scenario near_miss runs a SUMO scenario.

Besides trajectories it keeps SUMO's own conflict log (SSM) as ground truth in data/processed/ground_truth/.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traffic_conflict.simulation.sumo_runner import (fcd_to_trajectories, junction_zones, parse_emergency_braking,
                                                     parse_ground_truth, run_sumo, vtype_lengths)
from traffic_conflict.utils.config import get

SCENARIO_NETWORKS = {
    "highway_cutin": "simulation/sumo/networks/highway.net.xml",
    "rural_opposing": "simulation/sumo/networks/rural.net.xml",
    "arterial_cross": "simulation/sumo/networks/arterial.net.xml",
}

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", required=True)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--end", type=int, default=get("simulation", "end_s", default=300))
ap.add_argument("--model", default="active")
ap.add_argument("--no-analyse", action="store_true", help="only export trajectories and ground truth")
args = ap.parse_args()

scene = f"{args.scenario}_s{args.seed}"
cfg = f"simulation/sumo/scenarios/{args.scenario}/{args.scenario}.sumocfg"
raw = Path("data/raw/simulation")
raw.mkdir(parents=True, exist_ok=True)
fcd, ssm, coll, log = (str(raw / f"{scene}{ext}") for ext in (".fcd.xml", ".ssm.xml", ".collisions.xml", ".log"))
run_sumo(cfg, fcd, seed=args.seed, end=args.end, ssm_out=ssm, collision_out=coll, log_out=log)

traj = fcd_to_trajectories(fcd, scene, lengths=vtype_lengths(cfg))
Path("data/processed/trajectories").mkdir(parents=True, exist_ok=True)
traj.to_csv(f"data/processed/trajectories/{scene}.csv", index=False)
gt = parse_ground_truth(ssm, coll, scene)
eb = parse_emergency_braking(log, scene)
gt_dir = Path("data/processed/ground_truth")
gt_dir.mkdir(parents=True, exist_ok=True)
gt.to_csv(gt_dir / f"{scene}.csv", index=False)
eb.to_csv(gt_dir / f"{scene}.emergency_braking.csv", index=False)
print(f"{scene}: {len(traj)} rows, {traj.track_id.nunique()} vehicles, "
      f"{len(gt)} SUMO-flagged conflicts, {len(eb)} emergency brakings")
if not args.no_analyse:
    from traffic_conflict.pipeline.run_pipeline import analyse   # stages 04-08

    net_xml = SCENARIO_NETWORKS.get(
        args.scenario,
        get("simulation", "network", default="simulation/sumo/networks/grid.net.xml"),
    )
    half = 15.0 if args.scenario in SCENARIO_NETWORKS else None
    zones = junction_zones(net_xml, half=half) if Path(net_xml).exists() else None
    pairs, events = analyse(traj, args.model, f"outputs/{scene}", zone=zones, ground_truth=gt)
    print("events:", len(events))
