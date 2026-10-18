"""CLI: python scripts/run_simulation.py --scenario near_miss runs a SUMO scenario."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traffic_conflict.simulation.sumo_runner import fcd_to_trajectories, run_sumo

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", required=True)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--end", type=int, default=300)
ap.add_argument("--model", default="models/risk/gbm.joblib")
ap.add_argument("--no-analyse", action="store_true", help="only export trajectories")
args = ap.parse_args()

scene = f"{args.scenario}_s{args.seed}"
cfg = f"simulation/sumo/scenarios/{args.scenario}/{args.scenario}.sumocfg"
fcd = f"data/raw/simulation/{scene}.fcd.xml"
Path(fcd).parent.mkdir(parents=True, exist_ok=True)
run_sumo(cfg, fcd, seed=args.seed, end=args.end)
traj = fcd_to_trajectories(fcd, scene)
Path("data/processed/trajectories").mkdir(parents=True, exist_ok=True)
traj.to_csv(f"data/processed/trajectories/{scene}.csv", index=False)
print("trajectories:", len(traj), "rows,", traj.track_id.nunique(), "vehicles")
if not args.no_analyse:
    from traffic_conflict.pipeline.run_pipeline import analyse   # stages 04-08

    pairs, events = analyse(traj, args.model, f"outputs/{scene}")
    print("events:", len(events))
