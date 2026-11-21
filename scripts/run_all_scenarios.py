"""CLI: run every scenario for every seed listed in configs/splits.yaml (two at a time).

python scripts/run_all_scenarios.py                 # train + val + test seeds, trajectories and ground truth only
python scripts/run_all_scenarios.py --split demo    # the demo seeds
python scripts/run_all_scenarios.py --force         # redo scenes that already exist
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from traffic_conflict.utils.config import scenes_for

ap = argparse.ArgumentParser()
ap.add_argument("--split", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test", "demo"])
ap.add_argument("--scenes", nargs="+", help="run exactly these scenes instead of whole splits")
ap.add_argument("--force", action="store_true")
ap.add_argument("--analyse", action="store_true", help="also run stages 04-08 (needs a trained model)")
args = ap.parse_args()

scenes = args.scenes or [s for sp in args.split for s in scenes_for(sp)]
todo = [s for s in scenes if args.force or not (ROOT / f"data/processed/ground_truth/{s}.csv").exists()]
print(f"{len(todo)} of {len(scenes)} scenes to run")


def run(scene):
    scenario, seed = scene.rsplit("_s", 1)
    cmd = [sys.executable, "scripts/run_simulation.py", "--scenario", scenario, "--seed", seed]
    if not args.analyse:
        cmd.append("--no-analyse")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print(r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else f"FAILED {scene}\n{r.stderr[-400:]}",
          flush=True)


with ThreadPoolExecutor(max_workers=2) as ex:
    list(ex.map(run, todo))
