"""CLI: turn each training / validation / test scene into a labelled feature table (one small file per scene).

Demo scenes (configs/splits.yaml) are left out on purpose: the dashboard shows them, the model never sees them.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traffic_conflict.risk.dataset import build_scene_features, save_scene
from traffic_conflict.risk.ground_truth import load_ground_truth
from traffic_conflict.simulation.sumo_runner import junction_zones
from traffic_conflict.utils.config import scenes_for

ap = argparse.ArgumentParser()
ap.add_argument("--scenes", nargs="+", default=scenes_for("train") + scenes_for("val") + scenes_for("test"))
args = ap.parse_args()

zone = junction_zones()
for scene in args.scenes:
    path = Path(f"data/processed/trajectories/{scene}.csv")
    if not path.exists():
        print("missing trajectories, skipped:", scene)
        continue
    f = build_scene_features(pd.read_csv(path), zone, load_ground_truth(scene))
    save_scene(scene, f)
    print(f"{scene}: {len(f):>8} pair rows, conflict rate {f.label.mean():.4f}, SUMO-labelled {f.label_ssm.mean():.4f}")
