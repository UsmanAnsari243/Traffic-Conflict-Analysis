"""CLI: turn every scene's trajectories into one labelled feature table for training."""
import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.risk.features import add_features, add_future_label

ap = argparse.ArgumentParser()
ap.add_argument("--traj-glob", default="data/processed/trajectories/*.csv")
ap.add_argument("--out", default="data/processed/features/features.parquet")
args = ap.parse_args()

parts = []
for path in sorted(glob.glob(args.traj_glob)):
    traj = pd.read_csv(path)
    parts.append(add_future_label(add_features(build_pairs(traj))))
    print(path, len(parts[-1]), "pair rows")
feats = pd.concat(parts, ignore_index=True)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
feats.to_parquet(args.out, index=False)
print("saved", args.out, feats.shape, "conflict rate", round(feats.label.mean(), 4))
