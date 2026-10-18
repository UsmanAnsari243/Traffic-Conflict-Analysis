"""CLI: train the risk model on some scenes, pick the threshold on others, save both."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traffic_conflict.risk.scorer import MLScorer

ap = argparse.ArgumentParser()
ap.add_argument("--features", default="data/processed/features/features.parquet")
ap.add_argument("--val-scenes", nargs="+", required=True)
ap.add_argument("--test-scenes", nargs="+", required=True)
ap.add_argument("--out", default="models/risk/gbm.joblib")
args = ap.parse_args()

f = pd.read_parquet(args.features)
held_out = args.val_scenes + args.test_scenes
train, val = f[~f.scene_id.isin(held_out)], f[f.scene_id.isin(args.val_scenes)]
scorer = MLScorer().fit(train)

p, r, thr = precision_recall_curve(val.label, scorer.score(val))
f1 = 2 * p * r / (p + r + 1e-9)
best = float(thr[np.argmax(f1[:-1])])
scorer.save(args.out)
json.dump({"threshold": best, "val_f1": float(f1[:-1].max()),
           "test_scenes": args.test_scenes}, open(Path(args.out).with_suffix(".json"), "w"), indent=2)
print(f"saved {args.out}; best threshold {best:.1f} (val F1 {f1[:-1].max():.2f})")
