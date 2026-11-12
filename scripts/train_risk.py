"""CLI: train the risk model on the training scenes, pick the alert threshold on validation scenes, save both.

Scenes come from configs/splits.yaml. --label picks what 'conflict' means:
  label      TTC drops below 1.5 s within the next 2 s (computed by our code)
  label_ssm  SUMO's own surrogate-safety log flags the pair within the next 2 s (independent of our code)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traffic_conflict.risk.dataset import load_features
from traffic_conflict.risk.scorer import MLScorer
from traffic_conflict.utils.config import scenes_for

ap = argparse.ArgumentParser()
ap.add_argument("--label", default="label", choices=["label", "label_ssm"])
ap.add_argument("--out", default="models/risk/gbm.joblib")
args = ap.parse_args()

train, val = load_features(scenes_for("train")), load_features(scenes_for("val"))
train["label"], val["label"] = train[args.label], val[args.label]      # MLScorer.fit reads the 'label' column
scorer = MLScorer().fit(train).calibrate(val)       # trees on training scenes, probability scale from validation scenes

p, r, thr = precision_recall_curve(val.label, scorer.score(val))
f1 = 2 * p * r / (p + r + 1e-9)
best = float(thr[np.argmax(f1[:-1])])
scorer.save(args.out)
json.dump({"threshold": best, "val_f1": float(f1[:-1].max()), "label": args.label,
           "train_scenes": scenes_for("train"), "val_scenes": scenes_for("val"),
           "test_scenes": scenes_for("test")}, open(Path(args.out).with_suffix(".json"), "w"), indent=2)
print(f"saved {args.out}; label={args.label}; best threshold {best:.1f} (val F1 {f1[:-1].max():.2f}); "
      f"train rows {len(train)}, conflict rate {train.label.mean():.4f}")
