"""Computes precision, recall, F1, false-positive rate vs the TTC/PET baseline on held-out scenes."""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from evaluation.baselines.ttc_pet_baseline import ttc_baseline
from traffic_conflict.risk.scorer import MLScorer, rule_score


def scores(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
            "fpr": fp / max(fp + tn, 1), "tp": tp, "fp": fp, "fn": fn}


meta = json.load(open("models/risk/gbm.json"))
f = pd.read_parquet("data/processed/features/features.parquet")
te = f[f.scene_id.isin(meta["test_scenes"])].copy()
te["risk"] = MLScorer.load("models/risk/gbm.joblib").score(te)

rows = {
    "Baseline: TTC now < 1.5 s": scores(te.label, ttc_baseline(te)),
    "Rule-based score >= 60": scores(te.label, rule_score(te) >= 60),
    "ML risk score": scores(te.label, te.risk >= meta["threshold"]),
}
early = te[(te.label == 1) & (te.ttc >= 1.5)]      # conflicts the baseline cannot see yet
table = pd.DataFrame(rows).T.round(3)
print(table.to_string())
bands = pd.cut(te.risk, [0, 10, 30, 60, 80, 100.01], include_lowest=True)
calib = te.groupby(bands, observed=True).label.agg(moments="size", conflict_rate="mean").round(3)
print("\nCalibration (real conflict rate per risk band):")
print(calib.to_string())
print(f"\nEarly warnings: ML catches {(early.risk >= meta['threshold']).mean():.0%} of "
      f"{len(early)} future conflicts that TTC has not flagged yet (baseline: 0%).")
Path("evaluation/results").mkdir(parents=True, exist_ok=True)
table.to_csv("evaluation/results/risk_vs_baseline.csv")
calib.to_csv("evaluation/results/calibration.csv")
