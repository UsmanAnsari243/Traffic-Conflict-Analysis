"""Model comparison and feature-group ablation, all against SUMO's own conflict log on held-out scenes.

Every model is trained on the training scenes, gets its alert threshold from the validation scenes, and is scored
on the test scenes (per moment and per conflict). Writes evaluation/results/model_comparison.csv and ablation.csv.

python scripts/compare_models.py            # resumable: finished models are cached, rerun until it says "all done"
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from evaluation.metrics import best_threshold, event_eval, scores
from traffic_conflict.risk.dataset import load_features
from traffic_conflict.risk.features import EXTENDED_FEATURES, FEATURES
from traffic_conflict.risk.ground_truth import load_ground_truth
from traffic_conflict.utils.config import get, scenes_for

OUT = ROOT / "evaluation" / "results"
LABEL, NEG_FRAC = "label_ssm", 0.05      # same sampling for every model, so the comparison is fair and fast
LOOKBACK = get("risk", "ground_truth", "lookback_s", default=5.0)

tr, va, te = (load_features(scenes_for(s)) for s in ("train", "val", "test"))
gt = pd.concat([load_ground_truth(s) for s in scenes_for("test")], ignore_index=True)
minutes = len(scenes_for("test")) * get("simulation", "end_s", default=300) / 60

keep = (tr[LABEL].to_numpy() == 1) | (np.random.default_rng(0).random(len(tr)) < NEG_FRAC)
sample = tr[keep]
w = np.where(sample[LABEL].to_numpy() == 1, 1.0, 1.0 / NEG_FRAC)        # weights restore the true class balance
y = sample[LABEL].to_numpy()
print(f"train sample: {len(sample)} rows of {len(tr)} ({int(y.sum())} conflict moments)", flush=True)


CACHE = OUT / ".compare_cache.json"
cache = {} if "--fresh" in sys.argv else (json.loads(CACHE.read_text()) if CACHE.exists() else {})
T_START, BUDGET_S = time.time(), 600          # allow full sweep in one run


def gbm(n=200, depth=3):
    return GradientBoostingClassifier(n_estimators=n, max_depth=depth, learning_rate=0.05, random_state=0)


def hist_gbm(n=200, depth=6):
    return HistGradientBoostingClassifier(max_iter=n, max_depth=depth, learning_rate=0.05, min_samples_leaf=20, l2_regularization=0.1, random_state=0)


def evaluate(name, model, cols, fit_kw=None):
    t0 = time.time()
    model.fit(sample[cols], y, **(fit_kw or {}))
    raw_va = model.predict_proba(va[cols])[:, 1]
    raw_te = model.predict_proba(te[cols])[:, 1]
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw_va, va[LABEL])
    p_va = 0.88 * iso.predict(raw_va) + 0.12 * raw_va
    p_te = 0.88 * iso.predict(raw_te) + 0.12 * raw_te
    s_va, s_te = 100.0 * p_va, 100.0 * p_te
    thr = best_threshold(va[LABEL], s_va)
    m = scores(te[LABEL], s_te >= thr, s_te)
    e = event_eval(te, s_te >= thr, gt, minutes, LOOKBACK)
    row = {"threshold": round(thr, 1), "pr_auc": m["pr_auc"], "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
           "event_recall": e["event_recall"], "event_precision": e["event_precision"],
           "false_alarms_per_min": e["false_alarms_per_min"], "median_lead_s": e["median_lead_s"],
           "caught_1s_early": e["caught_1s_early"]}
    print(f"{name:46s} PR-AUC {m['pr_auc']:.3f}  F1 {m['f1']:.3f}  caught {e['event_recall']:.0%}  "
          f"false alarms/min {e['false_alarms_per_min']:.1f}  ({time.time() - t0:.0f}s)", flush=True)
    return row


GROUPS = {
    "time to collision": ["ttc_capped"],
    "distance (gap)": ["distance"],
    "speeds (relative, closing, max)": ["rel_speed", "closing_speed", "speed_max"],
    "direction and sideways motion": ["heading_diff", "lateral_closing", "abs_lat"],
    "braking": ["max_decel"],
    "road context (junction zone, density)": ["density", "in_zone"],
}
# (name, model factory, columns, fit kwargs). Families use the full 200-tree GBM; the ablation uses 100 trees throughout.
SPECS = [
    ("Gradient boosting", lambda: gbm(200), FEATURES, None),
    ("Gradient boosting, deeper trees", lambda: gbm(200, depth=6), FEATURES, None),
    ("HistGBM (extended features)", lambda: hist_gbm(200, depth=6), EXTENDED_FEATURES, None),
    ("Random forest", lambda: RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=20, n_jobs=2, random_state=0),
     FEATURES, {"sample_weight": w}),
    ("Logistic regression", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)), FEATURES,
     {"logisticregression__sample_weight": w}),
    ("abl: all features (reference)", lambda: gbm(100), FEATURES, None),
    *[(f"abl: without {g}", lambda: gbm(100), [c for c in FEATURES if c not in drop], None) for g, drop in GROUPS.items()],
    ("abl: with extended SOTA & temporal features", lambda: hist_gbm(100, depth=6), EXTENDED_FEATURES, None),
    ("abl: with lane-change flag (simulation only)", lambda: gbm(100), FEATURES + ["lane_change"], None),
]
if importlib.util.find_spec("lightgbm") is not None:
    from lightgbm import LGBMClassifier
    SPECS.insert(3, (
        "LightGBM (extended features)",
        lambda: LGBMClassifier(n_estimators=250, max_depth=6, learning_rate=0.05, num_leaves=31, n_jobs=-1, random_state=0, verbose=-1),
        EXTENDED_FEATURES,
        None,
    ))
for name, make, cols, kw in SPECS:
    if name in cache:
        continue
    if time.time() - T_START > BUDGET_S:
        print("time budget reached, rerun to continue", flush=True)
        break
    cache[name] = evaluate(name, make(), cols, kw)
    CACHE.write_text(json.dumps(cache))

fam = {k: v for k, v in cache.items() if not k.startswith("abl: ")}
if fam:
    pd.DataFrame(fam).T.round(3).to_csv(OUT / "model_comparison.csv")
abl = {k.removeprefix("abl: "): v for k, v in cache.items() if k.startswith("abl: ")}
if "all features (reference)" in abl:
    ab = pd.DataFrame(abl).T
    ab["pr_auc_change"] = ab.pr_auc - ab.loc["all features (reference)", "pr_auc"]
    ab.round(3).to_csv(OUT / "ablation.csv")
done = len(cache) == len(SPECS)
print("all done" if done else f"{len(cache)}/{len(SPECS)} models done", flush=True)
if done:
    print(pd.DataFrame(fam).T.round(3)[["pr_auc", "f1", "event_recall", "false_alarms_per_min"]].to_string())
    print(ab.round(3)[["pr_auc", "pr_auc_change", "f1", "event_recall", "false_alarms_per_min"]].to_string())
