"""Model comparison and 18-feature ablation aligned with the deployed HistGBM pipeline (--include-extra)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from evaluation.metrics import best_threshold, event_eval, scores
from traffic_conflict.risk.dataset import FEATURE_DIR, load_features
from traffic_conflict.risk.features import (
    EXTENDED_FEATURES,
    FEATURES,
    ensure_feature_columns,
)
from traffic_conflict.risk.gpu_trainer import apply_isotonic_payload
from traffic_conflict.risk.ground_truth import load_ground_truth
from traffic_conflict.risk.manifest import hash_evaluation_tables
from traffic_conflict.risk.scorer import MLScorer, _prior_shift
from traffic_conflict.simulation.sumo_runner import parse_ground_truth
from traffic_conflict.utils.config import (
    cfg,
    default_path,
    extra_train_scenes,
    get,
    scenes_for,
)

OUT = default_path("evaluation_results", "evaluation/results") or (ROOT / "evaluation" / "results")
LABEL, NEG_FRAC = "label_ssm", 0.05
LOOKBACK = get("risk", "ground_truth", "lookback_s", default=5.0)


def _extra_scenes_for(seed_key: str) -> list[str]:
    s = cfg("splits")
    extra_sc = s.get("extra_train_scenarios") or []
    extra_sd = s.get(seed_key) or []
    return [f"{sc}_s{sd}" for sc in extra_sc for sd in extra_sd if (FEATURE_DIR / f"{sc}_s{sd}.parquet").exists()]


def _load_gt_any(sc: str) -> pd.DataFrame:
    gt = load_ground_truth(sc)
    if gt is not None:
        return gt
    ssm = ROOT / f"data/raw/simulation/{sc}.ssm.xml"
    coll = ROOT / f"data/raw/simulation/{sc}.collisions.xml"
    return parse_ground_truth(str(ssm), str(coll), sc) if ssm.exists() else pd.DataFrame()


def _discover_archived_baseline(models_dir: Path) -> Path | None:
    legacy = models_dir / "legacy_synthetic_2026_gbm.joblib"
    if legacy.is_file():
        return legacy
    prevs = sorted(models_dir.glob("gbm_previous_*.joblib"))
    return prevs[-1] if prevs else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-extra", action=argparse.BooleanOptionalAction, default=True,
                    help="Evaluate across all 7 topologies (4 base + 3 extra) matching deployed gbm.joblib")
    ap.add_argument("--fresh", action="store_true", help="Ignore .compare_cache.json and recompute all models")
    ap.add_argument("--out-dir", type=str, default=None,
                    help="Directory to write comparison/ablation CSVs and update comprehensive_metrics.json (default: evaluation/results)")
    ap.add_argument("--pt-model", type=Path, default=None, help="Optional PyTorch .pt risk model to compare")
    ap.add_argument("--baseline-model", type=Path, default=None, help="Optional archived legacy baseline model to compare")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir else OUT
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_scenes = list(scenes_for("train"))
    va_scenes = list(scenes_for("val"))
    te_scenes = list(scenes_for("test"))
    if args.include_extra:
        tr_scenes += [s for s in extra_train_scenes() if (FEATURE_DIR / f"{s}.parquet").exists()]
        va_scenes += _extra_scenes_for("extra_val_seeds")
        te_scenes += _extra_scenes_for("extra_test_seeds")

    tr = ensure_feature_columns(load_features(tr_scenes), EXTENDED_FEATURES, copy=False)
    va = ensure_feature_columns(load_features(va_scenes), EXTENDED_FEATURES, copy=False)
    te = ensure_feature_columns(load_features(te_scenes), EXTENDED_FEATURES, copy=False)
    gt = pd.concat([_load_gt_any(s) for s in te_scenes], ignore_index=True)
    minutes = len(te_scenes) * get("simulation", "end_s", default=300) / 60

    is_pos = tr[LABEL].to_numpy() == 1
    n_neg_tot = int((~is_pos).sum())
    keep = is_pos | (np.random.default_rng(0).random(len(tr)) < NEG_FRAC)
    neg_keep_rate = float(int((keep & ~is_pos).sum()) / max(n_neg_tot, 1)) if n_neg_tot > 0 else 1.0
    sample = tr[keep]
    w = np.where(sample[LABEL].to_numpy() == 1, 1.0, 1.0 / max(neg_keep_rate, 1e-6))
    y = sample[LABEL].to_numpy()
    print(f"train sample: {len(sample):,} / {len(tr):,} rows ({int(y.sum()):,} conflict moments) across {len(tr_scenes)} scenes", flush=True)

    CACHE = out_dir / ".compare_cache.json"
    cache = {} if args.fresh else (json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {})
    T_START, BUDGET_S = time.time(), 900

    def gbm(n=150, depth=4):
        return GradientBoostingClassifier(n_estimators=n, max_depth=depth, learning_rate=0.05, random_state=0)

    def hist_gbm(n=200, depth=6):
        return HistGradientBoostingClassifier(max_iter=n, max_depth=depth, learning_rate=0.05, min_samples_leaf=20, l2_regularization=0.1, random_state=0)

    def evaluate_spec(name, model, cols, fit_kw=None, weighted=False):
        t0 = time.time()
        model.fit(sample[cols], y, **(fit_kw or {}))
        raw_va = model.predict_proba(va[cols])[:, 1]
        raw_te = model.predict_proba(te[cols])[:, 1]
        if not weighted:
            raw_va = _prior_shift(raw_va, neg_keep_rate)
            raw_te = _prior_shift(raw_te, neg_keep_rate)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw_va, va[LABEL])
        p_va = 0.88 * iso.predict(raw_va) + 0.12 * raw_va
        p_te = 0.88 * iso.predict(raw_te) + 0.12 * raw_te
        s_va, s_te = 100.0 * p_va, 100.0 * p_te
        thr = best_threshold(va[LABEL], s_va)
        m = scores(te[LABEL], s_te >= thr, s_te)
        e = event_eval(te, s_te >= thr, gt, minutes, LOOKBACK)
        row = {
            "threshold": round(thr, 1),
            "pr_auc": m["pr_auc"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "event_recall": e["event_recall"],
            "event_precision": e["event_precision"],
            "false_alarms_per_min": e["false_alarms_per_min"],
            "median_lead_s": e["median_lead_s"],
            "caught_1s_early": e["caught_1s_early"],
        }
        print(f"{name:48s} PR-AUC {m['pr_auc']:.3f}  F1 {m['f1']:.3f}  caught {e['event_recall']:.0%}  "
              f"FA/min {e['false_alarms_per_min']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
        return row

    def evaluate_deployed_model(name: str, model_path: Path):
        t0 = time.time()
        scorer = MLScorer.load(model_path)
        cols = scorer.feature_cols
        raw_va = scorer._raw_proba(va)
        raw_te = scorer._raw_proba(te)
        if scorer.iso is not None:
            p_va = 0.88 * apply_isotonic_payload(scorer.iso, raw_va) + 0.12 * raw_va
            p_te = 0.88 * apply_isotonic_payload(scorer.iso, raw_te) + 0.12 * raw_te
        else:
            p_va, p_te = raw_va, raw_te
        s_va, s_te = np.clip(100.0 * p_va, 0.0, 100.0), np.clip(100.0 * p_te, 0.0, 100.0)
        thr = best_threshold(va[LABEL], s_va)
        m = scores(te[LABEL], s_te >= thr, s_te)
        e = event_eval(te, s_te >= thr, gt, minutes, LOOKBACK)
        row = {
            "threshold": round(thr, 1),
            "pr_auc": m["pr_auc"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "event_recall": e["event_recall"],
            "event_precision": e["event_precision"],
            "false_alarms_per_min": e["false_alarms_per_min"],
            "median_lead_s": e["median_lead_s"],
            "caught_1s_early": e["caught_1s_early"],
        }
        print(f"{name:48s} PR-AUC {m['pr_auc']:.3f}  F1 {m['f1']:.3f}  caught {e['event_recall']:.0%}  "
              f"FA/min {e['false_alarms_per_min']:.2f}  ({time.time() - t0:.0f}s) [deployed {len(cols)}-feature artifact]", flush=True)
        return row

    GROUPS_EXT = {
        "time to collision (1D & OBB)": ["ttc_capped", "ttc_obb_capped"],
        "distance (gap)": ["distance"],
        "speeds & braking demand": ["rel_speed", "closing_speed", "speed_max", "drac", "psd", "max_decel", "accel_min"],
        "direction and sideways motion": ["heading_diff", "lateral_closing", "abs_lat"],
        "temporal derivatives": ["dttc_dt", "closing_trend"],
        "road context (zone, density) & VRU": ["density", "in_zone", "vru_involved"],
    }

    models_risk_dir = default_path("models_risk", "models/risk") or (ROOT / "models/risk")
    DEPLOYED_NAME = "HistGBM (deployed 18-feature model)"
    DEPLOYED_PATH = models_risk_dir / "gbm.joblib"
    PT_NAME = "PyTorch TabularRiskMLP (.pt)"
    PT_PATH = args.pt_model or (models_risk_dir / "mlp_gpu.pt")
    BASELINE_NAME = "Legacy synthetic baseline (archived)"
    BASELINE_PATH = args.baseline_model or _discover_archived_baseline(models_risk_dir)

    SPECS = [
        (DEPLOYED_NAME, lambda: hist_gbm(200, depth=6), EXTENDED_FEATURES, None, False),
        ("Gradient boosting (base 11 features)", lambda: gbm(150, depth=3), FEATURES, None, False),
        ("Random forest (18 features)", lambda: RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=20, n_jobs=2, random_state=0),
         EXTENDED_FEATURES, {"sample_weight": w}, True),
        ("Logistic regression (18 features)", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)), EXTENDED_FEATURES,
         {"logisticregression__sample_weight": w}, True),
        ("abl: all features (reference)", lambda: hist_gbm(150, depth=6), EXTENDED_FEATURES, None, False),
        *[(f"abl: without {g}", lambda: hist_gbm(150, depth=6), [c for c in EXTENDED_FEATURES if c not in drop], None, False) for g, drop in GROUPS_EXT.items()],
        ("abl: base 11 features only", lambda: hist_gbm(150, depth=6), FEATURES, None, False),
    ]
    if importlib.util.find_spec("lightgbm") is not None:
        from lightgbm import LGBMClassifier
        SPECS.insert(1, (
            "LightGBM (18 features)",
            lambda: LGBMClassifier(n_estimators=250, max_depth=6, learning_rate=0.05, num_leaves=31, n_jobs=-1, random_state=0, verbose=-1),
            EXTENDED_FEATURES, None, False,
        ))

    if DEPLOYED_PATH.is_file():
        cache[DEPLOYED_NAME] = evaluate_deployed_model(DEPLOYED_NAME, DEPLOYED_PATH)
        CACHE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    if PT_PATH is not None and PT_PATH.is_file():
        cache[PT_NAME] = evaluate_deployed_model(PT_NAME, PT_PATH)
        CACHE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    if BASELINE_PATH is not None and BASELINE_PATH.is_file():
        cache[BASELINE_NAME] = evaluate_deployed_model(BASELINE_NAME, BASELINE_PATH)
        CACHE.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    for name, make, cols, kw, weighted in SPECS:
        if name in cache:
            continue
        if time.time() - T_START > BUDGET_S:
            print("time budget reached, rerun to continue", flush=True)
            break
        cache[name] = evaluate_spec(name, make(), cols, kw, weighted=weighted)
        CACHE.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    fam = {k: v for k, v in cache.items() if not k.startswith("abl: ")}
    written = []
    if fam:
        pd.DataFrame(fam).T.round(3).to_csv(out_dir / "model_comparison.csv")
        written.append("model_comparison.csv")
    abl = {k.removeprefix("abl: "): v for k, v in cache.items() if k.startswith("abl: ")}
    if "all features (reference)" in abl:
        ab = pd.DataFrame(abl).T
        ab["pr_auc_change"] = ab.pr_auc - ab.loc["all features (reference)", "pr_auc"]
        ab.round(3).to_csv(out_dir / "ablation.csv")
        written.append("ablation.csv")

    aux_hashes = hash_evaluation_tables(out_dir)
    comp_path = out_dir / "comprehensive_metrics.json"
    comp_data: dict = {}
    if comp_path.is_file():
        try:
            comp_data = json.loads(comp_path.read_text(encoding="utf-8"))
        except ValueError:
            comp_data = {}
    eval_run = comp_data.setdefault("evaluation_run", {})
    # Preserve prior hashes so running a comparison cannot validate stale tables.
    eval_run.setdefault("auxiliary_results_sha256", {}).update(
        {name: aux_hashes[name] for name in written}
    )
    tmp_comp = comp_path.with_name(f".{comp_path.name}.tmp")
    tmp_comp.write_text(json.dumps(comp_data, indent=2), encoding="utf-8")
    os.replace(tmp_comp, comp_path)

    done = len(cache) == len(SPECS)
    print("all done" if done else f"{len(cache)}/{len(SPECS)} models done", flush=True)


if __name__ == "__main__":
    main()
