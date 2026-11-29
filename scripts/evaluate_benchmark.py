"""Run academic benchmark evaluation on standardized trajectory scenarios.

Evaluates the ML Risk Model against safety baselines (TTC, PET) on standardized benchmark
trajectories, measuring Detection Recall, Lead Time (Early Warning), and Peak Risk.

Run:
  python scripts/evaluate_benchmark.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.risk.features import add_features
from traffic_conflict.risk.scorer import MLScorer, kinematic_adjust, rule_score
from traffic_conflict.trajectory.benchmark_adapter import generate_benchmark_suite


def evaluate_benchmark(
    model_path: str | Path = "models/risk/gbm.joblib",
    benchmark_dir: str | Path | None = None,
    out_csv: str | Path | None = None,
):
    print("\n" + "=" * 70)
    print("  CANONICAL SYNTHETIC KINEMATIC VERIFICATION SUITE (BENCHMARK ADAPTER)  ")
    print("  Provenance: synthetic_analytical_benchmark")
    print("=" * 70 + "\n")

    # 1. Generate/Load Canonical Synthetic Kinematic Verification Scenarios
    suite = generate_benchmark_suite(Path(benchmark_dir) if benchmark_dir is not None else ROOT / "data/processed/benchmark")
    print(f"Loaded {len(suite)} canonical synthetic verification scenarios (provenance=synthetic_analytical_benchmark).")

    # 2. Load ML Scorer
    ml_scorer = None
    if Path(model_path).exists():
        ml_scorer = MLScorer.load(model_path)
        print(f"Loaded ML Risk Scorer from {model_path}")
    else:
        print("ML model not found, falling back to rule-based scoring.")

    results = []

    for name, (traj, gt) in suite.items():
        print(f"\nEvaluating: [{name}] ({len(traj)} trajectory rows)...")

        # Build interaction pairs & features
        pairs = build_pairs(traj)
        feats = add_features(pairs)

        # Compute Rule-based Risk Score
        feats["risk_rule"] = rule_score(feats)

        # Compute ML Risk Score (with kinematic plausibility gate for real-world/non-SUMO trajectories)
        if ml_scorer is not None:
            feats["risk_ml_raw"] = ml_scorer.score(feats)
            feats["risk_ml"] = kinematic_adjust(feats, feats["risk_ml_raw"])
        else:
            feats["risk_ml_raw"] = feats["risk_rule"]
            feats["risk_ml"] = kinematic_adjust(feats, feats["risk_rule"])

        # Baseline: TTC < 1.5s
        feats["baseline_ttc"] = (feats["ttc"] < 1.5) & (feats["closing_speed"] > 0.5)

        for _, g in gt.iterrows():
            t_crit = g["t_crit"]
            pair_rows = feats.sort_values("t")

            # Look in the 5 seconds leading to the critical moment
            window = pair_rows[(pair_rows.t >= t_crit - 5.0) & (pair_rows.t <= t_crit)]

            # ML Model Alert (threshold = 33%)
            ml_alerts = window[window.risk_ml >= 33.0]
            ml_caught = len(ml_alerts) > 0
            ml_first_t = ml_alerts.t.min() if ml_caught else None
            ml_lead = round(t_crit - ml_first_t, 2) if ml_caught else 0.0

            # Baseline TTC Alert
            base_alerts = window[window.baseline_ttc]
            base_caught = len(base_alerts) > 0
            base_first_t = base_alerts.t.min() if base_caught else None
            base_lead = round(t_crit - base_first_t, 2) if base_caught else 0.0

            results.append({
                "scenario": name,
                "provenance": "synthetic_analytical_benchmark",
                "conflict_type": g["type"],
                "t_critical": t_crit,
                "min_ttc": g["min_ttc"],
                "peak_risk_ml": round(float(window.risk_ml.max()), 1),
                "ml_caught": ml_caught,
                "ml_lead_time_s": ml_lead,
                "baseline_caught": base_caught,
                "baseline_lead_time_s": base_lead,
                "early_warning_gain_s": round(ml_lead - base_lead, 2),
            })

    res_df = pd.DataFrame(results)
    out_path = Path(out_csv) if out_csv is not None else ROOT / "evaluation/results/benchmark_comparison.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_path, index=False)

    print("\n" + "-" * 75)
    print("  BENCHMARK EVALUATION SUMMARY TABLE")
    print("-" * 75)
    for r in results:
        print(
            f"Scenario: {r['scenario']:<30} | Type: {r['conflict_type']:<10}\n"
            f"  - Ground-Truth Impact Time : t = {r['t_critical']} s (Min TTC: {r['min_ttc']} s)\n"
            f"  - ML Risk Model Peak Score : {r['peak_risk_ml']}%  (Caught: {r['ml_caught']})\n"
            f"  - ML Early Warning Lead    : {r['ml_lead_time_s']} s before critical point\n"
            f"  - Baseline (TTC < 1.5s)    : {r['baseline_lead_time_s']} s lead time\n"
            f"  - Early Warning Advantage  : +{r['early_warning_gain_s']} s earlier warning by ML\n"
        )

    rel_out = out_path.relative_to(ROOT) if out_path.resolve().is_relative_to(ROOT.resolve()) else out_path
    print(f"Results successfully saved to: {rel_out}")
    return res_df


if __name__ == "__main__":
    evaluate_benchmark()
