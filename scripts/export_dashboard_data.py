"""Export all dashboard computations to a single JSON the static frontend reads.

This is the only contract between the Python pipeline and the HTML/CSS/JS Web Studio
for the held-out simulation baseline, so the frontend ships pre-computed numbers cleanly.

Run:  python scripts/export_dashboard_data.py
Out:  frontend/data/dashboard.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

sys.path.insert(0, str(ROOT / "src"))
from traffic_conflict.risk.manifest import verify_auxiliary_results
from traffic_conflict.utils.config import default_path, get

DEST = default_path("dashboard_json", "frontend/data/dashboard.json") or (ROOT / "frontend" / "data" / "dashboard.json")

TTC_DANGER = get("risk", "baseline", "ttc_threshold_s", default=1.5)
_levels = get("risk", "risk_levels", default={"low": 0.10, "medium": 0.30, "high": 0.60})
LEVEL_CUTS = {"medium": round(100 * _levels["medium"]), "high": round(100 * _levels["high"])}
TYPE_NAMES = {
    "crossing": "Crossing",
    "head_on": "Head-on",
    "rear_end": "Rear-end",
    "unsafe_lane_merge": "Unsafe lane merge",
    "vru_crossing": "VRU Crossing",
    "vru_right_hook": "VRU Right Hook",
    "vru_merge": "VRU Merge",
    "vru_rear_end": "VRU Rear-end",
    "vru_head_on": "VRU Head-on",
}
FACTOR_NAMES = {
    "ttc_capped": "Short time to collision", "closing_speed": "High closing speed",
    "distance": "Small gap", "max_decel": "Hard braking", "lateral_closing": "Sideways cut-in",
    "rel_speed": "Large speed difference", "heading_diff": "Conflicting directions",
    "speed_max": "High speed", "abs_lat": "Lateral offset", "density": "Dense traffic",
    "in_zone": "Inside the junction",
    "ttc_obb_capped": "Oriented bounding-box TTC", "drac": "Required deceleration (DRAC)",
    "psd": "Stopping distance margin (PSD)", "vru_involved": "VRU involvement",
    "dttc_dt": "TTC closure rate", "accel_min": "Peak braking", "closing_trend": "Closure acceleration",
}


# ---------- helpers ----------
def rnd(x, n=2):
    """JSON-safe round: NaN/inf -> None, numpy -> python."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return x
    if not math.isfinite(x):
        return None
    return round(x, n)


def build_evidence(eval_dir: Path | None = None) -> dict | None:
    """Evaluation tables (held-out scenes, SUMO ground truth) so the frontend can show how well the model works."""
    res = Path(eval_dir) if eval_dir is not None else (default_path("evaluation_results", "evaluation/results") or (ROOT / "evaluation" / "results"))
    models_risk_dir = default_path("models_risk", "models/risk") or (ROOT / "models" / "risk")
    if not (res / "event_level_vs_sumo.csv").exists():
        return None

    def table(name, index_name):
        p = res / name
        if not p.exists():
            return []
        df = pd.read_csv(p)
        df = df.rename(columns={df.columns[0]: index_name})
        return [{k: (rnd(v, 3) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in r.items()}
                for r in df.to_dict("records")]

    shap_rows = table("shap_global.csv", "feature")
    for r in shap_rows:
        r["name"] = FACTOR_NAMES.get(r["feature"], r["feature"])

    def _read_model_meta(meta_path: Path) -> dict:
        if not meta_path.is_file():
            return {}
        try:
            raw_m = json.loads(meta_path.read_text(encoding="utf-8"))
            return {
                "license": raw_m.get("license"),
                "backend": raw_m.get("backend"),
                "label": raw_m.get("label"),
                "features": len(raw_m.get("feature_cols") or []),
                "train_scenes": len(raw_m.get("train_scenes") or []),
                "val_scenes": len(raw_m.get("val_scenes") or []),
                "test_scenes": len(raw_m.get("test_scenes") or []),
                "train_rows": raw_m.get("train_rows"),
                "is_synthetic_only": raw_m.get("is_synthetic_only", True),
                "data_provenance": raw_m.get("data_provenance"),
                "training_run_id": raw_m.get("training_run_id"),
                "dataset_manifest_sha256": raw_m.get("dataset_manifest_sha256"),
                "threshold": rnd(raw_m.get("threshold"), 2),
                "val_f1": rnd(raw_m.get("val_f1"), 3),
                "artifact_sha256": raw_m.get("artifact_sha256"),
                "metrics": raw_m.get("metrics"),
            }
        except ValueError:
            return {}

    model_meta = _read_model_meta(models_risk_dir / "gbm.json")
    pt_model_meta = _read_model_meta(models_risk_dir / "mlp_gpu.json")

    comp_metrics = {}
    evaluation_run = None
    cm_raw: dict = {}
    cm_p = res / "comprehensive_metrics.json"
    if cm_p.is_file():
        try:
            cm_raw = json.loads(cm_p.read_text(encoding="utf-8"))
            evaluation_run = cm_raw.get("evaluation_run") or {}
            expected_results = evaluation_run.get("results_sha256") or {}
            result_hashes_match = bool(expected_results) and all(
                sha256_file(res / name) == expected_hash
                for name, expected_hash in expected_results.items()
            )
            model_path = models_risk_dir / "gbm.joblib"
            actual_model_sha = sha256_file(model_path)
            metadata_model_sha = model_meta.get("artifact_sha256")
            evaluation_model_sha = evaluation_run.get("model_sha256")
            model_hashes_match = bool(
                actual_model_sha
                and metadata_model_sha
                and evaluation_model_sha
                and actual_model_sha == metadata_model_sha == evaluation_model_sha
            )
            manifest_path = ROOT / "data" / "manifests" / "dataset_manifest.json"
            manifest_sha = sha256_file(manifest_path)
            manifest_hashes_match = bool(
                manifest_sha
                and manifest_sha == model_meta.get("dataset_manifest_sha256")
                and manifest_sha == evaluation_run.get("dataset_manifest_sha256")
            )
            evaluation_run["export_integrity"] = {
                "model_hashes_match": model_hashes_match,
                "dataset_manifest_hashes_match": manifest_hashes_match,
                "result_hashes_match": result_hashes_match,
                "pairing_status": "matched" if model_hashes_match and manifest_hashes_match and result_hashes_match else "unverified",
                "checks": "model binary + train metadata + evaluation record; dataset manifest; evaluation CSVs",
            }
            sumo_m = (cm_raw.get("models") or {}).get("ML risk score (trained on SUMO label)", {})
            if "sumo_ssm_label_eval" in sumo_m:
                comp_metrics["sumo_ssm"] = {
                    k: sumo_m["sumo_ssm_label_eval"].get(k)
                    for k in ("precision", "recall", "f1", "pr_auc", "roc_auc", "ece", "brier_score")
                }
                comp_metrics["per_scenario"] = sumo_m["sumo_ssm_label_eval"].get("per_scenario", {})
            if "vru_subset_ssm_eval" in sumo_m:
                comp_metrics["vru_subset"] = {
                    k: sumo_m["vru_subset_ssm_eval"].get(k)
                    for k in ("precision", "recall", "f1", "pr_auc", "roc_auc")
                }
            pt_m = (cm_raw.get("models") or {}).get("PyTorch MLP risk score (.pt)", {})
            if "sumo_ssm_label_eval" in pt_m:
                comp_metrics["pt_mlp_ssm"] = {
                    k: pt_m["sumo_ssm_label_eval"].get(k)
                    for k in ("precision", "recall", "f1", "pr_auc", "roc_auc", "ece", "brier_score")
                }
            leg_m = (cm_raw.get("models") or {}).get("Legacy synthetic baseline (archived)", {})
            if "sumo_ssm_label_eval" in leg_m:
                comp_metrics["legacy_baseline_ssm"] = {
                    k: leg_m["sumo_ssm_label_eval"].get(k)
                    for k in ("precision", "recall", "f1", "pr_auc", "roc_auc", "ece", "brier_score")
                }
        except ValueError:
            pass

    aux_provenance = verify_auxiliary_results(res, cm_raw)

    return {
        "model_meta": model_meta,
        "pt_model_meta": pt_model_meta,
        "evaluation_run": evaluation_run or {
            "model_artifact_match": "unverified",
            "notice": "Evaluation files predate run-level artifact provenance. Re-run scripts/evaluate.py to bind results to a model and dataset manifest.",
        },
        "auxiliary_results_provenance": aux_provenance,
        "comprehensive": comp_metrics,
        "event_level": table("event_level_vs_sumo.csv", "method"),
        "moment_level": table("risk_vs_baseline_sumo_labels.csv", "method"),
        "calibration": table("calibration_sumo_labels.csv", "band"),
        "models": table("model_comparison.csv", "model"),
        "ablation": table("ablation.csv", "variant"),
        "shap": shap_rows,
    }


# ---------- orchestration ----------
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=str, default=None,
                    help="Evaluation results directory (default: evaluation/results)")
    ap.add_argument("--out", type=str, default=None,
                    help="Output dashboard JSON path (default: frontend/data/dashboard.json)")
    args = ap.parse_args(argv)

    eval_dir = Path(args.eval_dir) if args.eval_dir else None
    out_path = Path(args.out) if args.out else DEST

    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_source": {
            "source_type": "real_video_workspace",
            "label": "NO REAL VIDEO LOADED — Analyze or Select a Traffic Video",
        },
        "config": {
            "ttc_danger": TTC_DANGER,
            "level_cuts": LEVEL_CUTS,
            "type_names": TYPE_NAMES,
            "factor_names": FACTOR_NAMES,
        },
        "scenes": [],
        "compare": None,
        "overview": {},
        "hotspots": {},
        "whatif": {},
        "events": {},
        "evidence": build_evidence(eval_dir=eval_dir),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dest = out_path.with_name(f".{out_path.name}.tmp")
    temp_dest.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    os.replace(temp_dest, out_path)
    size_kb = out_path.stat().st_size / 1024
    try:
        disp = out_path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        disp = out_path
    print(f"Wrote {disp}  ({size_kb:.1f} KB, clean evidence + real-video workspace shell)")


if __name__ == "__main__":
    main()
