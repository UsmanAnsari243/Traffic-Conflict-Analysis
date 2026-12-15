"""CLI: tables and figures for the report and dashboard, from the evaluation results and the trained model.

python scripts/make_figures.py
Writes evaluation/results/shap_global.csv and PNG figures into report/figures/,
and syncs comprehensive_metrics.json["evaluation_run"]["auxiliary_results_sha256"].
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.explainability.explainer import PHRASES, global_importance
from traffic_conflict.risk.dataset import FEATURE_DIR, load_features
from traffic_conflict.risk.manifest import hash_evaluation_tables
from traffic_conflict.risk.scorer import MLScorer
from traffic_conflict.utils.config import cfg, default_path, scenes_for

RES = default_path("evaluation_results", "evaluation/results") or (ROOT / "evaluation" / "results")
FIG = default_path("report_figures", "report/figures") or (ROOT / "report" / "figures")
INK, ACCENT, GREY = "#222", "#d9a200", "#8a8a8a"


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=0.25)


def _test_scenes_with_extra(fdir: Path | None = None) -> list[str]:
    feat_root = Path(fdir) if fdir is not None else (default_path("features", "data/processed/features/scenes") or FEATURE_DIR)
    if "include_extra" in inspect.signature(scenes_for).parameters:
        cand = list(scenes_for("test", include_extra=True))
    else:
        cand = list(scenes_for("test"))
        s_cfg = cfg("splits")
        for sc in s_cfg.get("extra_train_scenarios") or []:
            for sd in s_cfg.get("extra_test_seeds") or []:
                cand.append(f"{sc}_s{sd}")
        cand = list(dict.fromkeys(cand))
    avail = [s for s in cand if (feat_root / f"{s}.parquet").exists()]
    return avail or list(scenes_for("test"))


def _sync_auxiliary_hashes(res_dir: Path) -> None:
    comp_path = res_dir / "comprehensive_metrics.json"
    if not comp_path.is_file():
        return
    try:
        comp_data = json.loads(comp_path.read_text(encoding="utf-8"))
    except ValueError:
        return
    eval_run = comp_data.setdefault("evaluation_run", {})
    eval_run["auxiliary_results_sha256"] = hash_evaluation_tables(res_dir)
    tmp_comp = comp_path.with_name(f".{comp_path.stem}.tmp{comp_path.suffix}")
    tmp_comp.write_text(json.dumps(comp_data, indent=2), encoding="utf-8")
    os.replace(tmp_comp, comp_path)


def main(argv: list[str] | None = None) -> None:
    models_risk_dir = default_path("models_risk", "models/risk") or (ROOT / "models" / "risk")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-dir", type=Path, default=RES, help="Evaluation results directory")
    ap.add_argument("--fig-dir", type=Path, default=FIG, help="Report figures output directory")
    ap.add_argument("--model", type=Path, default=models_risk_dir / "gbm.joblib", help="Trained risk model (.joblib or .pt)")
    ap.add_argument("--feature-dir", type=Path, default=None, help="Optional feature parquet directory")
    args = ap.parse_args(argv)

    res_dir = Path(args.eval_dir)
    fig_dir = Path(args.fig_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. global SHAP: which features drive the score (sample of test moments near a conflict plus random safe ones)
    scenes = _test_scenes_with_extra(args.feature_dir)
    te = load_features(scenes, feature_dir=args.feature_dir) if args.feature_dir else load_features(scenes)
    scorer = MLScorer.load(args.model)
    pos, neg = te[te.label_ssm == 1], te[te.label_ssm == 0]
    sample = pd.concat([
        pos.sample(min(len(pos), 1500), random_state=0) if len(pos) else pos,
        neg.sample(min(len(neg), 1500), random_state=0) if len(neg) else neg,
    ])
    imp = global_importance(scorer.model, sample)
    imp.rename("mean_abs_shap").round(4).to_csv(res_dir / "shap_global.csv")
    names = [PHRASES.get(k, f"{k} ({{}})").split(" (")[0].capitalize() for k in imp.index]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(names[::-1], imp.values[::-1], color=ACCENT)
    ax.set_xlabel("mean |SHAP| (log-odds): how much the feature moves the risk score")
    ax.set_title("What drives the risk score", loc="left", fontsize=12, color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "shap_global.png", dpi=160)
    plt.close(fig)

    # 2. calibration: predicted risk band vs real conflict rate
    cal_path = res_dir / "calibration_sumo_labels.csv"
    if cal_path.is_file():
        cal = pd.read_csv(cal_path)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        x = np.arange(len(cal))
        ax.bar(x, cal.conflict_rate * 100, color=ACCENT)
        midpoints = [5, 20, 45, 70, 90][: len(cal)]
        if len(midpoints) == len(cal):
            ax.plot(x, midpoints, "o--", color=GREY, label="perfect calibration (band midpoint)")
        ax.set_xticks(x, [str(b).replace("(-0.001", "[0") for b in cal.iloc[:, 0]], rotation=20, fontsize=8)
        ax.set_ylabel("real conflicts within 2 s (%)")
        ax.set_xlabel("predicted risk band")
        ax.set_title("Higher predicted risk means a higher real conflict rate", loc="left", fontsize=12, color=INK)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "calibration.png", dpi=160)
        plt.close(fig)

    # 3. event-level comparison: caught conflicts vs false alarms per minute
    ev_path = res_dir / "event_level_vs_sumo.csv"
    if ev_path.is_file():
        ev = pd.read_csv(ev_path, index_col=0)
        short = [n.replace("Baseline: ", "").replace("ML risk score (trained on SUMO label)", "ML risk score").split(" (thr")[0] for n in ev.index]
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
        y = np.arange(len(ev))
        axs[0].barh(y, ev.event_recall * 100, color=[ACCENT if "ML risk score" == s else GREY for s in short])
        axs[0].set_title("Conflicts caught (%)", loc="left", fontsize=11)
        axs[1].barh(y, ev.false_alarms_per_min, color=[ACCENT if "ML risk score" == s else GREY for s in short])
        axs[1].set_title("False alarms per minute", loc="left", fontsize=11)
        axs[0].set_yticks(y, short, fontsize=8)
        axs[0].invert_yaxis()
        for a in axs:
            style(a)
        fig.tight_layout()
        fig.savefig(fig_dir / "event_level.png", dpi=160)
        plt.close(fig)

    _sync_auxiliary_hashes(res_dir)
    print("wrote", res_dir / "shap_global.csv", "and figures in", fig_dir)
    print(imp.round(3).to_string())


if __name__ == "__main__":
    main()
