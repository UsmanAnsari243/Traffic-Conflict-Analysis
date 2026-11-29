"""CLI: tables and figures for the report and dashboard, from the evaluation results and the trained model.

python scripts/make_figures.py
Writes evaluation/results/shap_global.csv and PNG figures into report/figures/.
"""
import inspect
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from traffic_conflict.explainability.explainer import PHRASES, global_importance
from traffic_conflict.risk.dataset import FEATURE_DIR, load_features
from traffic_conflict.risk.scorer import MLScorer
from traffic_conflict.utils.config import cfg, scenes_for

RES, FIG = ROOT / "evaluation" / "results", ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, ACCENT, GREY = "#222", "#d9a200", "#8a8a8a"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=0.25)


def _test_scenes_with_extra() -> list[str]:
    if "include_extra" in inspect.signature(scenes_for).parameters:
        cand = list(scenes_for("test", include_extra=True))
    else:
        cand = list(scenes_for("test"))
        s_cfg = cfg("splits")
        for sc in s_cfg.get("extra_train_scenarios") or []:
            for sd in s_cfg.get("extra_test_seeds") or []:
                cand.append(f"{sc}_s{sd}")
        cand = list(dict.fromkeys(cand))
    avail = [s for s in cand if (FEATURE_DIR / f"{s}.parquet").exists()]
    return avail or list(scenes_for("test"))


# 1. global SHAP: which features drive the score (sample of test moments near a conflict plus random safe ones)
te = load_features(_test_scenes_with_extra())
scorer = MLScorer.load(ROOT / "models/risk/gbm.joblib")
rng = np.random.default_rng(0)
pos, neg = te[te.label_ssm == 1], te[te.label_ssm == 0]
sample = pd.concat([pos.sample(min(len(pos), 1500), random_state=0), neg.sample(min(len(neg), 1500), random_state=0)])
imp = global_importance(scorer.model, sample)
imp.rename("mean_abs_shap").round(4).to_csv(RES / "shap_global.csv")
names = [PHRASES[k].split(" (")[0].capitalize() for k in imp.index]
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(names[::-1], imp.values[::-1], color=ACCENT)
ax.set_xlabel("mean |SHAP| (log-odds): how much the feature moves the risk score")
ax.set_title("What drives the risk score", loc="left", fontsize=12, color=INK)
style(ax)
fig.tight_layout()
fig.savefig(FIG / "shap_global.png", dpi=160)
plt.close(fig)

# 2. calibration: predicted risk band vs real conflict rate
cal = pd.read_csv(RES / "calibration_sumo_labels.csv")
fig, ax = plt.subplots(figsize=(5.5, 4))
x = np.arange(len(cal))
ax.bar(x, cal.conflict_rate * 100, color=ACCENT)
ax.plot(x, [5, 20, 45, 70, 90], "o--", color=GREY, label="perfect calibration (band midpoint)")
ax.set_xticks(x, [str(b).replace("(-0.001", "[0") for b in cal.iloc[:, 0]], rotation=20, fontsize=8)
ax.set_ylabel("real conflicts within 2 s (%)")
ax.set_xlabel("predicted risk band")
ax.set_title("Higher predicted risk means a higher real conflict rate", loc="left", fontsize=12, color=INK)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "calibration.png", dpi=160)
plt.close(fig)

# 3. event-level comparison: caught conflicts vs false alarms per minute
ev = pd.read_csv(RES / "event_level_vs_sumo.csv", index_col=0)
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
fig.savefig(FIG / "event_level.png", dpi=160)
plt.close(fig)
print("wrote", RES / "shap_global.csv", "and figures in", FIG)
print(imp.round(3).to_string())
