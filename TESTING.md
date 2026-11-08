# How to test this project

This guide takes you from a fresh clone to a working dashboard. Follow the parts in order. Run every command from the repo root (the folder that contains `README.md`).

> **Important:** data, trained models and outputs are **not in git** (see `.gitignore`), so a fresh clone has none of them. Steps 3 to 5 regenerate them on your machine.

## 1. Set up (once)

You need **Python 3.11 to 3.13** and git. You don't need a separate SUMO install: it comes through pip.

```bash
git clone https://github.com/UsmanAnsari243/Traffic-Conflict-Analysis.git
cd Traffic-Conflict-Analysis
python -m venv .venv
```

Activate the environment. You must do this in **every new terminal**:

| OS / shell | Command |
|---|---|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows cmd | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

```bash
pip install -r requirements.txt
```

The install is large (PyTorch, SUMO, ultralytics), so it can take several minutes.

**VS Code users:** press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, then pick the `.venv` one. If you see `ModuleNotFoundError: No module named 'cv2'`, you are running the system Python instead of the `.venv` one.

## 2. Unit tests

```bash
  pytest -q
```

**Expected:** `18 passed`. GitHub Actions also runs these tests on every push and pull request (see the **Actions** tab).

## 3. Generate simulation data

This step builds the 4 SUMO scenarios, then runs each one with seeds 1, 2 and 3.

**macOS / Linux / Git Bash:**
```bash
python scripts/build_scenarios.py
for sc in safe_interaction potentially_dangerous near_miss after_intervention; do
  for s in 1 2 3; do python scripts/run_simulation.py --scenario $sc --seed $s --no-analyse; done
done
```

**Windows PowerShell:**
```powershell
python scripts/build_scenarios.py
foreach ($sc in "safe_interaction","potentially_dangerous","near_miss","after_intervention") {
  foreach ($s in 1,2,3) { python scripts/run_simulation.py --scenario $sc --seed $s --no-analyse }
}
```

**Check:** `data/processed/trajectories/` now holds 12 CSV files, such as `near_miss_s1.csv`.

## 4. Train and evaluate the risk model

These commands are the same on every OS. In PowerShell, put each command on one line instead of using `\` line breaks.

```bash
python scripts/build_dataset.py
python scripts/train_risk.py --val-scenes safe_interaction_s2 potentially_dangerous_s2 near_miss_s2 after_intervention_s2 --test-scenes safe_interaction_s3 potentially_dangerous_s3 near_miss_s3 after_intervention_s3
python scripts/evaluate.py
```

**Check:**
- `data/processed/features/features.parquet` and `models/risk/gbm.joblib` exist.
- `evaluation/results/risk_vs_baseline.csv` was rewritten.

**Reference results** (from the committed version of that file):

| Method | Precision | Recall | F1 |
|---|---|---|---|
| Baseline: TTC < 1.5 s | 0.789 | 0.261 | 0.393 |
| Rule-based score ≥ 60 | 0.642 | 0.349 | 0.452 |
| ML risk score | 0.619 | 0.519 | 0.565 |

Your numbers should be the same or very close. Use `git diff evaluation/results/` to compare. What matters is that the **ML risk score has the highest recall and F1**.

`evaluation/results/calibration.csv` should also show `conflict_rate` going up as the risk band goes up, from about 0.004 in the lowest band to about 0.87 in the highest.

## 5. Demo scenes and dashboard

This step runs the full analysis (events, explanations, counterfactuals) on seed 7, the scenes the dashboard shows. It needs the model from step 4.

**macOS / Linux / Git Bash:**
```bash
for sc in safe_interaction potentially_dangerous near_miss after_intervention; do
  python scripts/run_simulation.py --scenario $sc --seed 7
done
```

**Windows PowerShell:**
```powershell
foreach ($sc in "safe_interaction","potentially_dangerous","near_miss","after_intervention") {
  python scripts/run_simulation.py --scenario $sc --seed 7
}
```

**Check:** each folder `outputs/<scenario>_s7/` contains `events.csv`, `counterfactuals.csv`, `trajectories.csv` and `pairs.parquet`.

Then start the dashboard:

```bash
streamlit run dashboard/app.py
```

It opens at http://localhost:8501. Click through the pages (Video Analysis, Simulation Scenarios, Counterfactuals, Hotspots):
- [ ] Each page loads without a red error box.
- [ ] `near_miss_s7` shows far more conflict events than `safe_interaction_s7` (reference run: about 281 vs 29).
- [ ] `after_intervention_s7` shows fewer events than `near_miss_s7` (reference run: about 231 vs 281).

## 6. Video pipeline (optional, needs footage)

Skip this step until we have junction videos. Videos are not in git, so you need to get the file from the team and put it in `data/raw/videos/`.

```bash
python scripts/download_weights.py
python scripts/calibrate.py --video data/raw/videos/junction1.mp4 --out configs/calib_junction1.json
python scripts/run_video.py --video data/raw/videos/junction1.mp4 --calib configs/calib_junction1.json
```

To calibrate: a window opens on the first frame. Click 4 or more points on the road surface (lane-marking corners work best), press `q`, then type each point's real-world `x y` in metres. Aim for a reprojection error under 0.5 m.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'cv2'` (or another package) | The `.venv` isn't active, or VS Code is using a different interpreter. See step 1. |
| `Could not read a frame from ...mp4` | The video file is missing or has the wrong path. See step 6. |
| `FileNotFoundError` for `features.parquet` or `gbm.joblib` | You skipped a step. Run steps 3, 4 and 5 in order. |
| Dashboard shows "no data" or a missing `events.csv` | Run step 5 first, and launch Streamlit from the repo root. |
| PowerShell won't run `Activate.ps1` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. |

## Reporting a problem

Open a GitHub issue, or message the team, with:
1. The exact command you ran.
2. The full error output.
3. Your OS and `python --version`.
