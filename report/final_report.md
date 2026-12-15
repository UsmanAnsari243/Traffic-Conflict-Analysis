> Update, 2026-12-15: this report describes the earlier state. The current state is in `PROJECT_STATUS.md` and `PHASE6/FINAL_REPORT_PHASE6.md`.

# AI-Driven Traffic Conflict Analysis & Surrogate Safety Assessment
## End-to-End Predictive, Explainable, and Counterfactual Pipeline for Video, Live Streams, and Simulation

**Domain:** Intelligent Transportation Systems & Computer Vision  
**Repository:** `Traffic-Conflict-Analysis`

> **Evidence scope:** Reported model metrics are against SUMO-generated held-out scenes and SUMO SSM labels, not real crash outcomes. The training metadata, dataset manifest and result files share recorded hashes. A local model binary is not tracked, so check that its SHA-256 matches `models/risk/gbm.json` before attributing these metrics to it. See `docs/project_audit.md`.

---

## Abstract
Traditional road-safety engineering relies on historical crash records — a reactive approach limited by sparse reporting and ethical delay. Surrogate Safety Measures (SSMs) offer a proactive alternative by identifying severe near-misses where collisions were narrowly avoided. However, single-threshold 1D rules such as Time-to-Collision ($\text{TTC} < 1.5\text{ s}$) miss lateral cut-ins and perpendicular crossings while firing excessive false alarms (**9.771 false alarms/min**, **37.2% event recall** on held-out testing of 7 scenarios over 4 road networks).

This repository implements an end-to-end automated platform supporting pre-recorded video, isolated multi-camera live MJPEG/RTSP streams, intersection/signal diagnostics, persistent SQLite historical analytics, and Eclipse SUMO microsimulations. Perception uses **YOLO26** (`yolo26n.pt` / `yolo26s.pt`, optional upper-horizon crop fusion and ego-mount masking) paired with **BoT-SORT (GMC)** / **ByteTrack**, tracklet stitching, and sequential display IDs. Camera geometry combines RANSAC/LMEDS 4+ point homography or vanishing-point pinhole calibration with bidirectional PyrLK visual odometry, Rauch-Tung-Striebel smoothing, and analytical uncertainty propagation (`pos_sigma_m`, `vel_sigma_mps`, `ttc_sigma_s`). Across **7 held-out synthetic SUMO test scenes** (`950,135` pair moments across `35 min`, `172` independent SUMO SSM conflicts), the isotonically calibrated 18-feature `HistGradientBoostingClassifier` achieves **77.3% event recall (133/172)**, **67.9% event precision**, **1.686 false alarms/min**, **0.6675 PR-AUC**, **0.9891 ROC-AUC**, **0.0005 ECE**, and a **1.80 s** median warning lead time, while achieving **71.4% recall / 0.611 PR-AUC** on mixed-VRU (`arterial_cross` + `highway_cutin`) encounters. Outputs include Peak-Over-Threshold Extreme Value Theory (EVT) summaries, local/global TreeSHAP explanations, IDM follower-wave counterfactual interventions, stateful multi-camera warnings, intersection movement/queue diagnostics, and an interactive **Web Studio** (`frontend/` + `src/traffic_conflict/server/`).

---

## 1. System Architecture (`docs/architecture.md`)

The codebase executes an 11-stage modular platform across real video, live streams, and SUMO trajectories, backed by `CameraManager` (`src/traffic_conflict/pipeline/`), SQLite persistence (`src/traffic_conflict/storage/db.py`), hardened API security (`src/traffic_conflict/server/security.py`), hardware/compute profiling (`src/traffic_conflict/compute/hardware.py`), and model registry management (`src/traffic_conflict/models/registry.py`):

1. **Detection (`detection/`)**: YOLO26 across 6 canonical classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`), optional upper-horizon multi-scale WBF fusion, and static cockpit/mirror rejection (`is_ego_mount_box`).
2. **Multi-Object Tracking (`tracking/`)**: Tuned BoT-SORT with camera-motion compensation (`configs/traffic_botsort.yaml`) and ByteTrack (`configs/traffic_bytetrack.yaml`), intra-frame duplicate suppression, occlusion gap stitching, and clean sequential display IDs (`#1..#N`).
3. **Geometry, Ego-Motion & Uncertainty (`trajectory/`)**: 4-point RANSAC/LMEDS homography or auto vanishing-point + Focus-of-Expansion pinhole calibration with elevated-CCTV vs. dashcam camera height bounds (`camera_mount_type` and `calibration_limitations`), bidirectional PyrLK optical odometry (`fb_err <= 2.2 px`), RTS covariance smoothing, parked-vehicle locking, and inverse-variance pinhole + orientation-aware apparent-size depth fusion.
4. **Multi-Horizon Predictor (`trajectory/predictor.py`)**: Constant-velocity, damped acceleration, CTRV yaw, and lane-constrained trajectory rollouts for proactive multi-horizon hazard projection.
5. **Pairwise Surrogate Safety (`metrics/`)**: 2D circular $\text{TTC}_{2\text{D}}$, SAT-swept oriented bounding-box $\text{TTC}_{\text{OBB}}$, acceleration-aware $\text{MTTC}$, $\text{DRAC}$, $\text{PSD}$, $\text{PET}$, collision $\Delta V$, and validity gates (`carriageway_separated`, `horizon_compressed`, `out_of_range`, `geometrically_inconsistent`, `pair_confidence`).
6. **Stateful Warning Lifecycle Engine (`pipeline/warnings.py`, `camera_manager.py`)**: Multi-camera isolated workers (`CameraManager`) paired with the warning lifecycle engine (`developing -> warning -> critical -> resolved`) enforcing persistence hysteresis and alert deduplication.
7. **Calibrated Surrogate Risk Scoring & EVT (`risk/`)**: 18-feature `HistGradientBoostingClassifier` (`models/risk/gbm.joblib`, optional LightGBM GPU backend) with isotonic calibration, `kinematic_adjust()` physical plausibility gates on video/external trajectories, and runs-method declustered POT GPD tail modeling (`evt.py`). Scores represent a **surrogate conflict score (`surrogate_conflict_score`) calibrated against SUMO SSM conflict labels**, not an empirical real-world crash probability.
8. **Intersection & Signal Intelligence (`analytics/`, ` classification/`)**: Geometric conflict taxonomy (`rear_end`, `head_on`, `crossing`, `unsafe_lane_merge`, and 5 VRU subtypes), interactive world-plane approach/crosswalk/stop-line geometry, turning movement classification, movement conflict matrices, queue/blockage proxies, and non-enforcement ROI/manual signal phase screening.
9. **Traffic Operations & Historical Trends (`analytics/`, `storage/db.py`)**: Local TreeSHAP + kinematic override explanations (`explainability/`), corridor volumes, V50/V85 speeds, car-following headways, compliance counts, and persistent SQLite historical recurrence rollups.
10. **Counterfactual Interventions (`counterfactual/`)**: Smooth cubic delay (`+1.0 s`), speed reduction (`-20%`), signal offset checks, and IDM follower-wave secondary rear-end conflict screening.
11. **Unified Web Studio & `/api/v1/*` (`server/`, `storage/db.py`, `security.py`, `compute/hardware.py`, `models/registry.py`, `frontend/`)**: Hardened REST and `/api/v1/*` endpoints, WAL-mode SQLite persistence (`data/app_state.sqlite`), path-confined model registry under `models/`, hardware profile probing, and Studio Bridge promotion of real-video audits.

---

## 2. Dataset Protocol & Provenance (`data/manifests/dataset_manifest.json`)

To eliminate trajectory leakage, Eclipse SUMO scenes are split strictly by random seed (`configs/splits.yaml`):

- **Train (`44` synthetic scenes, `4,393,149` rows):** 3×3 urban grid scenarios (`safe_interaction`, `potentially_dangerous`, `near_miss`, `after_intervention`) across seeds `[1, 4, 5, 6, 8]` plus multi-topology `highway_cutin`, `rural_opposing`, and mixed-VRU `arterial_cross` across seeds `[1, 4, 5, 6, 8, 101, 102, 103]` (`--with-vru --simulate`).
- **Validation (`7` synthetic scenes, `854,984` rows):** Seed `2` (urban grid) and `104` (extra topologies), used for isotonic calibration and validation F1 threshold selection (`val_f1 = 0.58`, threshold `27.8` in `models/risk/gbm.json`).
- **Held-Out Test (`7` synthetic scenes, `950,135` rows, `172` SUMO SSM conflicts):** Seed `3` and `105` across all 7 scenarios (4 road networks, also used in training; splits differ by seed) (`safe_interaction`, `potentially_dangerous`, `near_miss`, `after_intervention`, `highway_cutin`, `rural_opposing`, `arterial_cross`).
- **Real-World Video Evaluation (`data/raw/videos/`):** Evaluated strictly out-of-domain (`is_synthetic_only_training: true`) with uncertainty-aware ego-target gating and SQLite historical persistence (`real_scooter_nearmiss`, `real_motorcycle_overtake`, `real_traffic_corridor_clip`).

---

## 3. Experimental Evaluation Results

### 3.1 Event-Level Performance vs. Baselines (`evaluation/results/event_level_vs_sumo.csv`)
Evaluated on the **7 held-out test scenes** (`172` independent SUMO SSM conflicts: `105` TTC, `66` PET, `1` collision):

| Method | Caught / 172 | Event Recall | Event Precision | False Alarms / min | Median Lead Time | Caught >= 1 s Early |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline: `TTC < 1.5 s` | 64 | 37.2% | 13.4% | 9.771 | 1.40 s | 27.9% |
| Baseline: `TTC < 2.5 s` | 95 | 55.2% | 9.8% | 22.829 | 2.30 s | 43.0% |
| Baseline: `TTC < 3.5 s` | 99 | 57.6% | 7.2% | 34.686 | 2.40 s | 44.8% |
| Rule-based score (`thr 55`) | 87 | 50.6% | 9.8% | 19.771 | 2.00 s | 39.0% |
| **ML risk score (SUMO label, `thr 29`)** | **133** | **77.3%** | **67.9%** | **1.686** | **1.80 s** | **60.5%** |

### 3.2 Moment-Level, VRU Subset, Calibration & Per-Topology Breakdown (`comprehensive_metrics.json`)
On held-out SUMO SSM moments (`risk_vs_baseline_sumo_labels.csv` and `calibration_sumo_labels.csv`):
- **Moment Precision:** `0.6923` | **Recall:** `0.6036` | **F1:** `0.6449` | **PR-AUC:** `0.6675` | **ROC-AUC:** `0.9891` | **ECE:** `0.0005` | **Brier:** `0.0016` (`FPR = 0.001`).
- **VRU Subset (`vru_subset_ssm_eval`, `14,230` rows):** Precision `0.5769` | Recall `0.7143` | F1 `0.6383` | PR-AUC `0.6107` | ROC-AUC `0.9993` (`arterial_cross` topology F1 improved to `0.6119` / PR-AUC `0.6970`).
- **Probability calibration across predicted score bands:** `[0, 10] -> 0.1%`, `(10, 30] -> 17.8%`, `(30, 60] -> 53.9%`, `(60, 80] -> 76.7%`, `(80, 100] -> 95.3%`.
- **Top Global SHAP Drivers (`evaluation/results/shap_global.csv`, 18 features):** `ttc_obb_capped` (`1.069`), `psd` (`1.056`), `distance` (`0.720`), `in_zone` (`0.574`), `speed_max` (`0.424`), `heading_diff` (`0.394`), `rel_speed` (`0.373`), `abs_lat` (`0.371`), `closing_trend` (`0.284`), `density` (`0.260`), ..., `vru_involved` (`0.037`).
- **Canonical Synthetic Verification Suite (`evaluation/results/benchmark_comparison.csv`):** All 3 deterministic scenarios caught (`benchmark_highway_rear_end`: `76.9%` peak risk, `+0.3 s` lead gain; `benchmark_junction_crossing`: `60.0%`; `benchmark_highway_cut_in`: `60.0%`, `+0.6 s` lead gain). The critical times and minimum TTC values in this suite are hand-entered scripted labels, not ground truth derived from the trajectories (in the rear-end scene the follower passes through the lead), so the lead-time figures measure behaviour on a script, not accuracy.

---

## 4. Known Limitations & Next Priorities

1. **Synthetic-Only Supervised Training:** ML risk weights come purely from Eclipse SUMO trajectories (`is_synthetic_only_training: true`); real-world video relies on out-of-domain `kinematic_adjust()` gating until labeled real trajectories (`inD`, `highD`, `INTERACTION`) are ingested.
2. **Sparse Opposing-Traffic Gap (`rural_opposing`):** While `arterial_cross` improved substantially (`0.697` PR-AUC / `54.7%` recall), sparse opposing-lane conflicts (`rural_opposing`: `0.100` PR-AUC / `9.8%` recall) still require more domain scenarios and geometry features.
3. **Unfinetuned Detector Default & GPU Offload:** `configs/detection.yaml` prioritizes `models/detector/traffic_sota.pt`, which requires running `scripts/train_detector.py` (or `--job-manifest` via `scripts/colab_train_and_serve.py`) on Colab GPU (`T4`/`L4`/`A100`) before replacing generic COCO `yolo26s.pt`.
4. **Monocular Depth Not Wired In:** `DepthAnchor` (`calibration.py`) exists but no part of the analysis pipeline calls it, whether or not `transformers` and `timm` are installed.

---

## 5. References

1. **Allen, B. L., Shin, B. T., & Cooper, P. J.** (1978). Analysis of Traffic Conflicts and Collisions. *Transportation Research Record*, 667, 67–74.
2. **Hayward, J. C.** (1972). Near-Miss Determination Through Use of a Scale of Danger. *Report No. TTSC 7115*, Pennsylvania State University.
3. **Hydén, C.** (1987). The Development of a Method for Traffic Safety Evaluation: The Swedish Traffic Conflicts Technique. *Bulletin 70*, Lund Institute of Technology.
4. **Ultralytics** (2025/2026). YOLO26 & BoT-SORT Tracking Documentation. `https://docs.ultralytics.com`.
5. **Krajewski, R., Bock, J., Kloeker, L., & Eckstein, L.** (2018). The highD Dataset: A Large-scale Dataset of Naturalistic Vehicle Trajectories on German Highways. *IEEE ITSC*, 2118–2125.
6. **Lopez, P. A., Behrisch, M., Bieker-Walz, L., Erdmann, J., Flötteröd, Y. P., Hilbrich, R., Lücken, L., Rummel, J., Wagner, P., & Wießner, E.** (2018). Microscopic Traffic Simulation using SUMO. *IEEE ITSC*.
7. **Lundberg, S. M., & Lee, S. I.** (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS 30*, 4765–4774.
8. **Ozbay, K., Yang, H., Bartin, B., & Mudigonda, S.** (2008). Derivation and Validation of New Simulation-Based Surrogate Safety Measure. *Transportation Research Record*, 2083, 105–113.
