# AI-Driven Traffic Conflict Analysis & Surrogate Safety Assessment
## An End-to-End Predictive, Explainable, and Counterfactual Pipeline for Video, Live Streams, and Simulation

**Course:** 3rd Semester AI Project  
**Domain:** Intelligent Transportation Systems & Computer Vision  
**Artifact Repository:** `Traffic-Conflict-Analysis`  

---

## Abstract
Traditional road safety analysis relies on historical collision records—a reactive paradigm constrained by under-reporting, ethical costs, and statistical sparsity. Surrogate Safety Measures (SSMs) provide a proactive alternative by identifying severe near-misses where collisions were narrowly avoided. However, conventional 1D kinematic thresholds such as scalar Time-to-Collision ($\text{TTC} < 1.5\text{ s}$) miss complex lateral and crossing interactions while generating excessive nuisance alerts (**22.50 false alarms/min**). This report presents a complete artificial intelligence system that detects, predicts, explains, and counterfactually mitigates traffic conflicts across pre-recorded video, live video streams, trajectory benchmarks, and microscopic SUMO traffic simulations. Combining multi-class YOLOv8 detection (vehicles and Vulnerable Road Users) and ByteTrack tracking with planar homography, dashcam visual odometry, 2D/oriented surrogate safety indicators ($\text{TTC}_{2\text{D}}$, $\text{TTC}_{\text{OBB}}$, $\text{MTTC}$, $\text{DRAC}$), and 11 spatial-temporal interaction features, the pipeline drives an isotonically calibrated `GradientBoostingClassifier`. Evaluated against independent microscopic SUMO SSM ground truth across 4 unseen test scenes (20 minutes, **152 conflicts**), our primary ML model achieves **83.6% event recall** (127/152) and **57.8% event precision**, cutting false alarms by **80.2%** (down to **4.45 alarms/min** vs. **22.50/min** for $\text{TTC} < 1.5\text{ s}$) with a **1.8 s** median lead time (**73.7%** warned $\ge 1.0\text{ s}$ early) and **0.694 PR-AUC**. Predictions are explained locally and globally with TreeSHAP, served interactively through a unified web sandbox and REST API (`POST /api/predict`), and mitigated through kinematic trajectory counterfactuals.

---

## 1. Introduction

### 1.1 The Proactive Safety Paradigm
Traffic safety engineering has historically waited for severe crashes to accumulate before redesigning intersections or enforcement policies. Under Hydén's safety pyramid (1987), severe collisions represent the rare peak of a far denser continuum of hazardous traffic conflicts. Waiting for crashes introduces unacceptable delay and human cost. Surrogate Safety Measures (SSMs) instead quantify how close road users came to colliding in time and space, making safety deficiencies measurable within hours of traffic observation rather than years of crash aggregation.

### 1.2 Core Research Questions
This framework addresses three engineering questions:
1. **Did a dangerous interaction happen, or is one imminent?**  
   Can calibrated gradient-boosted trees over 2D kinematic and contextual features predict conflict risk with higher recall and drastically fewer false alarms than single-threshold $\text{TTC}$ rules?
2. **Why was the interaction hazardous?**  
   Can black-box model scores be decomposed via exact TreeSHAP attributions into actionable physical explanations?
3. **What intervention could prevent or reduce the conflict?**  
   Through counterfactual trajectory retiming (speed reduction and temporal delay), how much risk reduction can be achieved per event, and how do fleet-wide behavioral changes reduce total conflicts in microscopic simulation?

---

## 2. Related Work & Theoretical Foundations

### 2.1 Kinematic Surrogate Safety Measures
Hayward (1972) formalized Time-to-Collision ($\text{TTC}$) for longitudinal car-following:
$$\text{TTC}(t) = \frac{d(t)}{\Delta v(t)} = \frac{x_L(t) - x_F(t) - l_L}{v_F(t) - v_L(t)} \quad \text{for } v_F(t) > v_L(t)$$
Because 1D car-following formulas break down at angled intersections and lane merges, our pipeline generalizes intersection kinematics to 2D circular Time-to-Collision ($\text{TTC}_{2\text{D}}$), oriented bounding-box SAT-swept $\text{TTC}_{\text{OBB}}$, acceleration-aware Modified $\text{TTC}$ ($\text{MTTC}$; Ozbay et al., 2008), Deceleration Rate to Avoid a Crash ($\text{DRAC}$), continuous closest-approach collision probability, and Post-Encroachment Time ($\text{PET}$; Allen et al., 1978):
$$\text{PET} = t_{\text{entry}, B} - t_{\text{exit}, A}$$
In addition, scalar fallback $\text{TTC}$ is gated to a narrow predicted miss-distance corridor ($d_{\text{miss}} < 1.25 \cdot r$) so vehicles passing cleanly in opposite or adjacent lanes retain $\text{TTC} = \infty$.

### 2.2 Multi-Class Detection & Multi-Object Tracking
Modern roadside and dashcam safety tools must monitor Vulnerable Road Users (VRUs) alongside motorized traffic. YOLOv8 (Jocher et al., 2023) provides real-time anchor-free detection, while ByteTrack (Zhang et al., 2022) associates both high-confidence and low-confidence detections via Kalman motion prediction and Hungarian matching to preserve object identities through partial occlusions.

### 2.3 Microscopic Simulation (SUMO) & TreeSHAP
SUMO (Lopez et al., 2018) with the Krauss car-following and LC2013 lane-changing models enables controlled synthesis of hazardous and mitigated traffic regimes, while SUMO's native Surrogate Safety Measure (`ssm`) device produces independent ground-truth conflict logs (`TTC`, `PET`, collisions). TreeSHAP (Lundberg et al., 2017) provides exact, additive local feature attributions:
$$\phi_i(x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!(|F| - |S| - 1)!}{|F|!} \left[ f(S \cup \{i\}) - f(S) \right]$$

---

## 3. End-to-End Pipeline Architecture

The codebase implements an 8-stage pipeline supporting batch video files, live streams, synthetic/benchmark trajectories, and SUMO simulations:

```
[01 Detection: YOLOv8 (6 Classes)] ──> [02 Tracking: ByteTrack / BoT-SORT]
                                                 │
                                                 ▼
                     [03 Homography, Dashcam Odometry & Smoothing]
                                                 │
                                                 ▼
                     [04 Pairwise SOTA Metrics & 11 Risk Features]
                                                 │
                                                 ▼
                     [05 Calibrated Gradient Boosting Risk Scorer]
                                                 │
                                                 ▼
                     [06 Geometry Conflict Typology Classification]
                                                 │
                                                 ▼
                     [07 TreeSHAP Attribution & Explanation Engine]
                                                 │
                                                 ▼
                     [08 Counterfactual What-If Interventions]
```

### Stage 1: VRU & Vehicle Detection (`configs/detection.yaml`)
Input frames are processed with YOLOv8 (`yolov8n.pt`, confidence threshold `0.35`) across 6 road-user categories: `person` (COCO 0), `bicycle` (1), `car` (2), `motorcycle` (3), `bus` (5), and `truck` (7). Each class maps to realistic physical dimensions (`CLASS_DIMENSIONS_M`) for oriented bounding-box $\text{TTC}$ estimation and width-based metric scaling.

### Stage 2: Multi-Object Tracking (`configs/tracking.yaml`)
Detections are associated using ByteTrack (`max_age=30`, `min_hits=3`, configurable to `botsort`) to construct contiguous `track_id` histories. For fallback headless operation without detector weights, a persistent nearest-centroid motion tracker tracks moving blobs cleanly while returning empty tracks on static blank inputs.

### Stage 3: Camera Calibration, Dashcam Odometry & Kinematic Smoothing
Pixel bottom-center ground contact points $(u, v)$ are projected into world ground-plane metres $(x, y)$ via planar homography $H$:
$$\begin{bmatrix} x' \\ y' \\ w' \end{bmatrix} = H \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}, \quad x = \frac{x'}{w'}, \quad y = \frac{y'}{w'}$$
When user calibration points are absent, the pipeline applies a perspective frustum homography, trims letterbox bars (`detect_active_area`), and rescales dimensions via known road-user widths (`estimate_metric_scale`). Moving dashcam footage triggers ground-plane optical-flow visual odometry to accumulate rigid camera poses into a unified world frame, injects the host vehicle (`track_id = 0`), removes stationary hood/dashboard bounding boxes (`filter_ego_tracks`), and locks persistently static vehicles (`Independent Motion Index < threshold`) to `0 m/s`. Coordinates are resampled to 10 Hz using exact gap-length filtering ($\le 1.5\text{ s}$) and smoothed per contiguous segment with a second-order Savitzky-Golay filter to compute velocity, longitudinal acceleration, and radian headings ($[-\pi, \pi]$).

### Stage 4: Spatio-Temporal Feature Engineering & SOTA Metrics (`R = 30.0 m`)
Every simultaneous pair of road users $(i, j)$ within an interaction radius $R = 30.0\text{ m}$ (circular collision envelope $r = 2.5\text{ m}$) is evaluated. Alongside extended SOTA indicators (`ttc_obb_2d`, `mttc_2d`, `drac_2d`, `collision_probability_2d`), 11 standardized features feed the ML risk model:

| Feature Name | Formulation / Definition | Physical Meaning |
| :--- | :--- | :--- |
| **`ttc_capped`** | $\min(\text{TTC}, 10.0)$ | Corridor-gated 2D time-to-collision (s) |
| **`distance`** | $\|\mathbf{p}_j - \mathbf{p}_i\|_2$ | Euclidean center separation (m) |
| **`closing_speed`** | $-\frac{(\mathbf{p}_j - \mathbf{p}_i) \cdot (\mathbf{v}_j - \mathbf{v}_i)}{\max(d, 0.1)}$ | Line-of-sight approach velocity (m/s) |
| **`rel_speed`** | $\|\mathbf{v}_j - \mathbf{v}_i\|_2$ | Relative velocity vector magnitude (m/s) |
| **`speed_max`** | $\max(v_i, v_j)$ | Peak speed in the interacting pair (m/s) |
| **`heading_diff`** | $|\operatorname{wrap}(\theta_j - \theta_i)|_{\deg}$ | Angular divergence ($[0^\circ, 180^\circ]$) |
| **`abs_lat`** | $|-\Delta x \sin\theta_i + \Delta y \cos\theta_i|$ | Lateral offset in vehicle $i$'s lane frame (m) |
| **`lateral_closing`** | $\max(0, -\operatorname{sign}(\text{lat}) \cdot v_{\text{lat}})$ | Rate of sideways convergence toward collision lane (m/s) |
| **`max_decel`** | $\max(0, -a_i, -a_j)$ | Peak observed braking deceleration ($\text{m/s}^2$) |
| **`density`** | Active pair count per frame within scene | Local traffic interaction density |
| **`in_zone`** | Polygon containment (or dynamic crossing gate) | Junction / intersection conflict context indicator |

When an explicit junction polygon is omitted (uncalibrated video or benchmarks), `add_features` infers `in_zone = 1` dynamically when geometry satisfies a crossing conflict ($35^\circ \le \Delta\theta \le 145^\circ$, `closing_speed > 1.0`, `miss_distance < 4.5 m`).

### Stage 5: Calibrated Machine Learning Risk Scoring (`configs/risk.yaml`)
Pairs are scored by a scikit-learn `GradientBoostingClassifier` (`n_estimators=200`, `max_depth=6`, `learning_rate=0.05`, `random_state=0`) trained with `neg_frac=0.05` safe-moment downsampling. On the held-out validation split, an `IsotonicRegression` calibrator maps raw scores onto empirical conflict probabilities (blended `0.88 * iso(p) + 0.12 * p` to preserve continuous gradients), scaled to $[0, 100]$. A wide-pass guard caps clear adjacent/opposing passes (`np.isinf(ttc_2d) & (miss_distance > 3.8) & (closing_speed < 15.0)`) below `25.0`, while for video and non-SUMO benchmark domain transfer `kinematic_adjust` enforces physical plausibility (stationary pairs = `0`, diverging/clear pairs capped below `medium`, imminent `ttc_2d < 1.5 s` / fast close passes floored to `high` / `medium`).

Unified risk tiers from `configs/risk.yaml` govern every surface (`events.py`, API server, live HUD, web UI, Streamlit):
- **SAFE:** $[0, 10)$
- **LOW:** $[10, 30)$
- **MEDIUM:** $[30, 60)$
- **HIGH:** $[60, 100]$

Continuous alert events are grouped above `risk_threshold = 30`, bridging gaps $\le 0.5\text{ s}$ and requiring `min_steps = 3` ($0.3\text{ s}$ at 10 Hz) to filter single-frame flicker.

### Stage 6: Conflict Typology Classification (`conflict_types.py`)
Peak moments are classified geometrically into one of five labels:
- **Head-On:** `heading_diff >= 135°`
- **Unsafe Lane Merge:** `heading_diff < 45°` with significant lateral convergence (`abs_lat > 1.2 m` and `lateral_closing > 0.25 m/s`, or relaxed lateral gates when `lane_change > 0` in simulation)
- **Crossing:** `heading_diff >= 45°`
- **Rear-End:** remaining same-direction conflicts above threshold
- **Safe:** events below the active severity threshold

### Stage 7: TreeSHAP Explainability & Interactive Sandbox
`RiskExplainer` (`shap.TreeExplainer`) computes exact per-feature log-odds attributions at each event's peak moment and summarizes dominant causes into human-readable explanations. The server (`POST /api/predict`) also exposes real-time scoring and `full_contributions` to the interactive **Playground** web sandbox.

### Stage 8: Counterfactual Trajectory Interventions (`interventions.py`)
For the top conflicts in each scene, counterfactual simulation re-times vehicle trajectories starting `2.0 s` before event onset while keeping surrounding vehicles within `50 m` so traffic `density` remains faithful, using unwrapped heading interpolation (`np.unwrap`) and automatic fallback to the secondary actor if slowing/delaying the primary actor does not reduce risk:
1. **Speed Reduction (`slow_down`):** scales speed after $t_0$ by `factor = 0.8` (`-20%`).
2. **Smooth Yield Delay (`delay`):** smoothly shifts arrival timing by `seconds = 1.0` over a `4.0 s` cubic smoothstep ramp without introducing unphysical infinite deceleration spikes.
3. **Minimum Safe Slowdown (`minimum_slowdown`):** sweeps $5\%$ increments up to $-50\%$ to find the smallest cut reducing peak risk below `30`.

---

## 4. Experimental Dataset & Evaluation Protocol

### 4.1 Microscopic Simulation Scenarios (`scripts/build_scenarios.py`)
All 4 scenarios run on the same $3 \times 3$ SUMO priority-junction grid (`100 m` links, 2 lanes per direction, `0.1 s` step length, `600 s` horizon), varying driver behavior and demand density rather than changing intersection geometry:
1. **`safe_interaction`:** 100% careful drivers (`tau=1.2 s`, `minGap=2.5 m`, `speedFactor=1.0`), light demand (1 vehicle every `2.5 s`).
2. **`potentially_dangerous`:** 25% aggressive drivers, denser demand (1 vehicle every `1.2 s`).
3. **`near_miss`:** 60% aggressive drivers (`tau=0.4 s`, `minGap=0.8 m`, `speedFactor=1.3`, assertive/pushy LC2013 lane-changing parameters, `jmIgnoreFoeProb=0.5`), dense demand (`1.2 s` period).
4. **`after_intervention`:** identical vehicles and routes as `near_miss`, but with the `aggressive` vehicle type tamed back to compliant headways, cooperative lane-changing, zero priority violations (`jmIgnoreFoeProb=0`), and normal speed factor (`1.0`).

Independent ground truth comes directly from SUMO's `ssm.xml` conflict log (`measures: [ttc, pet, collision]` with $\text{TTC} < 1.5\text{ s}$, $\text{PET} < 1.0\text{ s}$).

### 4.2 Seed-Based Split Protocol (`configs/splits.yaml`)
To eliminate data leakage across identical trajectories or timing patterns, scenes are split strictly by simulation random seed:
- **Train Split (`[1, 4, 5, 6, 8]`):** 20 scenes (848k+ pair-moments across scenes; subsampled for training).
- **Validation Split (`[2]`):** 4 scenes used strictly for isotonic probability calibration and F1 threshold selection.
- **Test Split (`[3]`):** 4 unseen scenes (20 simulated minutes total, **152 SUMO-flagged conflicts**: 88 `ttc`, 64 `pet`) held out strictly for evaluation.
- **Demo Split (`[7, 11]`):** 8 unseen scenes reserved for dashboard presentation, counterfactual analysis, and before/after scenario comparison.

---

## 5. Experimental Results & Quantitative Findings

### 5.1 Event-Level Performance vs. Baselines (Test Seed 3: 152 SUMO Conflicts, 20 min)
Results from `evaluation/results/event_level_vs_sumo.csv`:

| Method / Model | Threshold | Caught / 152 | Event Recall | Event Precision | False Alarms / min | Median Lead Time | Caught $\ge 1\text{ s}$ Early |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline: $\text{TTC} < 1.5\text{ s}$** | $1.5\text{ s}$ | 74 | 48.7% | 13.0% | 22.50 | 1.6 s | 36.8% |
| **Baseline: $\text{TTC} < 2.5\text{ s}$** | $2.5\text{ s}$ | 101 | 66.4% | 9.3% | 45.50 | 2.3 s | 51.3% |
| **Baseline: $\text{TTC} < 3.5\text{ s}$** | $3.5\text{ s}$ | 102 | 67.1% | 6.8% | 65.85 | 2.4 s | 52.0% |
| **Rule-Based Multi-Factor** | Score $\ge 56$ | 90 | 59.2% | 9.5% | 38.75 | 2.0 s | 45.4% |
| **ML Risk Model (TTC-trained)** | Score $\ge 88$ | 71 | 46.7% | 19.6% | 12.10 | 1.8 s | 36.2% |
| **ML Risk Model (SUMO-trained)** | **Score $\ge 37$** | **127** | **83.6%** | **57.8%** | **4.45** | **1.8 s** | **73.7%** |

At the moment level (`evaluation/results/risk_vs_baseline_sumo_labels.csv`), the SUMO-trained ML model achieves **PR-AUC 0.694**, **F1 0.665** (Precision `0.625`, Recall `0.712`, FPR `0.001`), compared with **PR-AUC 0.105** and **F1 0.256** for `TTC < 1.5 s`. Crucially, early-warning checks confirm the ML model flags **61%** of the `6,623` future-conflict moments whose instantaneous $\text{TTC}$ is still $\ge 1.5\text{ s}$ (where the scalar baseline flags `0%`). Calibration against held-out test moments (`calibration_sumo_labels.csv`) confirms monotonic probability alignment:

| Risk Score Band | Observed Moments | Actual SUMO Conflict Rate |
| :--- | :---: | :---: |
| `[0, 10]` | 841,888 | **0.0%** |
| `(10, 30]` | 2,890 | **9.6%** |
| `(30, 60]` | 2,067 | **42.7%** |
| `(60, 80]` | 531 | **69.1%** |
| `(80, 100]` | 771 | **92.2%** |

### 5.2 Model Architecture Comparison (`evaluation/results/model_comparison.csv`)

| Classifier Architecture | Threshold | PR-AUC | Precision | Recall | F1 Score | Event Recall | Event Precision | False Alarms / min | Median Lead |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 17.9 | 0.197 | 0.336 | 0.387 | 0.360 | 57.2% | 25.1% | 12.50 | 2.0 s |
| **Random Forest (100 trees)** | 29.3 | 0.670 | 0.642 | 0.621 | 0.631 | 77.6% | **65.5%** | **2.95** | 1.8 s |
| **Gradient Boosting (Default)** | 34.8 | 0.578 | 0.608 | 0.544 | 0.574 | 82.2% | 60.9% | 3.60 | 1.4 s |
| **Gradient Boosting (Deep Trees)** | **37.4** | **0.694** | **0.625** | **0.712** | **0.665** | **83.6%** | 57.8% | 4.45 | **1.8 s** |

### 5.3 Feature-Group Ablation Study (`evaluation/results/ablation.csv`)
Holding algorithm hyperparameters fixed (`max_depth=3`, balanced training sample), feature groups were systematically ablated to measure structural impact:

| Model Configuration | PR-AUC | $\Delta$ PR-AUC | Event Recall | False Alarms / min | Median Lead |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All Features (Reference)** | **0.524** | **0.000** | **76.3%** | 5.00 | 1.5 s |
| *Without Direction & Sideways Motion* | **0.428** | **-0.096** | **65.8%** | 6.00 | 1.5 s |
| *Without Speeds ($v_{\text{rel}}, v_{\text{close}}, v_{\max}$)* | 0.481 | -0.042 | 79.6% | 5.05 | 1.3 s |
| *Without Road Context (`in_zone`, density)* | 0.501 | -0.022 | **60.5%** | 1.90 | 1.75 s |
| *Without Time-to-Collision (`ttc_capped`)* | 0.511 | -0.012 | 74.3% | 6.00 | 1.9 s |
| *Without Distance Gap* | 0.529 | +0.005 | 67.8% | 4.60 | 1.9 s |
| *Without Braking (`max_decel`)* | 0.534 | +0.011 | 67.1% | 2.55 | 1.5 s |
| *With Lane-Change Flag (Simulation Only)* | 0.524 | 0.000 | 76.3% | 5.00 | 1.5 s |

Removing **heading difference & lateral closing motion** produces the largest drop in PR-AUC (`-0.096`), proving that geometric collision-course orientation is indispensable beyond scalar spacing, while removing **road context** drops event recall sharply from `76.3%` down to `60.5%`. Adding the simulation-only `lane_change` flag does not materially improve aggregate PR-AUC, supporting the decision to train exclusively on camera-observable kinematic features.

### 5.4 Global TreeSHAP Feature Importance (`evaluation/results/shap_global.csv`)

| Rank | Feature | Mean $|\text{SHAP}|$ Value |
| :---: | :--- | :---: |
| **1** | `ttc_capped` | **1.7664** |
| **2** | `distance` | **0.8482** |
| **3** | `closing_speed` | **0.7137** |
| **4** | `in_zone` | **0.6950** |
| **5** | `speed_max` | **0.4911** |
| **6** | `heading_diff` | **0.3956** |
| **7** | `abs_lat` | **0.3256** |
| **8** | `lateral_closing` | **0.2385** |
| **9** | `density` | **0.1859** |
| **10** | `max_decel` | **0.1701** |
| **11** | `rel_speed` | **0.0989** |

### 5.5 Scenario Comparison & Counterfactual Mitigation (`demo` Split & `near_miss_s7`)
Across the held-out demo seeds (`7` and `11`, `frontend/data/dashboard.json`), predicted events scale smoothly with traffic hazard severity and drop dramatically after driver behavioral intervention:

| Scenario | Seed 7 Events | Seed 11 Events | Mean High-Risk Events ($\ge 60$) | Mean SUMO Conflicts |
| :--- | :---: | :---: | :---: | :---: |
| **`safe_interaction`** | 1 | 2 | 1.0 | 4.0 |
| **`potentially_dangerous`** | 43 | 50 | 28.0 | 41.0 |
| **`near_miss`** | **106** | **103** | **62.0** | **73.0** |
| **`after_intervention`** | **16** | **14** | **6.0 (-89.4%)** | **18.0** |

At the individual conflict level (`outputs/near_miss_s7/counterfactuals.csv` and `min_intervention.csv`), testing counterfactual re-timing on the 10 highest-risk events in `near_miss_s7`:
- **`slow_down` ($0.8\times$ speed from $t_{\text{start}} - 2\text{ s}$):** reduced peak risk in **9 of 10** events by `16.3` to `32.9` risk points (`17.3%` to `36.2%` relative reduction; mean `-21.8` points across all 10 events).
- **`delay` ($+1.0\text{ s}$ yield ramp):** reduced `near_miss_s7_141` by `22.9` points (`29.1%`), showing that in dense multi-vehicle SUMO queues temporal shifts frequently shift conflict timing into another queue follower whereas active speed moderation consistently lowers kinetic severity.
- **`minimum_slowdown` (`target < 30`):** defused **9 of 10** top conflicts below threshold with a `45%` speed reduction (lowering peak risk from `78.6–99.9` down to `3.9–16.0`), with 1 multi-vehicle corner case (`near_miss_s7_146`) remaining unresolved by single-actor retiming alone.

### 5.6 Canonical Naturalistic-Style Benchmark Suite (`evaluation/results/benchmark_comparison.csv`)
Evaluated using synthetic inD/highD-style continuous trajectories (`benchmark_highway_rear_end`, `benchmark_junction_crossing`, `benchmark_highway_cut_in`) with `MLScorer` + `kinematic_adjust`:

| Canonical Scenario | Ground-Truth Type | $t_{\text{critical}}$ | Min TTC | ML Peak Risk | ML Caught | ML Lead | Baseline TTC $<1.5\text{ s}$ Lead | Early-Warning Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `benchmark_highway_rear_end` | `rear_end` | 6.5 s | 0.75 s | 60.0% | **True** | **1.6 s** | 1.3 s | **+0.3 s** |
| `benchmark_junction_crossing` | `crossing` | 6.0 s | 0.45 s | 60.0% | **True** | 1.6 s | 1.6 s | +0.0 s |
| `benchmark_highway_cut_in` | `unsafe_lane_merge` | 5.5 s | 0.65 s | 60.0% | **True** | 0.8 s | 0.8 s | +0.0 s |

---

## 6. Real-World Video, Live Streaming & Unified Web Interface

1. **Unified API & Web Platform (`src/traffic_conflict/server/api_server.py`):** Serves the multi-view frontend (`Overview`, `Compare`, `Counterfactuals`, `Events`, `Simulation`, `Playground`, `Upload`) on port `8000` with asynchronous video analysis (`POST /api/upload`, `/api/analyze` with optional calibration JSON), HTTP 206 partial-content video streaming, disk-backed job persistence (`outputs/<job_id>/report.json`), interactive sandbox scoring (`POST /api/predict` returning calibrated risk + local TreeSHAP attributions), and formal Markdown/JSON audit exports (`GET /api/export-report`).
2. **Real-Time Live Stream Engine (`scripts/stream_conflict.py`, `src/traffic_conflict/pipeline/stream.py`):** Supports webcams, RTSP feeds, and video files with ego hood filtering, ~0.4 s local linear-regression ground velocities, calibrated ML + `kinematic_adjust` HUD overlays, and PyAV H.264 video encoding.

---

## 7. Limitations & Future Work

1. **Rare Simulation Classes:** Aggressive LC2013 lane-changing produces realistic multi-lane conflicts, yet `unsafe_lane_merge` events remain rare on the small $3 \times 3$ SUMO test grid (`3` predicted events across all 4 test scenes in `classification_check.csv`). Dedicated highway weaving/on-ramp networks would broaden merge training coverage.
2. **Planar Ground Projection:** Homography mapping assumes a piecewise-flat road surface and requires manual calibration points for highest metric accuracy on tilted elevated CCTV installations.
3. **Counterfactual Isolation:** Trajectory re-timing accurately re-scores the interacting pair within a 50 m local traffic density window, but does not re-simulate downstream driver reactions beyond the perturbed pair.
4. **VRU Kinematic Validation:** While detection, tracking, and physical widths support pedestrians and cyclists, large-scale SUMO conflict training remains vehicle-centric; dedicated VRU behavioral simulation and annotated real-world benchmarks (e.g., highD/inD/CitySim) remain key next steps.

---

## 8. Conclusion

This project delivers a comprehensive, reproducible framework for proactive surrogate traffic safety analysis. Replacing brittle 1D $\text{TTC}$ heuristics with a 2D spatial-temporal feature set and an isotonically calibrated `GradientBoostingClassifier` improves SUMO conflict detection recall from **48.7% to 83.6%** while cutting nuisance alarms by **80.2%** (**4.45 vs. 22.50 false alarms/min**). Coupled with multi-class VRU perception, SOTA indicators ($\text{TTC}_{\text{OBB}}$, $\text{MTTC}$, $\text{DRAC}$), exact TreeSHAP interpretability, counterfactual intervention simulation, live streaming, and an interactive API-backed web workspace, the system provides a modern diagnostic and what-if engineering platform for urban road safety.

---

## 9. References

1. **Allen, B. L., Shin, B. T., & Cooper, P. J.** (1978). Analysis of Traffic Conflicts and Collisions. *Transportation Research Record*, 667, 67–74.
2. **Hayward, J. C.** (1972). Near-Miss Determination Through Use of a Scale of Danger. *Report No. TTSC 7115*, Pennsylvania State University.
3. **Hydén, C.** (1987). The Development of a Method for Traffic Safety Evaluation: The Swedish Traffic Conflicts Technique. *Bulletin 70*, Lund Institute of Technology.
4. **Jocher, G., Chaurasia, A., & Qiu, J.** (2023). Ultralytics YOLOv8 [Software]. `https://github.com/ultralytics/ultralytics`.
5. **Krajewski, R., Bock, J., Kloeker, L., & Eckstein, L.** (2018). The highD Dataset: A Large-scale Dataset of Naturalistic Vehicle Trajectories on German Highways. *IEEE ITSC*, 2118–2125.
6. **Krauss, S.** (1998). *Microscopic Modeling of Traffic Flow: Investigation of Collision Free Vehicle Dynamics*. PhD Thesis, DLR / University of Cologne.
7. **Lopez, P. A., Behrisch, M., Bieker-Walz, L., Erdmann, J., Flötteröd, Y. P., Hilbrich, R., Lücken, L., Rummel, J., Wagner, P., & Wießner, E.** (2018). Microscopic Traffic Simulation using SUMO. *IEEE ITSC*.
8. **Lundberg, S. M., & Lee, S. I.** (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS 30*, 4765–4774.
9. **Ozbay, K., Yang, H., Bartin, B., & Mudigonda, S.** (2008). Derivation and Validation of New Simulation-Based Surrogate Safety Measure. *Transportation Research Record*, 2083, 105–113.
10. **Perkins, S. R., & Harris, J. I.** (1968). Traffic Conflict Characteristics: Accident Potential at Intersections. *Highway Research Record*, 225, 35–43.
11. **Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X.** (2022). ByteTrack: Multi-Object Tracking by Associating Every Detection Box. *ECCV*, 1–21.
