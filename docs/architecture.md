# Architecture — Traffic Conflict & Surrogate Safety Analysis Platform

```
video / live stream ─► 01 detect (YOLO26 + Horizon Crop Fusion + Ego-Mount Masking)
                    ─► 02 track (BoT-SORT CMC / ByteTrack + Track Stitching + Sequential IDs)
                    ─► 03 geometry & kinematics (Vanishing-Point / 4-Pt Homography + F/B PyrLK Odometry + RTS + Uncertainty)
SUMO microsimulation ─► trajectories (x, y, vx, vy, speed, accel, heading, pos_sigma_m, vel_sigma_mps, parked)
                                  │
                                  ▼
04 pairwise SSMs & validity gates (TTC_1D/2D, OBB-TTC, MTTC, DRAC, PSD, PET, P_coll, ttc_sigma_s, pair_confidence, carriageway_separated)
                                  │
                                  ▼
05 calibrated risk model (HistGBM / LightGBM + Isotonic Calibration + Kinematic Plausibility & Uncertainty Gating)
                                  │
                                  ├──► 06 conflict taxonomy (rear_end, head_on, crossing, unsafe_lane_merge, VRU subtypes)
                                  ├──► 07 explainability (TreeSHAP local/global attributions + EVT POT declustering)
                                  ├──► 08 counterfactuals (slow_down, delay, minimum_slowdown + secondary rear-end guard)
                                  └──► 09 studio_bridge.py ─► Unified Web Studio (frontend/ + api_server.py)
```

## Key Design Decisions

- **Real-Time Traffic Perception (`yolo26` / `yolo11` fallback):** `configs/detection.yaml` defaults CPU and GPU profiles to NMS-free `yolo26n.pt` / `yolo26s.pt` with upper-horizon multi-scale crop fusion (`compute_horizon_crop_rect` + WBF) for distant small objects and ego-mount/handlebar/mirror masking (`is_ego_mount_box`, `estimate_ego_hood_mask`).
- **Trajectory Continuity & Clean Identities:** Intra-frame duplicate suppression (`IoU >= 0.62`, `IoS >= 0.86`), tracklet stitching (`stitch_fragmented_tracks`), ghost-duplicate pruning, and deterministic sequential display IDs (`#1..#N`) independent of internal Ultralytics candidate IDs.
- **Moving-Camera Compensation & Depth Fusion:** Forward-backward PyrLK optical flow (`fb_err <= 1.5 px`) + RANSAC/Huber IRLS translation/rotation chaining recovers host odometry without mistaking stationary roadside cars or same-speed lead vehicles for false crashes. Ground-plane pinhole depth and class-width apparent-size depth fuse via inverse-variance weighting (`src/traffic_conflict/trajectory/uncertainty.py`), propagating `pos_sigma_m`, `vel_sigma_mps`, and `ttc_sigma_s` end-to-end.
- **Scientifically Validated SSMs & Risk Gating:** Separated opposing carriageways and horizon-compressed ambiguous far-field pairs are flagged (`carriageway_separated`, `pair_validity`) and suppressed from false head-on/crossing overrides. EVT fits Peak-Over-Threshold GPD over runs-method temporally declustered exceedances (`min_gap_s = 1.5 s`) with strict short-clip extrapolation guards (`annualized_crash_valid`).
- **Explicit Dataset Provenance & Zero-Leakage Splits:** All SUMO training/validation/test scenes (`44 train / 7 val / 7 test`) are tagged explicitly as `synthetic_sumo`, verified disjoint by `validate_scene_splits`, and separated from out-of-domain real-world evaluation clips in `data/manifests/dataset_manifest.json`.
- **Unified Web Studio (`studio_bridge.py`):** Analyzed real videos can be promoted directly from the Upload view into the interactive 7-tab Studio Dashboard (`Load into Studio Dashboard`) with live provenance badges and calibration/uncertainty diagnostics while preserving quick reset to the SUMO baseline.
