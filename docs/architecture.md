# Architecture — Next-Generation Intelligent Traffic Safety & Operations Platform

```
video / RTSP / webcam ─► CameraManager (bounded 2-frame queue, stale drop, reconnect backoff)
                      ─► 01 Perception (YOLO26 + Horizon Crop Fusion + Ego-Mount Masking)
                      ─► 02 Tracking (BoT-SORT CMC / ByteTrack + Stitching + Sequential IDs)
                      ─► 03 Calibration, Odometry & Uncertainty (RANSAC Homography, VP, PyrLK, Drift)
                      ─► 04 Multi-Horizon Predictor (CV, Damped Accel, CTRV Yaw, Lane-Constrained)
                                    │
                                    ▼
05 Pairwise SSMs & Validity Gates (TTC_1D/2D, OBB-TTC, MTTC, DRAC, PSD, PET, Ego-Target Guard)
                                    │
                                    ├──► 06 Stateful Warning Engine (developing -> warning -> critical -> resolved)
                                    ├──► 07 Risk Model & EVT (HistGBM/LightGBM + Isotonic + Kinematic Gate + POT GPD)
                                    ├──► 08 Intersection & Signal Intelligence (Movements, Matrix, Queues, Manual Signal Timelines)
                                    ├──► 09 Traffic Operations & History (Volumes, V85, Headways, SQLite Trends)
                                    ├──► 10 Counterfactuals (Slow-down, Delay, IDM Follower-Wave, Signal Offsets)
                                    └──► 11 Unified Web Studio & /api/v1/* (Security, Compute Profiles, Registry)
```

## Subsystems

- **Persistence (`src/traffic_conflict/storage/db.py`):** WAL-mode SQLite (`data/app_state.sqlite`) persisting `cameras`, `intersections`, `jobs`, `reports`, `warning_events`, `historical_metrics`, `signal_observations`, `model_registry`, and `compute_jobs` across restarts.
- **Security (`src/traffic_conflict/server/security.py`):** Default `127.0.0.1` loopback bind; a non-loopback server start requires `TCA_API_TOKEN`. CORS, timing-safe bearer auth, sliding-window rate limits, path sanitization, and SSRF validation on registration/reconnect are enforced. Docker Compose requires an operator-supplied token.
- **Hardware & Compute (`src/traffic_conflict/compute/hardware.py`):** Automatic CPU/RAM/CUDA probing (`lightweight`, `balanced`, `high_performance`, `custom` profiles) with explicit degradation disclosure on resource-constrained hosts.
- **Multi-Camera Live & Warnings (`src/traffic_conflict/pipeline/`):** Isolated per-camera workers (`CameraManager` / `CameraSession`) with true timestamp cadence paired with stateful `WarningLifecycleEngine` (persistence filtering, deduplication without flooding, immediate severity escalation).
- **Intersection, Signal & History (`src/traffic_conflict/analytics/`):** Visual world-plane geometry, movement classification, movement conflict matrices, queue/crosswalk blockage detection, manual signal-phase timelines (the HSV signal-head reader in `signals.py` is not connected to any endpoint), and historical aggregation.
- **Model Registry (`src/traffic_conflict/models/registry.py`):** Path confinement strictly under `models/`, SHA-256 verification, automated smoke testing, provenance tracking, activation, and rollback persisted in SQLite (`data/app_state.sqlite` table `model_registry`).
