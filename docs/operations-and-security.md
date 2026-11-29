# Security, Operations & Deployment Guide

## 1. Local Deployment Security Defaults

- **Network Bind:** `api_server.py` defaults strictly to `127.0.0.1` (loopback only). Set `TCA_HOST=0.0.0.0` explicitly only inside isolated containers (`docker-compose.yml`) or trusted LAN segments.
- **Authentication (`TCA_API_TOKEN`):** When `TCA_API_TOKEN` is set in the environment, both `/api/*` mutating routes (`POST`, `DELETE`) and `/api/v1/*` routes enforce `Authorization: Bearer <token>` using constant-time verification.
- **CORS (`TCA_CORS_ORIGINS`):** Defaults strictly to local browser origins (`localhost` / `127.0.0.1`). Comma-separate custom trusted origins via `TCA_CORS_ORIGINS`.
- **SSRF Protection on Live Streams & Reconnects:** Unregistered loopback (`127.0.0.1`, `::1`), cloud metadata (`169.254.x.x`), and RFC1918 private IPs (`10.x`, `172.16-31.x`, `192.168.x`) are blocked on arbitrary stream URLs and re-validated on every camera reconnect (`CameraSession`). Legitimate LAN IP cameras must be explicitly registered via **Live Stream -> Register Camera** (`allow_private_network: true`) or enabled via `TCA_ALLOW_PRIVATE_CAMERAS=1`.
- **Model Registry Path Confinement:** `src/traffic_conflict/models/registry.py` confines all registered model artifact paths strictly within `models/` and persists metadata in SQLite (`data/app_state.sqlite` table `model_registry`).
- **Error Sanitization & Rate Limiting:** Public API 500 JSON responses redact internal host paths, and expensive upload/analyze endpoints apply per-client sliding-window rate limits.

## 2. Database Backup & Integrity

- Persistent SQLite state lives at `data/app_state.sqlite` (override with `TCA_DB_PATH`).
- Run `python -c "import sys; sys.path.insert(0, 'src'); from traffic_conflict.storage.db import verify_integrity, backup_database; print(verify_integrity()); backup_database('data/backups/manual_backup.sqlite')"` to verify and create an online backup cleanly.

## 3. Compute Profiles (Local CPU-First & Optional Colab GPU)

- The backend probes CPU cores, RAM, disk, CUDA GPU, and optional libraries (`onnxruntime`, `lightgbm`, `transformers`, `eclipse-sumo`).
- On CPU laptops with <= 8 GB RAM (no CUDA), **Lightweight** (`640px`, `ByteTrack`) or **Balanced** (`yolo26s`, `BoT-SORT` GMC) are recommended.
- Heavy workloads (detector fine-tuning on KITTI/VisDrone, multi-topology retraining, FP16 ONNX export) can be offloaded optionally via `scripts/colab_train_and_serve.py` without making live local operation depend on Colab.

## 4. Analytical Scope & Safety Disclaimers

- Outputs are probabilistic traffic safety and operational analytics, not certified enforcement or traffic-signal control signals.
- Signal-head ROI monitoring flags *potential* red/yellow crossings only when configured geometry and contrast confidence meet strict thresholds, and estimated cycles are visual observations rather than authoritative controller data.
- Monocular homography metrics carry explicit localization uncertainty bounds (`pos_sigma_m`, `ttc_sigma_s`); `geometrically_inconsistent` target detections are suppressed from triggering false `HIGH RISK` alerts.
