# Security, Operations & Deployment Guide

## 1. Local Deployment Security Defaults

- **Network Bind:** `api_server.py` defaults to `127.0.0.1`. A non-loopback bind requires `TCA_API_TOKEN` with at least 32 UTF-8 bytes. Docker Compose binds the container port to host loopback (`127.0.0.1`) by default and requires the token because the service listens on the container interface. Set `TCA_PORT` to choose a local host port. Remote access should go through a trusted reverse proxy that provides TLS and access controls; do not publish the app port directly to an untrusted network.
- **Authentication (`TCA_API_TOKEN`):** All `/api/*` requests except the intentionally public health probes, `/outputs/*`, and protected data-file reads enforce `Authorization: Bearer <token>` (or `X-API-Key`) using constant-time comparison when a token is configured. This includes GET endpoints that return reports or operational state. Health probes remain public for container/orchestrator checks. Generate a random secret of at least 32 bytes; CORS is a browser policy and is not a substitute for authentication.
- **Web UI with a token:** the Studio asks for it, keeps it in the tab's `sessionStorage` and sends it only in the `Authorization` header. Live video, the annotated video and report exports are fetched with that header and shown from `blob:` URLs, so the video is downloaded in full before it plays, and exports download instead of opening in a tab. Over plain HTTP the token crosses the network unencrypted: use TLS in front of the server for anything beyond your own machine.
- **Other origins (`TCA_CORS_ORIGINS`):** by default only the Studio's own pages (same origin) may use the server from a browser; another port on the same machine is a different origin. List any other trusted origin in `TCA_CORS_ORIGINS`, comma-separated. Scripts and `curl`, which send no `Origin`, are unaffected.
- **Host names (`TCA_ALLOWED_HOSTS`):** a server bound to loopback answers only to `localhost`, `127.0.0.1`, `::1` and the Colab and Cloudflare tunnel domains, which stops DNS rebinding. If you reach it by another name (a reverse proxy, a hosts-file alias), list the names in `TCA_ALLOWED_HOSTS`, comma-separated, without ports.
- **SSRF Protection on Live Streams:** cloud metadata, link-local, unspecified, multicast and reserved addresses are always refused, including IPv4 written inside IPv6. Private LAN cameras (RFC 1918, carrier-grade NAT, IPv6 unique local) need `TCA_ALLOW_PRIVATE_CAMERAS=1` set on the server; a request cannot grant this itself. Loopback additionally needs the camera marked `allow_private_network`. A host name that does not resolve is refused, and every address it resolves to must pass.
- **Network streams go through a local relay:** the decoder only ever talks to `127.0.0.1`; the relay dials an address that passed the check above, so a DNS answer that changes later has no effect. HTTP and RTSP redirects are refused. Over HTTP only video data is passed on, so **HLS (`.m3u8`) and other playlist addresses are not accepted**; use the camera's RTSP or MJPEG address. RTSP runs over TCP. For `https`/`rtsps`, certificates are verified for public addresses and not for LAN ones. A camera that insists on its own host name in RTSP request lines would see the relay's address instead.
- **Model Registry Path Confinement:** `src/traffic_conflict/models/registry.py` confines all registered model artifact paths strictly within `models/` and persists metadata in SQLite (`data/app_state.sqlite` table `model_registry`).
- **Error Sanitization & Rate Limiting:** API 500 JSON responses redact internal host paths, and expensive upload/analyze endpoints apply per-client sliding-window rate limits. The built-in server is a local prototype, not a hardened multi-tenant or internet-facing service.

## 2. Database Backup & Integrity

- Persistent SQLite state lives at `data/app_state.sqlite` (override with `TCA_DB_PATH`).
- Run `python -c "import sys; sys.path.insert(0, 'src'); from traffic_conflict.storage.db import verify_integrity, backup_database; print(verify_integrity()); backup_database('data/backups/manual_backup.sqlite')"` to verify and create an online backup cleanly.

## 3. Compute Profiles (Local CPU-First & Optional Colab GPU)

- The backend probes CPU cores, RAM, disk, CUDA GPU, and optional libraries (`onnxruntime`, `lightgbm`, `transformers`, `eclipse-sumo`).
- On CPU laptops with <= 8 GB RAM (no CUDA), **Lightweight** (`640px`, `ByteTrack`) or **Balanced** (`yolo26s`, `BoT-SORT` GMC) are recommended.
- Heavy workloads (detector fine-tuning on KITTI/VisDrone, multi-topology retraining, FP16 ONNX export) can be offloaded optionally via `scripts/colab_train_and_serve.py` without making live local operation depend on Colab.

## 4. Model Artifact Provisioning

- Detector weights (`models/detector/*.pt`) and the risk estimator (`models/risk/gbm.joblib`) are ignored by Git. A clean clone or build may not contain them; the checked-in risk JSON is metadata only and cannot perform scoring.
- Download the generic detector weights with `python scripts/download_weights.py --all`. Train or provision the risk estimator with the documented dataset/model workflow. Video audit requests fail with a clear missing-model error if the risk model is absent.
- Keep model source, license, version and SHA-256 with any distributed artifact. Training metadata and evaluation run provenance record hashes; the evidence page marks old artifacts unverified until hashes match.
- Before cleaning a workspace, inspect local assets with `python scripts/audit_artifacts.py` (read-only; `--summary` gives category/Git-state totals; `--json` includes details and totals). It reports file paths, sizes, categories and Git state without opening contents or deleting anything. Generated SUMO outputs have their own category. Decide retention only after checking provenance, license, purpose and backups.

## 5. Analytical Scope & Safety Disclaimers

- Outputs are probabilistic traffic safety and operational analytics, not certified enforcement or traffic-signal control signals.
- Signal analysis uses a manually entered phase timeline. The code also contains a colour-based signal-head reader, but no endpoint or screen supplies it a region, so it is not available. Cycles shown are observations, not authoritative controller data.
- Monocular homography metrics carry explicit localization uncertainty bounds (`pos_sigma_m`, `ttc_sigma_s`); `geometrically_inconsistent` target detections are suppressed from triggering false `HIGH RISK` alerts.

## Model files

Model files (`.joblib`, `.pt`) run code when they are loaded. Each one is loaded only if its SHA-256 matches the model registry in the application database.

- The first time the application runs, the files already in `models/` are recorded as trusted. A new database does this again.
- After that, a new or changed file is refused until you register it: `python scripts/register_model.py models/risk/<file> [--activate]`. `train_risk.py`, `train_detector.py` and `download_weights.py` register what they create.
- The active risk model is used by uploads, live cameras, the sandbox and the scripts. A detector replaces the speed profiles' own choice only when you activate it.
- `POST /api/v1/models/register` requires the file's `sha256`.
- Limits: `joblib` and Ultralytics checkpoints are pickle-based (Ultralytics loads with `weights_only=False`), so the hash check establishes that a file is the one you trusted, not that it is safe. The download and detector-training scripts load official checkpoints for which no published hash is checked. Anyone who can write to the database or the code can get around the check.
