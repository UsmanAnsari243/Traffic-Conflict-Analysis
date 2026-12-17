# Multi-Source Dataset Acquisition, 4 TB Google Drive Layout & QA Ingestion Guide

This guide covers how to acquire, checksum-verify, and ingest the 200 GB–1 TB+ multi-source corpus used by `Traffic-Conflict-Analysis` for large-scale detector (`traffic_sota.pt`), tabular risk (`gbm.joblib`, `mlp_gpu.pt`), and temporal sequence risk (`temporal_risk.pt`) training plus dashcam anomaly evaluation.

> [!IMPORTANT]
> **Gated Login & License Policy:** `scripts/ingest_corpus.py` **never** scrapes, automates, or bypasses gated portals. Follow the official registration/download steps below for each dataset you choose to stage. Non-commercial datasets MUST remain outside Git and Docker images and are automatically tagged with `"usage_scope": "non_commercial_research"` and `"commercial_use_allowed": false` in `provenance.json`, `corpus_manifest.json`, and model `.json` sidecars.

---

## 1. Corpus Profiles & Licensing Matrix (`configs/corpus_profiles.yaml`)

| Profile | Target Scale | Datasets Included | `usage_scope` | Use Case |
|---|---|---|---|---|
| `tier_200gb` *(Default Colab Pro)* | ~200 GB | BDD100K (Det+MOT), DoTA/DAD/CCD, AV2 Motion, nuScenes Keyframes, Full NGSIM & Zenodo Songdo, KITTI, COCO-Traffic, Waymo starter shards | `non_commercial_research` | Academic & non-commercial research training |
| `tier_1tb` *(4 TB Drive Scale)* | ~850 GB – 1.1 TB | All of `tier_200gb` + Waymo Open shards (~500 GB), LevelXData (`highD`/`inD`/`rounD`/`exiD`), INTERACTION, BDD100K 40s video subset, nuScenes sweeps | `non_commercial_research` | Full-scale Colab L4/A100 experiments |
| `commercial_clean` | ~40 GB | Full USDOT NGSIM (Public Domain), Full Zenodo Songdo (`CC-BY-4.0`), COCO-2017 Traffic (`CC-BY-4.0`), Eclipse SUMO synthetic outputs | `agpl_commercial_clean` | Redistribution-safe AGPL-3.0 builds & Docker |

---

## 2. 4 TB Google Drive Directory Layout

Mount Google Drive in Colab at `/content/drive` and organize storage under `/content/drive/MyDrive/traffic_conflict_ai/` (or set `CORPUS_ROOT` / `ARTIFACT_DIR` locally):

```text
/content/drive/MyDrive/traffic_conflict_ai/
├── raw/                          # User-downloaded archives & extracted raw portals
│   ├── bdd100k/                  # images/100k/{train,val,test}, labels/det_20/, labels/box_track_20/
│   ├── waymo/                    # motion/ & perception/ TFRecords or exported CSV/Parquet shards
│   ├── nuscenes/                 # v1.0-trainval*/ & samples/ & exported trajectory/detection files
│   ├── av2/                      # motion/train|val|test/ scenario_<id>.parquet
│   ├── dota/                     # annotations/ & frames/ (or videos/)
│   ├── dad/                      # annotations/ & videos/
│   ├── ccd/                      # Crash-1500.txt & frames/ or videos/
│   ├── highd/                    # data/*_tracks.csv, *_tracksMeta.csv, *_recordingMeta.csv
│   ├── ind/                      # data/*_tracks.csv
│   ├── round/                    # data/*_tracks.csv
│   ├── exid/                     # data/*_tracks.csv
│   ├── interaction/              # recorded_trackfiles/*.csv
│   ├── ngsim_full/               # Full FHWA NGSIM CSV/Parquet dumps
│   ├── zenodo_full/              # Songdo CSV/ZIP archives from 10.5281/zenodo.13828383
│   ├── kitti/                    # training/image_2/, training/label_2/ (or YOLO export)
│   └── coco_traffic/             # train2017/, val2017/, annotations/instances_*.json
├── corpus/                       # Output of scripts/ingest_corpus.py (--out-dir)
│   ├── corpus_manifest.json      # Unified leakage-free splits, SHA-256 & usage_scope
│   ├── dashcam_events.parquet    # Unified DoTA + DAD + CCD frame-level anomaly ground truth
│   ├── bdd100k/                  # Unified 6-class YOLO labels + data.yaml + mot.parquet + provenance.json
│   └── trajectories/             # Per-dataset 10 Hz TRAJ_COLUMNS & 18-feature parquets + provenance.json
└── artifacts/                    # ARTIFACT_DIR (persistent across Colab disconnects)
    ├── checkpoints/              # Resumable latest.pt / best.pt / YOLO weights/last.pt
    ├── models/                   # traffic_sota.pt, mlp_gpu.pt, temporal_risk.pt, gbm.joblib
    ├── logs/                     # experiments.jsonl
    └── evaluation/               # ablation_report.{csv,json,md}, dashcam_eval.json
```

---

## 3. Step-by-Step Dataset Acquisition Instructions

### 3.1 UC Berkeley BDD100K (~30 GB Det+MOT; >1 TB with 40s videos) — *Non-Commercial Research*
1. Create a free research account and agree to the **UC Berkeley / BAIR Non-Commercial Research License** at **https://bdd-data.berkeley.edu/**.
2. Download from the official BDD100K portal (HTTP, BitTorrent, or official Google Drive mirror):
   - `bdd100k_images_100k.zip` (~7 GB)
   - `bdd100k_det_20_labels_trainval.zip` (100K Detection 2D boxes)
   - `bdd100k_mot_20_labels_trainval.zip` & `bdd100k_images_20_track.zip` (~20 GB, optional for MOT)
   - *(Tier 1 TB only)* `bdd100k_videos_train_*.zip`
3. Extract into `raw/bdd100k/` so `images/100k/{train,val,test}` and `labels/det_20/{train,val}.json` (or `bdd100k_labels_images_{train,val}.json`) exist.
4. Ingest & map to canonical 6 classes (`pedestrian`/`rider`→`person`, `bike`→`bicycle`, `motor`→`motorcycle`, dropping `traffic light`/`traffic sign`/`train`):
   ```bash
   python scripts/ingest_corpus.py --dataset bdd100k --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/bdd100k --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus --verify-checksums
   ```

### 3.2 Waymo Open Dataset (~25 GB starter shards to 500 GB–1.1 TB) — *Non-Commercial Research*
1. Register and accept the **Waymo Open Dataset Non-Commercial License** at **https://waymo.com/open/** (using your Google account).
2. Authenticate `gsutil` in Colab or locally (`gcloud auth login` or Colab `google.colab.auth.authenticate_user()`).
3. Copy selected Perception (`v1.4.3` / `v2.0.1`) or Motion (`v1.2.1`) shards straight to Google Drive (no local disk needed):
   ```bash
   # Example: copy 20 Motion TFRecord/Parquet shards (~25 GB) or more for tier_1tb
   gsutil -m cp "gs://waymo_open_dataset_motion_v_1_2_1/uncompressed/tf_example/training/training_tfexample.tfrecord-0000*-of-01000" /content/drive/MyDrive/traffic_conflict_ai/raw/waymo/motion/train/
   gsutil -m cp "gs://waymo_open_dataset_motion_v_1_2_1/uncompressed/tf_example/validation/validation_tfexample.tfrecord-0000*-of-00150" /content/drive/MyDrive/traffic_conflict_ai/raw/waymo/motion/val/
   ```
   *(If using Waymo Modular v2.0 Parquet tables, copy `lidar_box` / `camera_box` / `stats` Parquet shards directly to `raw/waymo/`.)*
4. Convert exported Waymo trajectory CSV/Parquet shards into 10 Hz `TRAJ_COLUMNS`:
   ```bash
   python scripts/ingest_corpus.py --dataset waymo --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/waymo --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus --verify-checksums
   ```

### 3.3 nuScenes (~58 GB Keyframes; ~1.3 TB Full Sweeps) — *CC BY-NC-SA 4.0*
1. Register at **https://www.nuscenes.org/** and accept the **CC BY-NC-SA 4.0** terms.
2. From the Download page, download the US/Asia AWS S3 links for **Trainval Metadata** (`v1.0-trainval_meta.tgz`) and **Keyframes** (`v1.0-trainval01_blobs.tgz` through `10` or camera-only keyframes).
3. Extract into `raw/nuscenes/` and export/stage trajectory tables (`*.parquet` / `*.csv` / `sample_annotation` exports) for ingestion:
   ```bash
   python scripts/ingest_corpus.py --dataset nuscenes --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/nuscenes --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus --verify-checksums
   ```

### 3.4 Argoverse 2 (AV2 Motion ~45 GB; Sensor 200 GB–1 TB) — *CC BY-NC-SA 4.0*
1. Review the **CC BY-NC-SA 4.0** license at **https://www.argoverse.org/av2.html**.
2. Install `s5cmd` (`pip install s5cmd` or binary) and download from the official public S3 bucket (`--no-sign-request`):
   ```bash
   s5cmd --no-sign-request cp "s3://argoverse/datasets/av2/motion-forecasting/*" /content/drive/MyDrive/traffic_conflict_ai/raw/av2/motion/
   ```
3. Ingest native AV2 `scenario_*.parquet` files (automatically preserves `<city>_<log_id>` disjointness):
   ```bash
   python scripts/ingest_corpus.py --dataset av2 --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/av2/motion --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus --verify-checksums
   ```

### 3.5 DoTA, DAD & CCD Dashcam Anomaly Benchmarks (~15–40 GB combined) — *Academic / Non-Commercial*
1. **DoTA (Detection of Traffic Anomaly):** Visit **https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly**, accept the academic terms, and download the annotation JSONs (`annotations/`) and video frames (`frames/` or `videos/`) into `raw/dota/`.
2. **DAD (Dashcam Accident Dataset):** Visit **https://aliensunmin.github.io/project/dashcam/**, request/download the official Google Drive release (`videos/` + temporal annotation list) into `raw/dad/`.
3. **CCD (Car Crash Dataset):** Visit **https://github.com/Cogito2012/CarCrashDataset**, download `Crash-1500.txt`, normal clip list, and frames/videos into `raw/ccd/`.
4. Ingest into canonical `dashcam_events.parquet`:
   ```bash
   python scripts/ingest_corpus.py --dataset dota --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/dota --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus
   python scripts/ingest_corpus.py --dataset dad --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/dad --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus
   python scripts/ingest_corpus.py --dataset ccd --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/ccd --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus
   ```

### 3.6 LevelXData (`highD`, `inD`, `rounD`, `exiD`) & INTERACTION (~30–70 GB) — *Academic DUA*
1. **LevelXData:** Request access for non-commercial academic research at **https://levelxdata.com/** (`highD`, `inD`, `rounD`, `exiD`). Download the ZIP archives and extract `*tracks.csv` + `*recordingMeta.csv` into `raw/highd/`, `raw/ind/`, `raw/round/`, `raw/exid/`.
2. **INTERACTION:** Apply for academic access at **https://interaction-dataset.com/** and place `recorded_trackfiles/*.csv` in `raw/interaction/`.
3. Ingest with location-ID disjoint splitting:
   ```bash
   python scripts/ingest_corpus.py --dataset ind --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/ind --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus
   python scripts/ingest_corpus.py --dataset highd --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/highd --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus
   python scripts/ingest_corpus.py --dataset interaction --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/interaction --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus
   ```

### 3.7 Full USDOT NGSIM (~4 GB) — *Public Domain (Commercial-Clean)*
1. Download the full multi-hour NGSIM CSV/Parquet archives (`US-101`, `I-80`, `Lankershim`, `Peachtree`) from **https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj** (Export → CSV) or use the existing open API fetcher with an uncapped row limit:
   ```bash
   python scripts/prepare_real_data.py --ngsim --max-rows 250000 --out-dir /content/drive/MyDrive/traffic_conflict_ai/raw/ngsim_full
   python scripts/ingest_corpus.py --dataset ngsim_full --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/ngsim_full --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus
   ```

### 3.8 Zenodo Songdo (`10.5281/zenodo.13828383`, ~4 GB) — *CC-BY-4.0 (Commercial-Clean)*
1. Download the full multi-day intersection CSV/ZIP archives from **https://zenodo.org/records/13828383** (or use `scripts/prepare_real_data.py --zenodo --max-files 20`).
2. Ingest into the corpus:
   ```bash
   python scripts/ingest_corpus.py --dataset zenodo_full --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/zenodo_full --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus
   ```

### 3.9 KITTI & COCO-Traffic (~30 GB)
- **KITTI (`CC BY-NC-SA 3.0`, Non-Commercial):** Download 2D Object Detection images & labels (`data_object_image_2.zip`, `data_object_label_2.zip`) from **https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d** (or stage via `python scripts/train_detector.py --dataset kitti --prepare-only --allow-download`), then ingest with `--dataset kitti`.
- **COCO-2017 Traffic (`CC-BY-4.0`, Commercial-Clean):** Download `train2017.zip`, `val2017.zip`, and `annotations_trainval2017.zip` from **https://cocodataset.org/** (or stage via `--dataset coco_traffic --prepare-only --allow-download`), then ingest with `--dataset coco_traffic`.

---

## 4. Checksum Verification & End-to-End Ingestion Workflow

1. **Verify raw download checksums** before ingesting:
   - Linux / Colab: `sha256sum -c checksums.sha256`
   - Windows PowerShell: `Get-FileHash .\archive.zip -Algorithm SHA256`
   - Or pass a JSON checksum manifest (`{"relative/path": "sha256hex"}`) to `scripts/ingest_corpus.py --verify-checksums --checksums-file checksums.json`.
2. **Run unified profile ingestion & leakage-free manifest generation:**
   ```bash
   python scripts/ingest_corpus.py --dataset all --profile tier_200gb \
       --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw \
       --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus \
       --verify-checksums
   ```
3. **Train & evaluate on the curated corpus:**
   - Detector: `python scripts/train_detector.py --corpus-manifest /content/drive/MyDrive/traffic_conflict_ai/corpus/corpus_manifest.json --arch auto --epochs 40 --imgsz 960`
   - Risk (`gbm`, `mlp_gpu`, `temporal_gru`): `python scripts/train_risk.py --corpus-manifest /content/drive/MyDrive/traffic_conflict_ai/corpus/corpus_manifest.json --model-type temporal_gru --out /content/drive/MyDrive/traffic_conflict_ai/artifacts/models/temporal_risk.pt`
   - Dashcam Event Eval: `python scripts/evaluate.py --out-dir /content/drive/MyDrive/traffic_conflict_ai/artifacts/evaluation --dashcam-events /content/drive/MyDrive/traffic_conflict_ai/corpus/dashcam_events.parquet`
   - Full Ablations: `python scripts/run_ablations.py --corpus-manifest /content/drive/MyDrive/traffic_conflict_ai/corpus/corpus_manifest.json --out-dir /content/drive/MyDrive/traffic_conflict_ai/artifacts/evaluation`
