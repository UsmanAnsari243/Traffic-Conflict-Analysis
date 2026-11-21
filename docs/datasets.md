# Datasets

## 1. SUMO simulation (primary evaluation data)
- Source: generated here with SUMO (pip `eclipse-sumo`), 3x3 grid network, `simulation/sumo/`. Licence: our own files.
- 4 scenarios (safe_interaction, potentially_dangerous, near_miss, after_intervention) x seeds, 300 s each, 10 Hz.
- Split by seed (`configs/splits.yaml`): train 1,4,5,6,8 / validation 2 / test 3 / demo 7,11 (demo seeds never used for training).
- Stored: `data/raw/simulation/` (FCD, SSM conflict log, collisions), `data/processed/` (trajectories, features). Not in git.
- Ground truth: SUMO's SSM device (TTC < 1.5 s, PET < 1.0 s) and collisions, `data/processed/ground_truth/`. DRAC is logged but not used: it mostly fires for pairs more than 30 m apart.

## 2. Real traffic video (planned)
- Source: self-recorded fixed-camera clips of a junction (see README, "Recording and calibrating real video").
- To fill in once recorded: location, date, resolution, FPS, number and length of clips, calibration file.
- Stored in `data/raw/videos/` (not in git). Consent / privacy: no faces or plates are stored; only vehicle boxes and trajectories are kept.
- Optional public alternatives for a sanity check: UA-DETRAC (detection/tracking), Ko-PER / inD (trajectories). Check each licence before use.

## 3. Pretrained weights
- YOLOv8n (COCO), Ultralytics, AGPL-3.0, downloaded by `scripts/download_weights.py` into `models/detector/`. Not retrained.
