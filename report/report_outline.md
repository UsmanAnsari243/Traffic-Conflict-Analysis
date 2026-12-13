# Report skeleton (aligned with current YOLO26 + BoT-SORT + Web Studio architecture)

1. **Introduction**: reactive crash latency vs proactive surrogate safety; three questions (did a conflict happen, why, what would reduce the risk).
2. **Related work**: TTC/MTTC/DRAC/PSD/PET surrogate safety measures, YOLO26/BoT-SORT, TreeSHAP, EVT POT, SUMO SSM (`evaluation/results/`).
3. **Method**: stages 01-11 (`docs/architecture.md`); 18-feature kinematic vector; PyrLK odometry & uncertainty propagation; isotonic calibration & kinematic gating.
4. **Data**: 7 SUMO scenarios on 4 road networks (`train/val/test`, `data/manifests/dataset_manifest.json`) + out-of-domain real videos (`data/raw/videos/`).
5. **Evaluation protocol**: independent SUMO SSM ground truth (`172` conflicts across `7` held-out test scenes: `105` TTC, `66` PET, `1` collision); event-level and moment-level metrics.
6. **Results**:
   - Event & moment metrics vs TTC baselines (`evaluation/results/event_level_vs_sumo.csv`, `risk_vs_baseline_sumo_labels.csv`, `comprehensive_metrics.json`).
   - Calibration (`calibration_sumo_labels.csv`) and TreeSHAP attributions (`shap_global.csv`).
   - Held-out test scenarios (`s3`, `s105`) and counterfactual risk reductions.
   - Real-world video evaluation (`data/raw/videos/`, calibration & uncertainty diagnostics).
7. **Limitations**: synthetic-only supervised training (`is_synthetic_only_training: true`); weak recall on uncalibrated rural opposing/arterial crossing topologies; single-actor counterfactual re-timing.
8. **Conclusion and future work**.
