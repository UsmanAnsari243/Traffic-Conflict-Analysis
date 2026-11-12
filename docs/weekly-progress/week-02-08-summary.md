# Weeks 2-8: progress summary

| Week | Done |
|---|---|
| 2-3 | YOLOv8n + ByteTrack pipeline, homography calibration, trajectory/motion computation (not yet run on real video). |
| 4 | Pairwise TTC/PET/closing-speed metrics; TTC baseline. |
| 5 | Context features (junction zone, density), GBM risk score, rule-based conflict types. |
| 6 | SHAP explanations; slow-down / delay counterfactuals; minimum-intervention search. |
| 7 | SUMO 3x3 network, 4 scenarios, seeds, SSM ground truth; static and Streamlit dashboards. |
| 8 | Held-out evaluation vs SUMO ground truth, model comparison, ablation, calibration. |

## Blocked / still to do
- Record real video, calibrate, run `run_video.py`, label ~300 frames for MOTA/IDF1.
- Report and slides (skeleton in `report/`).
