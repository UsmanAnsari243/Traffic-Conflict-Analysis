# Architecture

```
video ─► 01 detect (YOLOv8n) ─► 02 track (ByteTrack) ─► 03 homography ─► trajectories (m, m/s)
SUMO  ─────────────────────────────────────────────────────────────────►        │
                                                                                 ▼
04 pairwise features: distance, closing speed, TTC, PET, lateral closing, braking, density, in-junction
                                                                                 ▼
05 risk score: gradient-boosted trees, isotonic-calibrated so 60 means about 60% chance of a near miss within 2 s
                                                                                 ▼
events (consecutive high-risk steps) ─► 06 conflict type (rule-based: rear-end, head-on, crossing, lane merge)
                                     ─► 07 SHAP explanation per event (and global importance)
                                     ─► 08 counterfactuals: slow one vehicle 20%, delay it 1 s, minimum slowdown that defuses
                                                                                 ▼
                                                                  dashboards (static ECharts + Streamlit)
```

Both inputs become the same trajectory table after stage 03, so stages 04-08 do not care where data came from.

## Key design decisions
- **Independent ground truth.** The model is trained on SUMO's conflict log, not on a label built from the same TTC feature it uses; evaluation is event-level (was each SUMO conflict warned about in the 5 s before it?).
- **Calibration.** Training subsamples safe rows; an isotonic fit on the validation seed restores true probabilities. Risk levels (10/30/60%) and the event threshold live in `configs/risk.yaml`.
- **Splits by seed**, never by row, so no scene leaks between train and test.
- **Counterfactuals** are replays of the recorded trajectories (smooth yield, not an instant stop) re-scored by the model. They estimate, not re-simulate.
- **Config-driven**: thresholds, splits and SUMO settings are in `configs/*.yaml`, read through `utils/config.py`.

## Known limits
Simulated drivers are rule-based; unsafe lane merges almost never occur; the risk model has not been evaluated on real video.
