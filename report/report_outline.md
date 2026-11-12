# Report skeleton (fill the bracketed parts)

1. **Introduction**: problem (near misses are the data crashes don't give), three questions (did it happen, why, what would help).
2. **Related work**: TTC/PET surrogate safety measures, YOLO/ByteTrack, SHAP, SUMO SSM. [add 6-10 citations]
3. **Method**: stages 01-08 (`docs/architecture.md`); features table; labels; calibration.
4. **Data**: SUMO scenarios and splits (`docs/datasets.md`); real video [describe once recorded].
5. **Evaluation protocol**: ground truth = SUMO SSM; event-level metrics; seed-based split; baselines.
6. **Results**
   - Table: TTC baselines vs ML (README results table; `evaluation/results/event_level_vs_sumo.csv`).
   - Fig: `figures/event_level.png`, `figures/calibration.png`, `figures/shap_global.png`.
   - Model comparison and ablation (`model_comparison.csv`, `ablation.csv`).
   - Scenario comparison: SUMO conflicts safe 3, potentially dangerous 47, near miss 81, after intervention 25 (-69%).
   - Counterfactuals: delay cuts head-on risk ~46%, crossing ~18%, rear-end ~1%; slow-down 21-57%; median minimum slowdown ~45% rear-end/crossing, ~10% head-on.
   - [Real-video results: tracking MOTA/IDF1, qualitative events]
7. **Limitations**: simulation only; one test seed; lane-merge class unvalidated; lead time ~ baseline; counterfactuals are model estimates.
8. **Conclusion and future work**.
