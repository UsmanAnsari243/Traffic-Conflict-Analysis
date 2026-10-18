# Architecture

Pipeline (from the proposal):

01 Vehicle Detection -> 02 Vehicle Tracking -> 03 Trajectory and Motion -> 04 Context-Aware Risk
-> 05 Risk Score -> 06 Conflict Classification -> 07 Explainable Analysis -> 08 Counterfactual Intervention

Inputs: pre-recorded traffic videos and SUMO simulated scenarios. Both are converted to the same trajectory format after stage 03, so stages 04-08 do not care where data came from.
