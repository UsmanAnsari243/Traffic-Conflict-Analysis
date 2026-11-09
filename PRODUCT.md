# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Existing: Streamlit dashboard (`dashboard/`, Plotly charts, custom CSS in `dashboard/components/ui.py`) and a static HTML/CSS/JS site (`frontend/`, ECharts-style charts in `assets/js/charts.js`, data from `frontend/data/dashboard.json`). Both stay; the redesign gives them one shared look.

## Users

Primary: course examiners and classmates viewing a semester project demo on a laptop or projector. Secondary (imagined real user): a traffic analyst reviewing near-miss incidents at a junction.

## Product Purpose

Pre-recorded traffic videos and SUMO simulations go through an eight-stage pipeline (detect, track, trajectories, risk features, risk score, classification, explanation, counterfactual intervention). The interface answers: did a dangerous interaction occur, why was it dangerous, and what could have reduced the risk. Success: an examiner understands those three answers within seconds and trusts the numbers.

## Positioning

Not just a detector: every flagged conflict comes with a plain-language reason and a tested "what if" (slow down 20%, delay 1 s) showing how much risk drops.

## Operating Context

Pages: Overview, Video Analysis, Simulation Scenarios, Counterfactuals, Hotspots. Scenes are named like `near_miss_s7`. Risk levels: medium (60+) and high (80+). Conflict types: crossing, head-on, rear-end, unsafe lane merge. Data and models are not in git; outputs are generated locally.

## Capabilities and Constraints

Must keep all current pages, charts, data bindings and the one-command `run_all.py` flow. Demo data is real pipeline output; do not invent figures. Team: three students (CV/tracking, risk AI, simulation/explainability/interface).

## Brand Commitments

Project title: "AI-Based Predictive and Explainable Traffic Conflict Analysis". User rejected blue (and teal/cyan-leaning accents) as an AI-default pick. User wants dark, minimalist, classy, with beautiful headers.

## Product Principles

1. Answer the three questions (did it happen, why, what would help) before showing anything else.
2. Risk colors mean risk only; decoration never borrows them.
3. Show evidence, not claims: real events, real trajectories, real before/after numbers.
4. Quiet by default, one confident moment per page.

## Accessibility & Inclusion

Readable on a projector: strong contrast, no color-only risk encoding (pair color with a label).
