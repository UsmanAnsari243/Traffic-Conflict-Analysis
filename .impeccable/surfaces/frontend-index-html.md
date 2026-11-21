---
version: 1
slug: "frontend-index-html"
primary_target: "frontend/index.html"
related_targets: ["dashboard/components/ui.py"]
---

## Scope
Operate surface: Streamlit dashboard + static frontend/, one shared look. Audience: course examiners on laptop/projector.

## Direction contract
THESIS: A traffic-safety tool should look like the road it studies. Night asphalt, thermoplastic paint, one centre-line yellow. Refuses the dark-grey-plus-neon-accent dashboard and blue/teal AI accents.
OWN-WORLD: Tarmac near-black (#0e0f10, surfaces #151617/#1c1e1f), road-paint warm white ink (#f1eee3), centre-line yellow (#f4cf25) as the single brand accent, risk reserved: high #ff5040, medium #ff9b2f, good #5fbf8a. Overpass (highway-sign face) for UI/headings, Overpass Mono for figures and labels. Lane-marking vocabulary: dashed centre-line dividers, solid edge line on the sidebar, reflector-stud dots for active state. Flat surfaces, hairlines, no glass, no gradients.
STORY: Examiner sees within seconds: a dangerous interaction occurred, why, and how much a tested change cuts the risk.
FIRST VIEWPORT: Left sidebar (brand, scene select, nav, glossary) with a solid white edge line; main: large sign-face page title over a dashed yellow centre-line, one-sentence answer callout, summary strip with the lead figure in yellow, then charts.
FORM: Night Tarmac (impeccable's pick, rank 1 of 7), seed:fc07f6b140293570.
FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
