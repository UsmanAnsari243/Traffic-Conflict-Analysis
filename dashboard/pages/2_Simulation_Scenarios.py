"""Compare the controlled SUMO scenarios side by side."""
from pathlib import Path

import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from components import ui

SCENARIOS = ["safe_interaction", "potentially_dangerous", "near_miss", "after_intervention"]
NAMES = {s: s.replace("_", " ").capitalize() for s in SCENARIOS}

ui.header("Compare scenarios", "Four controlled traffic simulations, from calm traffic to near misses, "
                               "plus the same junction after a safety fix")
rows = []
for d in sorted(Path("outputs").glob("*_s*")):
    scenario = d.name.rsplit("_s", 1)[0]
    if scenario in SCENARIOS and (d / "events.csv").exists():
        ev = ui.load_events(d.name)
        rows.append({"scenario": scenario, "scene": d.name, "events": len(ev),
                     "high": int((ev.risk_level == "high").sum()),
                     "medium": int((ev.risk_level == "medium").sum()),
                     "median_risk": ev.risk_peak.median() if len(ev) else 0.0})
if not rows:
    ui.note("No simulation results yet. Run e.g. <code>python scripts/run_simulation.py --scenario near_miss "
            "--seed 7</code> for each scenario first.")
    st.stop()

df = pd.DataFrame(rows)
per = df.groupby("scenario")[["events", "high", "medium", "median_risk"]].mean().reindex(
    [s for s in SCENARIOS if s in df.scenario.values])
runs = df.groupby("scenario").size()

if {"near_miss", "after_intervention"} <= set(per.index):
    before, after = per.loc["near_miss", "high"], per.loc["after_intervention", "high"]
    change = (after - before) / before if before else 0
    ui.note(f"<b>In short:</b> after the safety fix, high-risk events go from <b>{before:.0f}</b> to "
            f"<b>{after:.0f}</b> per run ({change:+.0%}) compared with the near-miss scenario.")

ui.kpis([(NAMES[s], f"{r.high:.0f}", f"high-risk of {r.events:.0f} events") for s, r in per.iterrows()],
        lead=list(per.index).index("after_intervention") if "after_intervention" in per.index else 0)

left, right = st.columns([3, 2], gap="medium")
with left, ui.panel():
    worst = per.high.idxmax()
    ui.section("Conflicts per run by risk level",
               f"{NAMES[worst]} produces the most high-risk events ({per.high.max():.0f} per run).")
    fig = go.Figure()
    for level in ["high", "medium"]:
        fig.add_bar(x=[NAMES[s] for s in per.index], y=per[level], name=f"{level.capitalize()} risk",
                    marker=dict(color=ui.LEVEL_COLORS[level], line=dict(color="white", width=1)),
                    hovertemplate="%{x}: %{y:.0f} " + level + "-risk events<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="events per run")
    ui.chart(fig, height=300, legend=True)

with right, ui.panel():
    share = (per.high / per.events.where(per.events > 0)).fillna(0) * 100
    share = share.sort_values(ascending=False)
    ui.section("Share of events that are high risk", f"Highest in {NAMES[share.index[0]].lower()}.")
    ui.chart(ui.bar_list([NAMES[s] for s in share.index], share.values, suffix="%"), height=300, ygrid=False)

with ui.panel():
    ui.section("Every run", "Pick a run in the sidebar to see it in detail.")
    st.dataframe(
        df.assign(scenario=df.scenario.map(NAMES), scene=df.scene.map(ui.scene_label))[
            ["scenario", "scene", "events", "high", "medium", "median_risk"]],
        hide_index=True, width="stretch",
        column_config={
            "scenario": "Scenario", "scene": "Run",
            "events": st.column_config.NumberColumn("Conflicts"),
            "high": st.column_config.NumberColumn("High risk"),
            "medium": st.column_config.NumberColumn("Medium risk"),
            "median_risk": st.column_config.NumberColumn("Median risk score", format="%.0f%%"),
        })
    st.caption(f"{len(df)} runs across {len(runs)} scenarios.")
