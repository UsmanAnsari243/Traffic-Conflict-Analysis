"""Run / compare the controlled SUMO scenarios."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

SCENARIOS = ["safe_interaction", "potentially_dangerous", "near_miss", "after_intervention"]
st.title("Controlled scenarios")
rows = []
for d in sorted(Path("outputs").glob("*_s*")):
    scenario = d.name.rsplit("_s", 1)[0]
    if scenario in SCENARIOS and (d / "events.csv").exists():
        ev = pd.read_csv(d / "events.csv")
        for level in ["medium", "high"]:
            rows.append({"scenario": scenario, "scene": d.name, "risk level": level,
                         "events": int((ev.risk_level == level).sum())})
if not rows:
    st.info("Run e.g. `python scripts/run_simulation.py --scenario near_miss --seed 7` for each scenario first.")
    st.stop()
df = pd.DataFrame(rows)
per_scenario = df.groupby(["scenario", "risk level"], as_index=False).events.mean()
fig = px.bar(per_scenario, x="scenario", y="events", color="risk level", barmode="stack",
             category_orders={"scenario": SCENARIOS}, labels={"events": "events per run (mean)"})
st.plotly_chart(fig, width="stretch")
st.dataframe(df.pivot_table(index="scene", columns="risk level", values="events"), width="stretch")
