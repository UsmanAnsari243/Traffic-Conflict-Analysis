"""Hotspot view: where conflicts cluster in the scene."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

scene = st.session_state.get("scene")
path = Path("outputs") / str(scene) / "events.csv"
if not path.exists():
    st.info("Pick a scene on the main page first.")
    st.stop()
ev = pd.read_csv(path)
ev["mx"], ev["my"] = (ev.x_a + ev.x_b) / 2, (ev.y_a + ev.y_b) / 2
st.title("Conflict hotspots")
fig = px.density_heatmap(ev, x="mx", y="my", nbinsx=30, nbinsy=30,
                         labels={"mx": "x (m)", "my": "y (m)"})
fig.update_yaxes(scaleanchor="x")
st.plotly_chart(fig, width="stretch")
st.bar_chart(ev.conflict_type.value_counts())
