"""Streamlit dashboard. Run with: streamlit run dashboard/app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Traffic Conflict Analysis", layout="wide")
st.title("AI-Based Predictive and Explainable Traffic Conflict Analysis")

OUT = Path("outputs")
scenes = sorted(p.name for p in OUT.iterdir() if (p / "events.csv").exists()) if OUT.exists() else []
if not scenes:
    st.info("No results yet. Run scripts/run_video.py or scripts/run_simulation.py first.")
    st.stop()
scene = st.sidebar.selectbox("Scene", scenes, key="scene")
events = pd.read_csv(OUT / scene / "events.csv")

c1, c2, c3 = st.columns(3)
c1.metric("Conflict events", len(events))
c2.metric("High-risk events", int((events.risk_level == "high").sum()))
c3.metric("Most common type", events.conflict_type.mode()[0] if len(events) else "none")

video = OUT / scene / "annotated.mp4"
if video.exists():
    st.video(str(video))

st.subheader("Events")
show = events.sort_values("risk_peak", ascending=False)
st.dataframe(show[["event_id", "t_start", "t_end", "risk_peak", "risk_level",
                   "conflict_type", "min_ttc", "summary"]], width="stretch")

pick = st.selectbox("Explain an event", show.event_id, key="event")
ev = show.set_index("event_id").loc[pick]
st.markdown(f"### Risk {ev.risk_peak:.0f}% · {ev.conflict_type.replace('_', ' ')}")
st.write(ev.summary)
