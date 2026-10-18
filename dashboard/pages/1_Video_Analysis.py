"""Detected vehicles, track IDs, trajectories and risk overlay for pre-recorded video."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

scene = st.session_state.get("scene")
out = Path("outputs") / str(scene)
if not (out / "events.csv").exists():
    st.info("Pick a scene on the main page first.")
    st.stop()
st.title(f"Scene: {scene}")
events = pd.read_csv(out / "events.csv")
traj = pd.read_csv(out / "trajectories.csv")

video = out / "annotated.mp4"
if video.exists():
    st.video(str(video))
else:
    st.caption("No annotated video for this scene (simulation scenes have none). Showing trajectories instead.")

pick = st.selectbox("Event", events.sort_values("risk_peak", ascending=False).event_id, key="video_event")
ev = events.set_index("event_id").loc[pick]
st.markdown(f"**{ev.summary}**")
st.write(f"Vehicles #{int(ev.track_id_a)} and #{int(ev.track_id_b)}, "
         f"{ev.t_start:.1f}–{ev.t_end:.1f} s, minimum TTC {ev.min_ttc:.2f} s")

window = traj[(traj.t >= ev.t_start - 3) & (traj.t <= ev.t_end + 3)]
pair = window[window.track_id.isin([ev.track_id_a, ev.track_id_b])].copy()
pair["vehicle"] = "#" + pair.track_id.astype(int).astype(str)
fig = px.line(pair, x="x", y="y", color="vehicle", hover_data=["t", "speed"],
              labels={"x": "x (m)", "y": "y (m)"})
fig.add_scatter(x=[ev.x_a, ev.x_b], y=[ev.y_a, ev.y_b], mode="markers",
                marker=dict(size=12, symbol="x"), name="positions at peak risk")
fig.update_yaxes(scaleanchor="x")
st.plotly_chart(fig, width="stretch")
st.line_chart(pair.pivot_table(index="t", columns="vehicle", values="speed"), y_label="speed (m/s)")
