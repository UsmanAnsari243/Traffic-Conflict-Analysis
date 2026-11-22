"""Hotspot view: where conflicts cluster in the scene."""
import plotly.graph_objects as go
import streamlit as st

from components import ui

CELL = 20  # metres per hotspot cell

scene = ui.current_scene()
ev = ui.load_events(scene).copy()
traj = ui.load_trajectories(scene)
ui.header("Hotspots", f"{ui.scene_label(scene)} · where on the road conflicts pile up")
if ev.empty:
    ui.note("No conflicts were detected in this scene.")
    st.stop()

ev["mx"], ev["my"] = (ev.x_a + ev.x_b) / 2, (ev.y_a + ev.y_b) / 2
ev["cell"] = list(zip((ev.mx // CELL * CELL + CELL / 2).round(), (ev.my // CELL * CELL + CELL / 2).round()))
cells = ev.groupby("cell").agg(events=("event_id", "size"), high=("risk_level", lambda s: (s == "high").sum()))
cells = cells.sort_values("events", ascending=False)
top = cells.head(5)
top_share = top.events.iloc[0] / len(ev)
top3_share = top.events.head(3).sum() / len(ev)

ui.note(f"<b>In short:</b> the busiest spot, around x {top.index[0][0]:.0f} m, y {top.index[0][1]:.0f} m, "
        f"holds <b>{top_share:.0%}</b> of all conflicts. The top three spots together hold "
        f"<b>{top3_share:.0%}</b>. These are the places to look at first for signals, signs or lane changes.")

left, right = st.columns([2, 1], gap="medium")
with left, ui.panel():
    ui.section("Conflict density on the road",
               "Grey lines are vehicle paths. Brighter amber and orange cells mean more conflicts in that spot.")
    road = traj.iloc[:: max(len(traj) // 40000, 1)]
    fig = go.Figure()
    fig.add_scattergl(x=road.x, y=road.y, mode="markers", marker=dict(size=2, color=ui.ROAD),
                      hoverinfo="skip", showlegend=False)
    fig.add_histogram2d(x=ev.mx, y=ev.my, xbins=dict(size=CELL / 2), ybins=dict(size=CELL / 2),
                        colorscale=[[0, "rgba(240,160,32,0)"], [1e-9, "rgba(251,233,198,0.85)"],
                                    [0.5, "rgba(242,118,42,0.9)"], [1, "rgba(58,29,64,0.95)"]],
                        colorbar=dict(title=dict(text="events", font_size=12), thickness=10, outlinewidth=0),
                        hovertemplate="x %{x} m, y %{y} m: %{z} events<extra></extra>")
    fig.update_xaxes(title="x (m)")
    fig.update_yaxes(title="y (m)", scaleanchor="x", showgrid=False)
    ui.chart(fig, height=460)

with right:
    with ui.panel():
        ui.section("Top 5 hotspots", f"Each spot is a {CELL} × {CELL} m square.")
        labels = [f"x {x:.0f}, y {y:.0f}" for x, y in top.index]
        ui.chart(ui.bar_list(labels, top.events.values), height=200, ygrid=False)
    with ui.panel():
        types = ev.type_name.value_counts()
        ui.section("Conflict types", f"{types.index[0]} is the most common.")
        ui.chart(ui.bar_list(types.index, types.values), height=180, ygrid=False)
