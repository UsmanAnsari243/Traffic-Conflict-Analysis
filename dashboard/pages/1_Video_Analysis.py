"""Event explorer: replay one conflict, see the vehicles' paths and why the model flagged it."""
import plotly.graph_objects as go
import streamlit as st

from components import ui

scene = ui.current_scene()
ev = ui.load_events(scene).sort_values("risk_peak", ascending=False)
traj = ui.load_trajectories(scene)

ui.header("Event explorer", f"{ui.scene_label(scene)} · pick a conflict to see what happened and why it was flagged")
if ev.empty:
    ui.note("No conflicts were detected in this scene.")
    st.stop()

pick = st.selectbox("Conflict event (riskiest first)", ev.event_id, key="video_event",
                    format_func=dict(zip(ev.event_id, ev.label)).get)
e = ev.set_index("event_id").loc[pick]
a, b = int(e.track_id_a), int(e.track_id_b)

ui.note(f"{ui.pill(e.risk_level)}&nbsp; <b>{e.type_name} conflict between vehicle #{a} and vehicle #{b}</b> "
        f"at {ui.fmt_time(e.t_peak)}.<br>{e.reason}.")
ui.kpis([
    ("Risk score", f"{e.risk_peak:.0f}%", f"{e.risk_level} risk"),
    ("Time to collision", ui.fmt_ttc(e.min_ttc), f"danger below {ui.TTC_DANGER} s"),
    ("Gap at peak", f"{e.distance:.1f} m", "distance between vehicles"),
    ("Closing speed", f"{abs(e.closing_speed) * 3.6:.0f} km/h", f"{abs(e.closing_speed):.1f} m/s"),
    ("Duration", f"{max(e.t_end - e.t_start, 0.1):.1f} s", f"{e.t_start:.1f}–{e.t_end:.1f} s"),
])

video = ui.OUT / scene / "annotated.mp4"
if video.exists():
    with ui.panel():
        ui.section("Annotated video", "Boxes show tracked vehicles; the overlay shows live risk.")
        st.video(str(video), start_time=max(int(e.t_start) - 3, 0))

window = traj[(traj.t >= e.t_start - 3) & (traj.t <= e.t_end + 3)]
pair = window[window.track_id.isin([a, b])]
colors = {a: ui.ACCENT, b: ui.ACCENT_2}

left, right = st.columns([3, 2], gap="medium")
with left, ui.panel():
    ui.section("Paths of the two vehicles", "Grey is other traffic. Crosses mark where each vehicle was at peak risk.")
    fig = go.Figure()
    fig.add_scattergl(x=window.x, y=window.y, mode="markers", marker=dict(size=3, color=ui.ROAD),
                      hoverinfo="skip", showlegend=False)
    for tid, (px_, py_) in {a: (e.x_a, e.y_a), b: (e.x_b, e.y_b)}.items():
        p = pair[pair.track_id == tid].sort_values("t")
        fig.add_scatter(x=p.x, y=p.y, mode="lines", name=f"Vehicle #{tid}",
                        line=dict(color=colors[tid], width=2.5), customdata=p[["t", "speed"]],
                        hovertemplate="t %{customdata[0]:.1f} s · %{customdata[1]:.1f} m/s<extra></extra>")
        fig.add_scatter(x=[px_], y=[py_], mode="markers", showlegend=False, hoverinfo="skip",
                        marker=dict(size=13, symbol="x", color=colors[tid], line=dict(color="white", width=2)))
    pad = 15
    fig.update_xaxes(title="x (m)", range=[min(pair.x.min(), e.x_a, e.x_b) - pad, max(pair.x.max(), e.x_a, e.x_b) + pad])
    fig.update_yaxes(title="y (m)", range=[min(pair.y.min(), e.y_a, e.y_b) - pad, max(pair.y.max(), e.y_a, e.y_b) + pad],
                     scaleanchor="x", showgrid=False)
    ui.chart(fig, height=380, legend=True)

with right, ui.panel():
    factors = ui.parse_factors(e.factors)
    ui.section("Why the model flagged it",
               f"{ui.FACTOR_NAMES.get(e.primary_factor, e.primary_factor)} mattered most." if factors else "")
    if factors:
        names = [ui.FACTOR_NAMES.get(k, k) for k in factors]
        fig = ui.bar_list(names, list(factors.values()))
        fig.update_traces(text=[f"+{v:.2f}" for v in factors.values()],
                          hovertemplate="%{y}: +%{x:.2f}<extra></extra>")
        ui.chart(fig, height=200, ygrid=False)
        st.caption("Bar length is how much each factor pushed the risk score up (SHAP contribution).")
    else:
        st.caption("No factor breakdown stored for this event.")

with ui.panel():
    ui.section("Speed of each vehicle", "Shaded band is the conflict window. A falling line means braking.")
    fig = go.Figure()
    fig.add_vrect(x0=e.t_start, x1=max(e.t_end, e.t_start + 0.1), fillcolor=ui.HIGH, opacity=0.08, line_width=0)
    for tid in (a, b):
        p = pair[pair.track_id == tid].sort_values("t")
        fig.add_scatter(x=p.t, y=p.speed * 3.6, mode="lines", name=f"Vehicle #{tid}",
                        line=dict(color=colors[tid], width=2),
                        hovertemplate="%{x:.1f} s · %{y:.0f} km/h<extra>#" + str(tid) + "</extra>")
    fig.update_xaxes(title="time (s)")
    fig.update_yaxes(title="speed (km/h)", rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    ui.chart(fig, height=240, legend=True)
