"""Scene overview: how many conflicts, how risky, when and what kind."""
import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from components import ui

scene = ui.current_scene()
ev = ui.load_events(scene)
traj = ui.load_trajectories(scene)
n = len(ev)
minutes = (traj.t.max() - traj.t.min()) / 60
n_high = int((ev.risk_level == "high").sum())
ttc = ev.min_ttc.replace([np.inf, -np.inf], np.nan)
n_danger = int((ttc < ui.TTC_DANGER).sum())

ui.header("Overview", f"{ui.scene_label(scene)} · {n:,} conflict events found in "
                      f"{minutes:.0f} minutes of traffic ({traj.track_id.nunique():,} vehicles)", scene=True)
if n == 0:
    ui.note("No conflicts were detected in this scene. Every vehicle kept a safe distance.")
    st.stop()

top_type = ev.type_name.value_counts()
ui.note(f"<b>In short:</b> the system found <b>{n:,}</b> moments where two vehicles were on course to collide. "
        f'<span class="danger">{n_high:,} of them ({n_high / n:.0%}) are high risk</span>. '
        f'<span class="danger">{n_danger:,} came within {ui.TTC_DANGER} seconds of impact</span>. '
        f"The most common situation is <b>{top_type.index[0].lower()}</b> traffic "
        f"({top_type.iloc[0]:,} events).")

ui.kpis([
    ("High-risk events", f"{n_high:,}", f"of {n:,} conflicts", "danger"),
    ("Conflicts per minute", f"{n / max(minutes, 1e-9):.1f}", "across the whole scene"),
    ("Closest call", ui.fmt_ttc(ttc.min()) if ttc.notna().any() else "—", "shortest time to collision",
     "danger" if ttc.notna().any() and ttc.min() < ui.TTC_DANGER else ""),
    ("Typical risk score", f"{ev.risk_peak.median():.0f}%", "median of all events"),
    ("Most common type", top_type.index[0], f"{top_type.iloc[0] / n:.0%} of events"),
])

# ---- when / what kind ----
left, right = st.columns([2, 1], gap="medium")
with left, ui.panel():
    ev["minute"] = (ev.t_peak // 60).astype(int)
    per_min = ev.groupby(["minute", "risk_level"]).size().unstack(fill_value=0)
    busiest = per_min.sum(axis=1).idxmax()
    ui.section("When conflicts happen",
               f"Busiest minute: {busiest}:00–{busiest + 1}:00 with {per_min.sum(axis=1).max()} events.")
    fig = go.Figure()
    for level in ["high", "medium"]:
        if level in per_min:
            fig.add_bar(x=per_min.index, y=per_min[level], name=f"{level.capitalize()} risk",
                        marker=dict(color=ui.LEVEL_COLORS[level], line=dict(color="white", width=1)),
                        hovertemplate="Minute %{x}: %{y} " + level + "-risk events<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="minute of recording", dtick=1 if per_min.index.max() <= 12 else None)
    fig.update_yaxes(title="events")
    ui.chart(fig, height=270, legend=True)

with right, ui.panel():
    ui.section("What kind of conflict", f"{top_type.index[0]} accounts for {top_type.iloc[0] / n:.0%}.")
    ui.chart(ui.bar_list(top_type.index, top_type.values), height=270, ygrid=False)

# ---- how risky / how close ----
left, right = st.columns(2, gap="medium")
with left, ui.panel():
    ui.section("How risky are the events", f"Half the events score above {ev.risk_peak.median():.0f}%.")
    fig = go.Figure(go.Histogram(x=ev.risk_peak, xbins=dict(start=0, end=100.01, size=5),
                                 marker=dict(color=ui.ACCENT, line=dict(color="white", width=1)),
                                 hovertemplate="%{x}%: %{y} events<extra></extra>"))
    lo = math.floor(ev.risk_peak.min() / 10) * 10
    fig.update_xaxes(title="risk score (%)", range=[lo, 101], ticksuffix="%")
    fig.update_yaxes(title="events")
    for level, cut in ui.LEVEL_CUTS.items():
        if cut > lo:
            ui.ref_line(fig, cut, f"{level} from here")
    ui.chart(fig, height=250)

with right, ui.panel():
    ui.section("How close did vehicles get",
               f"{n_danger:,} events ({n_danger / n:.0%}) dropped below {ui.TTC_DANGER} s to impact.")
    shown = ttc.dropna().clip(upper=6)
    fig = go.Figure(go.Histogram(x=shown, xbins=dict(start=0, end=6.01, size=0.25),
                                 marker=dict(color=ui.ACCENT, line=dict(color="white", width=1)),
                                 hovertemplate="%{x} s: %{y} events<extra></extra>"))
    fig.update_xaxes(title="time to collision (s), 6 = 6 or more", range=[0, 6.1])
    fig.update_yaxes(title="events")
    ui.ref_line(fig, ui.TTC_DANGER, "danger zone ←", color=ui.HIGH)
    ui.chart(fig, height=250)

# ---- riskiest events ----
with ui.panel():
    ui.section("Riskiest events", "Open the Event explorer to replay any of them.")
    top = ev.sort_values("risk_peak", ascending=False).head(10)
    st.dataframe(
        top.assign(when=top.t_peak.map(ui.fmt_time), level=top.risk_level.str.capitalize())[
            ["risk_peak", "level", "type_name", "when", "min_ttc", "reason"]],
        hide_index=True, width="stretch",
        column_config={
            "risk_peak": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%.0f%%",
                                                         width="small"),
            "level": st.column_config.TextColumn("Level", width="small"),
            "type_name": st.column_config.TextColumn("Type", width="small"),
            "when": st.column_config.TextColumn("At", width="small", help="minutes:seconds into the recording"),
            "min_ttc": st.column_config.NumberColumn("Time to collision", format="%.1f s", width="small"),
            "reason": st.column_config.TextColumn("Why it was flagged", width="large"),
        })
    st.page_link("pages/1_Video_Analysis.py", label="Open Event explorer", icon=":material/arrow_forward:")
