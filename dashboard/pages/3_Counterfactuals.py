"""What-if analysis: original vs modified scenario and risk reduction."""
import plotly.graph_objects as go
import streamlit as st

from components import ui

scene = ui.current_scene()
cf = ui.load_counterfactuals(scene)
ui.header("What-if analysis", f"{ui.scene_label(scene)} · would a small change have prevented the conflict?")
if cf is None or cf.empty:
    ui.note("No what-if results for this scene. Run the full analysis (step 5 in TESTING.md) to create them.")
    st.stop()

ev = ui.load_events(scene).set_index("event_id")
cf = cf.assign(name=cf.intervention.map(ui.INTERVENTION_NAMES).fillna(cf.intervention))
best = cf.loc[cf.groupby("event_id").reduction_pct.idxmax()].sort_values("risk_before", ascending=False)
n = len(best)
defused = int((best.risk_after < ui.LEVEL_CUTS["medium"]).sum())
winner = best.name.value_counts()

ui.note(f"<b>How this works:</b> each risky event is replayed with one vehicle changed — driving 20% slower, "
        f"or arriving 1 second later — and the model scores it again. "
        f"<b>{defused} of {n}</b> events tested drop below the medium-risk line with the best change.")

ui.kpis([
    ("Events defused", f"{defused} of {n}", f"risk brought under {ui.LEVEL_CUTS['medium']}%"),
    ("Average risk cut", f"{best.reduction_pct.mean():.0f} pts", "using the best change per event"),
    ("Risk before → after", f"{best.risk_before.mean():.0f}% → {best.risk_after.mean():.0f}%", "average of tested events"),
    ("Most effective change", winner.index[0], f"best for {winner.iloc[0]} of {n} events"),
])

left, right = st.columns([3, 2], gap="medium")
with left, ui.panel():
    ui.section("Risk before and after the best change",
               "Grey dot is the original risk, blue dot is the risk after the change. A longer line means a bigger win.")
    shown = best.head(15).iloc[::-1]
    labels = [f"{ev.type_name.get(i, '')} at {ui.fmt_time(ev.t_peak.get(i, 0))} "
              f"(#{int(ev.track_id_a.get(i, 0))}, #{int(ev.track_id_b.get(i, 0))})" for i in shown.event_id]
    fig = go.Figure()
    for (_, r), y in zip(shown.iterrows(), labels):
        fig.add_shape(type="line", x0=r.risk_after, x1=r.risk_before, y0=y, y1=y,
                      line=dict(color=ui.ROAD, width=2))
    fig.add_scatter(x=shown.risk_before, y=labels, mode="markers", name="Original",
                    marker=dict(size=10, color=ui.MUTED), hovertemplate="Original: %{x:.0f}%<extra></extra>")
    fig.add_scatter(x=shown.risk_after, y=labels, mode="markers", name="After change",
                    marker=dict(size=10, color=ui.ACCENT, line=dict(color="white", width=1.5)),
                    customdata=shown.name, hovertemplate="%{customdata}: %{x:.0f}%<extra></extra>")
    ui.ref_line(fig, ui.LEVEL_CUTS["medium"], "medium risk")
    fig.update_xaxes(title="risk score (%)", range=[0, 103], ticksuffix="%", showgrid=True, gridcolor=ui.GRID)
    fig.update_yaxes(tickfont=dict(size=12, color=ui.INK), tickmode="array", tickvals=labels)
    fig.update_layout(meta={"left": 12 + 7 * max(map(len, labels))})
    ui.chart(fig, height=max(260, 26 * len(shown) + 60), legend=True, ygrid=False)

with right, ui.panel():
    by = cf.groupby("name").reduction_pct.mean().sort_values(ascending=False)
    ui.section("Average risk cut by change", f"{by.index[0]} cuts risk the most on average.")
    fig = ui.bar_list(by.index, by.values, suffix=" pts")
    ui.chart(fig, height=160, ygrid=False)
    st.caption("Points are percentage points of risk score removed, averaged over every event tested.")

with ui.panel():
    ui.section("All tested events", "The best change found for each event.")
    st.dataframe(
        best.assign(when=best.event_id.map(lambda i: ui.fmt_time(ev.t_peak.get(i, 0))),
                    type=best.event_id.map(lambda i: ev.type_name.get(i, "")),
                    vehicle=best.vehicle.map(lambda v: f"#{v}"))[
            ["when", "type", "vehicle", "name", "risk_before", "risk_after", "reduction_pct"]],
        hide_index=True, width="stretch",
        column_config={
            "when": st.column_config.TextColumn("At", width="small"),
            "type": st.column_config.TextColumn("Type", width="small"),
            "vehicle": st.column_config.TextColumn("Vehicle changed", width="small"),
            "name": st.column_config.TextColumn("Change", width="small"),
            "risk_before": st.column_config.NumberColumn("Risk before", format="%.0f%%"),
            "risk_after": st.column_config.ProgressColumn("Risk after", min_value=0, max_value=100, format="%.0f%%"),
            "reduction_pct": st.column_config.NumberColumn("Risk cut", format="%.0f pts"),
        })

mi = ui.load_min_intervention(scene)
if mi is not None and not mi.empty:
    mi = mi.assign(type=mi.event_id.map(lambda i: ev.type_name.get(i, "")),
                   when=mi.event_id.map(lambda i: ui.fmt_time(ev.t_peak.get(i, 0))),
                   vehicle=mi.vehicle.map(lambda v: f"#{v}"))
    ok = mi.min_slowdown_pct.notna()
    with ui.panel():
        ui.section("Smallest slowdown that defuses each event",
                   f"{int(ok.sum())} of {len(mi)} events drop under {ui.LEVEL_CUTS['medium']}% risk by slowing one vehicle; "
                   f"median cut needed is {mi.min_slowdown_pct.median():.0f}%.")
        st.dataframe(mi[["when", "type", "vehicle", "min_slowdown_pct", "risk_before", "risk_after"]],
                     hide_index=True, width="stretch",
                     column_config={"when": "At", "type": "Type", "vehicle": "Vehicle slowed",
                                    "min_slowdown_pct": st.column_config.NumberColumn("Speed cut needed", format="%.0f%%"),
                                    "risk_before": st.column_config.NumberColumn("Risk before", format="%.0f%%"),
                                    "risk_after": st.column_config.NumberColumn("Risk after", format="%.0f%%")})
        st.caption("Slowdown starts 2 s before the conflict, in 5% steps up to 50%.")
