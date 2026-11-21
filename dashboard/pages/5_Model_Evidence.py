"""How well the risk score works on unseen simulations, judged by SUMO's own conflict log."""
import streamlit as st

from components import ui

ui.header("Model evidence", "How well the risk score works on simulations it never saw, judged by SUMO's own conflict log.")
ev = ui.load_result("event_level_vs_sumo.csv")
if ev is None:
    ui.note("No evaluation results yet. Run `python scripts/evaluate.py` first.")
    st.stop()

ml, ttc = ev.iloc[-1], ev.iloc[0]
ui.note(f"<b>In short:</b> on {int(ml.sumo_conflicts)} conflicts SUMO flagged in unseen scenes, the risk score catches "
        f"<b>{ml.event_recall:.0%}</b> with <b>{ml.false_alarms_per_min:.1f}</b> false alarms a minute; "
        f"a plain time-to-collision rule catches {ttc.event_recall:.0%} with {ttc.false_alarms_per_min:.1f}.")
ui.kpis([
    ("Conflicts caught", f"{ml.event_recall:.0%}", f"TTC rule: {ttc.event_recall:.0%}"),
    ("Warned 1 s or more early", f"{ml.caught_1s_early:.0%}", f"TTC rule: {ttc.caught_1s_early:.0%}"),
    ("Alerts that were real", f"{ml.event_precision:.0%}", f"TTC rule: {ttc.event_precision:.0%}"),
    ("False alarms per minute", f"{ml.false_alarms_per_min:.1f}", f"TTC rule: {ttc.false_alarms_per_min:.1f}"),
])

a, b = st.columns(2, gap="medium")
with a, ui.panel():
    ui.section("Conflicts caught", "Share of SUMO conflicts that got an alert in the 5 s before.")
    ui.chart(ui.bar_list(ev.index[::-1], (ev.event_recall[::-1] * 100).round(0), suffix="%"), height=300, ygrid=False)
with b, ui.panel():
    ui.section("False alarms per minute", "Alerts with no SUMO conflict behind them. Lower is better.")
    ui.chart(ui.bar_list(ev.index[::-1], ev.false_alarms_per_min[::-1].round(1)), height=300, ygrid=False)

cal = ui.load_result("calibration_sumo_labels.csv")
if cal is not None:
    with ui.panel():
        ui.section("Does 'risk 80%' mean 80%?", "Real conflict rate inside each predicted risk band, on unseen scenes.")
        ui.chart(ui.bar_list(cal.index.astype(str)[::-1], (cal.conflict_rate[::-1] * 100).round(0), suffix="%"),
                 height=260, ygrid=False)

models = ui.load_result("model_comparison.csv")
if models is not None:
    with ui.panel():
        ui.section("Model comparison", "Same inputs, same training scenes, same held-out test.")
        st.dataframe(models[["pr_auc", "f1", "event_recall", "false_alarms_per_min"]], width="stretch",
                     column_config={"pr_auc": "PR-AUC", "f1": "F1",
                                    "event_recall": st.column_config.NumberColumn("Conflicts caught", format="percent"),
                                    "false_alarms_per_min": "False alarms / min"})

abl = ui.load_result("ablation.csv")
shap = ui.load_result("shap_global.csv")
c, d = st.columns(2, gap="medium")
if abl is not None:
    with c, ui.panel():
        ui.section("What the model relies on", "PR-AUC lost when a group of inputs is removed and the model retrained.")
        x = abl.iloc[1:].sort_values("pr_auc_change")
        ui.chart(ui.bar_list(x.index[::-1], (-x.pr_auc_change[::-1] * 100).round(1)), height=300, ygrid=False)
if shap is not None:
    with d, ui.panel():
        ui.section("What drives the score overall", "Mean absolute SHAP value per input.")
        top = shap.sort_values("mean_abs_shap").tail(10)
        ui.chart(ui.bar_list(top.index, top.mean_abs_shap.round(2)), height=300, ygrid=False)

ui.note("<b>Read with care:</b> everything here is simulation, from one test seed (four scenes). "
        "Risk is the chance of a near miss within 2 s, not of an accident. Real video has not been evaluated yet.")
