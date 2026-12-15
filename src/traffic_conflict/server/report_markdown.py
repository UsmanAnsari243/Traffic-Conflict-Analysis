"""The Markdown version of an analysis report."""
from __future__ import annotations

from typing import Any

from traffic_conflict.server.assessment import assessment_of, without_unassessed_scores


def _md_value(value: Any) -> Any:
    return "not measured" if value is None else value


def generate_markdown_report(report: dict[str, Any]) -> str:
    """Format safety analysis results into an official engineering audit report."""
    report = without_unassessed_scores(report)
    assessment = assessment_of(report)
    assessed = assessment["status"] != "not_evaluated"
    job_id = report.get("job_id", "N/A")
    filename = report.get("video_filename", "N/A")
    risk = report.get("surrogate_conflict_score", report.get("accident_probability"))
    rating = report.get("overall_rating") or "NOT RATED"
    total_conflicts = report.get("total_conflicts", "—")
    vehicles = report.get("vehicles_analyzed", "—")
    duration = report.get("video_duration_s", "—")
    events = report.get("events", [])
    factors = report.get("primary_factors", [])
    interventions = report.get("interventions", [])
    warnings = report.get("warnings", [])

    evt = report.get("evt_metrics") or {}
    ta = report.get("traffic_analytics") or {}
    vol = ta.get("volume_and_mix") or {}
    spd = ta.get("speeds_kmh") or {}
    hw = ta.get("headways") or {}
    exp = ta.get("exposure_rates") or {}
    comp = ta.get("compliance_violations") or {}
    comp_counts = comp.get("counts") or {}
    cls_mix = report.get("class_breakdown") or {}
    cls_summary = ", ".join(f"{v} {k}" for k, v in cls_mix.items()) if cls_mix else "N/A"
    med_hw = hw.get("median_headway_s")
    med_hw_str = f"{med_hw} s" if med_hw is not None else "—"
    score_text = f"{risk}%" if risk is not None else "not evaluated" if not assessed else "not reported"

    def measured(value):
        return value if assessed and value is not None else "—"

    lines = [
        "# 🚦 Traffic Conflict Analysis — Executive Safety Audit Report",
        "",
        f"**Report ID:** `{job_id}`  ",
        f"**Source Footage / Scenario:** `{filename}`  ",
        f"**Overall Assessment:** **{rating}**" + (f" ({score_text} Peak Surrogate Conflict Score)" if assessed else "") + "  ",
        *([f"**Assessment note:** {assessment['reason']}  "] if assessment["reason"] else []),
        f"**Audit Status:** Completed — Automated AI Safety Inspection  ",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Peak Surrogate Conflict Score:** {score_text}",
        f"- **Safety Classification Level:** {rating}",
        f"- **Total Near-Miss Conflicts Flagged:** {total_conflicts if assessed else 'not evaluated'}",
        f"- **Total Interacting Vehicles Analyzed:** {vehicles} ({cls_summary})",
        f"- **Footage Duration Evaluated:** {duration} s",
        f"- **Peak DRAC:** {measured(evt.get('max_drac_ms2'))} m/s² | **Min MTTC:** {evt.get('min_mttc_s') if evt.get('min_mttc_s') is not None else '—'} s | **Min PSD:** {evt.get('min_psd') if evt.get('min_psd') is not None else '—'}",
        f"- **Peak Collision Impulse (Delta-V):** {measured(evt.get('peak_delta_v_kmh'))} km/h | **VRU Incidents:** {measured(evt.get('vru_events'))} | **EVT Severe Tail Rate:** {measured(evt.get('severe_tail_rate_per_hr'))} / hr",
        f"- **Traffic Flow & Speeds:** {measured(vol.get('hourly_flow_rate'))} veh/hr (`hourly_flow_rate`) | **V85 Speed (`p85_v85`):** {_md_value(spd.get('p85_v85'))} km/h | **V50:** {_md_value(spd.get('median_v50'))} km/h | **Speeding:** {measured(spd.get('speeding_count'))} (limit {spd.get('speed_limit_kmh', 50.0)} km/h)",
        f"- **Headway & Exposure:** **Tailgating (`tailgating_events`):** {measured(hw.get('tailgating_events'))} (median headway {med_hw_str}) | **Conflicts per 1k Vehicles (`conflicts_per_1k_vehicles`):** {measured(exp.get('conflicts_per_1k_vehicles'))}",
        f"- **Compliance Violations:** Total {measured(comp.get('total_violations'))} — wrong-way: {measured(comp_counts.get('wrong_way'))}, hard braking: {measured(comp_counts.get('hard_braking'))}, crosswalk non-yield: {measured(comp_counts.get('crosswalk_non_yield'))}, rolling stops: {measured(comp_counts.get('rolling_stops'))}",
        "",
        "---",
        "",
        "## 2. Primary Causal Factors (SHAP Feature Attribution)",
        "",
        "The AI surrogate safety model evaluated kinematic and geometric risk vectors. The top factors associated with the surrogate conflict score were:",
        "",
    ]

    for f in factors:
        lines.append(f"- **{f.get('factor')}**: {f.get('impact')}")
    if not factors:
        lines.append("- No conflict event was flagged, so there is nothing to attribute.")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Detected Conflict Incidents Breakdown",
        "",
    ])

    if events:
        lines.append("| Event ID | Vehicles | Time (s) | Risk Score | Min TTC (s) | Distance (m) | Closing Speed (km/h) | Conflict Type | Primary Hazard Description |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |")
        for e in events:
            ttc_str = f"{e.get('min_ttc')} s" if e.get("min_ttc") is not None else "—"
            lines.append(
                f"| `{e.get('event_id')}` | #{e.get('track_a')} vs #{e.get('track_b')} | {e.get('time_s')} | "
                f"**{e.get('risk_score')}%** ({e.get('risk_level')}) | {ttc_str} | "
                f"{e.get('distance_m')} m | {e.get('closing_speed_kmh')} km/h | {e.get('conflict_type')} | "
                f"{e.get('reason')} |"
            )
    else:
        lines.append("No critical conflict incidents exceeded the safety alert threshold.")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Recommended Counterfactual Interventions",
        "",
    ])
    if interventions:
        lines.append("Re-scoring the riskiest event with each intervention applied (model estimates, not guarantees):")
        lines.append("")
        for i, c in enumerate(interventions, 1):
            sec_note = f" [secondary conflict risk: {c.get('max_secondary_risk')}%]" if c.get("secondary_risk_created") else ""
            lines.append(f"{i}. **{c.get('intervention')}** ({c.get('vehicle')}): risk {c.get('risk_before')}% -> "
                         f"{c.get('risk_after')}% ({c.get('reduction_pct')}% reduction){sec_note}")
    else:
        lines.append("No conflict event was flagged, so no intervention was simulated.")
    if warnings:
        lines.extend(["", "---", "", "## 5. Analysis Caveats", ""])
        lines.extend(f"- {w}" for w in warnings)
    lines.extend(["", "---", "*Report generated automatically by Traffic Conflict Analysis AI Engine.*"])

    return "\n".join(lines)
