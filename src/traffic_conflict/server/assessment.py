"""Was anything in a clip actually assessed? A clip that was not must never read as safe or as zero risk."""

from __future__ import annotations

from typing import Any

from traffic_conflict.metrics.pairs import UNMEASURABLE_PAIR_STATES

NOT_EVALUATED = "NOT EVALUATED"


def assess(road_users: int, pairs, n_events: int) -> dict[str, Any]:
    """status: 'evaluated', 'partial' or 'not_evaluated', with the counts behind it and a plain reason."""
    total = 0 if pairs is None else len(pairs)
    bad = int(pairs["pair_validity"].isin(UNMEASURABLE_PAIR_STATES).sum()) if total and "pair_validity" in pairs.columns else 0
    status, reason = "evaluated", ""
    if not n_events:
        if not road_users:
            status, reason = "not_evaluated", "No road users were detected."
        elif not total:
            status, reason = "not_evaluated", "No two road users were close enough at the same time to be assessed."
        elif bad == total:
            status, reason = "not_evaluated", "The measurements between road users were too unreliable to assess."
    if status == "evaluated" and bad:
        status, reason = "partial", f"{bad} of {total} pair moments could not be measured reliably."
    return {"status": status, "reason": reason, "pair_moments": total, "pair_moments_unmeasurable": bad}


def assessment_of(report: dict[str, Any]) -> dict[str, Any]:
    """The stored assessment. A report written before it existed can only show that no road user was found."""
    stored = report.get("assessment")
    if stored:
        return stored
    if report.get("vehicles_analyzed") == 0 and not report.get("total_conflicts"):
        return {"status": "not_evaluated", "reason": "No road users were detected."}
    return {"status": "not_recorded", "reason": ""}


def without_unassessed_scores(report: dict[str, Any]) -> dict[str, Any]:
    """The report as it may be shown: no rating or score for a clip in which nothing was assessed."""
    found = assessment_of(report)
    if found["status"] != "not_evaluated":
        return report
    return {**report, "assessment": found, "overall_rating": NOT_EVALUATED,
            "accident_probability": None, "surrogate_conflict_score": None}
