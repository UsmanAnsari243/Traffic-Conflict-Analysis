"""Export all dashboard computations to a single JSON the static frontend reads.

This is the only contract between the Python pipeline and the HTML/CSS/JS view.
It mirrors the aggregations that the Streamlit pages in dashboard/ used to do,
so the frontend ships pre-computed numbers and never parses a CSV itself.

Run:  python scripts/export_dashboard_data.py
Out:  frontend/data/dashboard.json
"""
from __future__ import annotations

import ast
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEST = ROOT / "frontend" / "data" / "dashboard.json"

# ---- shared constants (kept in step with dashboard/components/ui.py) ----
sys.path.insert(0, str(ROOT / "src"))
from traffic_conflict.utils.config import get  # noqa: E402

TTC_DANGER = get("risk", "baseline", "ttc_threshold_s", default=1.5)
_levels = get("risk", "risk_levels", default={"low": 0.10, "medium": 0.30, "high": 0.60})
LEVEL_CUTS = {"medium": round(100 * _levels["medium"]), "high": round(100 * _levels["high"])}
CELL = 20  # metres per hotspot cell
SCENARIOS = ["safe_interaction", "potentially_dangerous", "near_miss", "after_intervention"]
SCENARIO_NAMES = {s: s.replace("_", " ").capitalize() for s in SCENARIOS}
TYPE_NAMES = {
    "crossing": "Crossing",
    "head_on": "Head-on",
    "rear_end": "Rear-end",
    "unsafe_lane_merge": "Unsafe lane merge",
    "vru_crossing": "VRU Crossing",
    "vru_right_hook": "VRU Right Hook",
    "vru_merge": "VRU Merge",
    "vru_rear_end": "VRU Rear-end",
    "vru_head_on": "VRU Head-on",
}
FACTOR_NAMES = {
    "ttc_capped": "Short time to collision", "closing_speed": "High closing speed",
    "distance": "Small gap", "max_decel": "Hard braking", "lateral_closing": "Sideways cut-in",
    "rel_speed": "Large speed difference", "heading_diff": "Conflicting directions",
    "speed_max": "High speed", "abs_lat": "Lateral offset", "density": "Dense traffic",
    "in_zone": "Inside the junction",
    "ttc_obb_capped": "Oriented bounding-box TTC", "drac": "Required deceleration (DRAC)",
    "psd": "Stopping distance margin (PSD)", "vru_involved": "VRU involvement",
    "dttc_dt": "TTC closure rate", "accel_min": "Peak braking", "closing_trend": "Closure acceleration",
}
INTERVENTION_NAMES = {"slow_down": "Slow down 20%", "delay": "Delay 1 s"}

ROAD_SAMPLE = 3500   # background path points kept per scene for the hotspot map


# ---------- helpers ----------
def rnd(x, n=2):
    """JSON-safe round: NaN/inf -> None, numpy -> python."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return x
    if not math.isfinite(x):
        return None
    return round(x, n)


def scene_label(name: str) -> str:
    base, _, seed = name.rpartition("_s")
    if base and seed.isdigit():
        return f"{base.replace('_', ' ').capitalize()} — seed {seed}"
    return name.replace("_", " ")


def fmt_time(seconds: float) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "—"
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"


def parse_factors(text) -> dict[str, float]:
    if not isinstance(text, str):
        return {}
    try:
        cleaned = re.sub(r"np\.float64\(([^)]*)\)", r"\1", text)
        return {k: float(v) for k, v in ast.literal_eval(cleaned).items()}
    except (ValueError, SyntaxError):
        return {}


def load_events(scene: str) -> pd.DataFrame:
    ev = pd.read_csv(OUT / scene / "events.csv")
    ev["type_name"] = ev.conflict_type.map(TYPE_NAMES).fillna(ev.conflict_type.str.replace("_", " "))
    ev["reason"] = ev.summary.str.split(": ", n=1).str[-1].str.capitalize()
    return ev


def hist(values, start, end, size):
    """Bucketed counts like a Plotly histogram: returns [{x0,x1,c}]."""
    values = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    edges = np.arange(start, end + size, size)
    counts, _ = np.histogram(values, bins=edges)
    return [{"x0": rnd(edges[i], 3), "x1": rnd(edges[i + 1], 3), "c": int(counts[i])}
            for i in range(len(counts))]


# ---------- per-view builders ----------
def build_overview(scene: str, ev: pd.DataFrame, traj: pd.DataFrame) -> dict:
    n = len(ev)
    minutes = (traj.t.max() - traj.t.min()) / 60 if len(traj) else 0.0
    vehicles = int(traj.track_id.nunique()) if len(traj) else 0
    if n == 0:
        return {"n": 0, "minutes": rnd(minutes, 1), "vehicles": vehicles}

    n_high = int((ev.risk_level == "high").sum())
    ttc = ev.min_ttc.replace([np.inf, -np.inf], np.nan)
    n_danger = int((ttc < TTC_DANGER).sum())
    top_type = ev.type_name.value_counts()

    ev = ev.assign(minute=(ev.t_peak // 60).astype(int))
    per_min = ev.groupby(["minute", "risk_level"]).size().unstack(fill_value=0)
    minutes_axis = list(range(int(per_min.index.min()), int(per_min.index.max()) + 1)) if len(per_min) else []
    per_min = per_min.reindex(minutes_axis, fill_value=0)
    busiest = int(per_min.sum(axis=1).idxmax()) if len(per_min) else 0

    top = ev.sort_values("risk_peak", ascending=False).head(10)
    top_events = []
    for r in top.itertuples():
        item = {
            "risk": rnd(r.risk_peak, 0), "level": str(r.risk_level), "type": str(r.type_name),
            "when": fmt_time(r.t_peak), "ttc": rnd(r.min_ttc, 1), "reason": str(r.reason),
        }
        if hasattr(r, "vru_involved") and pd.notna(r.vru_involved):
            item["vru_involved"] = bool(r.vru_involved)
        if hasattr(r, "drac"):
            item["drac"] = rnd(r.drac, 2)
        if hasattr(r, "delta_v_kmh"):
            item["delta_v_kmh"] = rnd(r.delta_v_kmh, 1)
        top_events.append(item)

    return {
        "n": n, "minutes": rnd(minutes, 0), "vehicles": vehicles,
        "n_high": n_high, "n_danger": n_danger,
        "conflicts_per_min": rnd(n / max(minutes, 1e-9), 1),
        "closest_ttc": rnd(ttc.min(), 1) if ttc.notna().any() else None,
        "median_risk": rnd(ev.risk_peak.median(), 0),
        "top_type": {"name": str(top_type.index[0]), "count": int(top_type.iloc[0]),
                     "share": rnd(top_type.iloc[0] / n, 3)},
        "when": {"minutes": minutes_axis, "busiest": busiest,
                 "high": [int(per_min.get("high", pd.Series(0, index=per_min.index)).get(m, 0)) for m in minutes_axis],
                 "medium": [int(per_min.get("medium", pd.Series(0, index=per_min.index)).get(m, 0)) for m in minutes_axis]},
        "types": [{"name": str(k), "count": int(v)} for k, v in top_type.items()],
        "risk_hist": hist(ev.risk_peak, 0, 100.01, 5),
        "ttc_hist": hist(ttc.clip(upper=6), 0, 6.01, 0.25),
        "top_events": top_events,
    }


def build_hotspots(scene: str, ev: pd.DataFrame, traj: pd.DataFrame) -> dict:
    if ev.empty:
        return {"empty": True}
    ev = ev.copy()
    ev["mx"], ev["my"] = (ev.x_a + ev.x_b) / 2, (ev.y_a + ev.y_b) / 2
    ev["cx"] = (ev.mx // CELL * CELL + CELL / 2).round()
    ev["cy"] = (ev.my // CELL * CELL + CELL / 2).round()
    cells = ev.groupby(["cx", "cy"]).agg(events=("event_id", "size"),
                                         high=("risk_level", lambda s: int((s == "high").sum())))
    cells = cells.sort_values("events", ascending=False).reset_index()
    top = cells.head(5)
    total = len(ev)

    # fine density grid (CELL/2 bins) for the heat layer
    half = CELL / 2
    gx = (ev.mx // half * half + half / 2).round()
    gy = (ev.my // half * half + half / 2).round()
    grid = pd.DataFrame({"x": gx, "y": gy}).groupby(["x", "y"]).size().reset_index(name="c")

    road = traj.iloc[:: max(len(traj) // ROAD_SAMPLE, 1)]
    types = ev.type_name.value_counts()

    return {
        "empty": False, "cell": CELL, "total": total,
        "top_share": rnd(top.events.iloc[0] / total, 3),
        "top3_share": rnd(top.events.head(3).sum() / total, 3),
        "grid": [[rnd(r.x, 0), rnd(r.y, 0), int(r.c)] for r in grid.itertuples()],
        "road": [[rnd(r.x, 1), rnd(r.y, 1)] for r in road.itertuples()],
        "top": [{"x": rnd(r.cx, 0), "y": rnd(r.cy, 0), "events": int(r.events), "high": int(r.high)}
                for r in top.itertuples()],
        "types": [{"name": str(k), "count": int(v)} for k, v in types.items()],
    }


def build_whatif(scene: str, ev: pd.DataFrame) -> dict | None:
    path = OUT / scene / "counterfactuals.csv"
    if not path.exists():
        return None
    cf = pd.read_csv(path)
    if cf.empty:
        return {"empty": True}
    cf = cf.assign(name=cf.intervention.map(INTERVENTION_NAMES).fillna(cf.intervention))
    meta = ev.set_index("event_id")
    best = cf.loc[cf.groupby("event_id").reduction_pct.idxmax()].sort_values("risk_before", ascending=False)
    n = len(best)
    defused = int((best.risk_after < LEVEL_CUTS["medium"]).sum())
    winner = best.name.value_counts()
    by = cf.groupby("name").reduction_pct.mean().sort_values(ascending=False)

    def ev_label(i):
        t = meta.type_name.get(i, "")
        when = fmt_time(meta.t_peak.get(i, 0))
        a, b = int(meta.track_id_a.get(i, 0)), int(meta.track_id_b.get(i, 0))
        return f"{t} at {when} (#{a}, #{b})"

    rows = [{
        "when": fmt_time(meta.t_peak.get(r.event_id, 0)),
        "type": str(meta.type_name.get(r.event_id, "")),
        "vehicle": f"#{int(r.vehicle)}", "change": str(r.name),
        "before": rnd(r.risk_before, 0), "after": rnd(r.risk_after, 0),
        "reduction": rnd(r.reduction_pct, 0),
        **({"secondary_risk_created": bool(r.secondary_risk_created)} if hasattr(r, "secondary_risk_created") and pd.notna(r.secondary_risk_created) else {}),
        **({"max_secondary_risk": rnd(r.max_secondary_risk, 1)} if hasattr(r, "max_secondary_risk") else {}),
    } for r in best.itertuples()]

    dumbbell = [{
        "label": ev_label(r.event_id), "before": rnd(r.risk_before, 0),
        "after": rnd(r.risk_after, 0), "change": str(r.name),
    } for r in best.head(15).itertuples()]

    min_cut = None
    mp = OUT / scene / "min_intervention.csv"
    if mp.exists():
        mi = pd.read_csv(mp)
        if len(mi):
            fixable = mi.min_slowdown_pct.notna()
            mi = mi.merge(ev[["event_id", "type_name", "t_peak"]], on="event_id", how="left")
            min_cut = {
                "n": int(len(mi)), "fixable": int(fixable.sum()),
                "median": rnd(mi.min_slowdown_pct.median(), 0) if fixable.any() else None,
                "rows": [{"when": fmt_time(r.t_peak), "type": str(r.type_name), "vehicle": f"#{int(r.vehicle)}",
                          "cut": rnd(r.min_slowdown_pct, 0), "before": rnd(r.risk_before, 0), "after": rnd(r.risk_after, 0)}
                         for r in mi.sort_values("risk_before", ascending=False).itertuples()],
            }

    return {
        "min_cut": min_cut,
        "empty": False, "n": n, "defused": defused,
        "avg_cut": rnd(best.reduction_pct.mean(), 0),
        "avg_before": rnd(best.risk_before.mean(), 0),
        "avg_after": rnd(best.risk_after.mean(), 0),
        "best_change": {"name": str(winner.index[0]), "count": int(winner.iloc[0])},
        "by_change": [{"name": str(k), "cut": rnd(v, 1)} for k, v in by.items()],
        "dumbbell": dumbbell, "rows": rows,
    }


def build_compare(scene_rows: list[dict]) -> dict | None:
    df = pd.DataFrame([r for r in scene_rows if r["scenario"] in SCENARIOS])
    if df.empty:
        return None
    order = [s for s in SCENARIOS if s in df.scenario.values]
    per = df.groupby("scenario")[["events", "high", "medium", "median_risk", "sumo"]].mean().reindex(order)
    runs = df.groupby("scenario").size()

    summary = None
    if {"near_miss", "after_intervention"} <= set(per.index):
        before, after = per.loc["near_miss", "high"], per.loc["after_intervention", "high"]
        change = (after - before) / before if before else 0
        summary = {"before": rnd(before, 0), "after": rnd(after, 0), "change": rnd(change, 3)}

    share = (per.high / per.events.where(per.events > 0)).fillna(0) * 100
    share = share.sort_values(ascending=False)

    return {
        "summary": summary,
        "lead": order.index("after_intervention") if "after_intervention" in order else 0,
        "per_scenario": [{
            "scenario": s, "name": SCENARIO_NAMES[s],
            "events": rnd(r.events, 0), "high": rnd(r.high, 0), "medium": rnd(r.medium, 0),
            "median_risk": rnd(r.median_risk, 0), "runs": int(runs[s]), "sumo": rnd(r.sumo, 0),
        } for s, r in per.iterrows()],
        "share": [{"name": SCENARIO_NAMES[s], "share": rnd(v, 1)} for s, v in share.items()],
        "runs": [{
            "scenario": SCENARIO_NAMES[r["scenario"]], "scene": scene_label(r["scene"]),
            "events": r["events"], "high": r["high"], "medium": r["medium"],
            "median_risk": rnd(r["median_risk"], 0), "sumo": r.get("sumo"),
        } for r in sorted(scene_rows, key=lambda x: (x["scenario"], x["scene"])) if r["scenario"] in SCENARIOS],
    }


def build_events(scene_name: str, ev: pd.DataFrame, traj: pd.DataFrame) -> dict:
    """Per-event detail data for the Event Explorer view."""
    if ev.empty:
        return {"events": [], "traj": []}

    # Downsample trajectory for JSON size: keep points near events
    t_ranges = [(r.t_start - 3, r.t_end + 3) for r in ev.itertuples()]
    mask = pd.Series(False, index=traj.index)
    for t0, t1 in t_ranges:
        mask |= (traj.t >= t0) & (traj.t <= t1)
    window = traj[mask]
    # Further thin if too many points (keep every Nth)
    if len(window) > 8000:
        window = window.iloc[:: max(len(window) // 8000, 1)]

    def to_id(val):
        try:
            return int(val) if str(val).isdigit() else str(val)
        except Exception:
            return str(val)

    traj_list = [{"t": rnd(r.t, 2), "track_id": to_id(r.track_id),
                  "x": rnd(r.x, 2), "y": rnd(r.y, 2), "speed": rnd(r.speed, 3)}
                 for r in window.itertuples()]

    event_list = []
    for r in ev.sort_values("risk_peak", ascending=False).itertuples():
        factors = parse_factors(r.factors) if hasattr(r, "factors") else {}
        item = {
            "event_id": str(r.event_id), "track_id_a": to_id(r.track_id_a), "track_id_b": to_id(r.track_id_b),
            "t_start": rnd(r.t_start, 2), "t_end": rnd(r.t_end, 2), "t_peak": rnd(r.t_peak, 2),
            "risk_peak": rnd(r.risk_peak, 1), "risk_level": str(r.risk_level),
            "min_ttc": rnd(r.min_ttc, 2), "distance": rnd(r.distance, 2),
            "closing_speed": rnd(r.closing_speed, 3),
            "type_name": str(r.type_name), "reason": str(r.reason),
            "x_a": rnd(r.x_a, 2) if hasattr(r, "x_a") else None,
            "y_a": rnd(r.y_a, 2) if hasattr(r, "y_a") else None,
            "x_b": rnd(r.x_b, 2) if hasattr(r, "x_b") else None,
            "y_b": rnd(r.y_b, 2) if hasattr(r, "y_b") else None,
            "primary_factor": str(r.primary_factor) if hasattr(r, "primary_factor") else "",
            "factors": {k: rnd(v, 4) for k, v in factors.items()} if factors else {},
        }
        if hasattr(r, "vru_involved") and pd.notna(r.vru_involved):
            item["vru_involved"] = bool(r.vru_involved)
        if hasattr(r, "kinematic_override") and pd.notna(r.kinematic_override):
            item["kinematic_override"] = bool(r.kinematic_override)
        if hasattr(r, "subtype") and pd.notna(r.subtype):
            item["subtype"] = str(r.subtype)
        for ssm_col, dp in (("ttc_obb", 2), ("mttc", 2), ("drac", 2), ("psd", 2), ("delta_v_kmh", 1), ("pet", 2)):
            if hasattr(r, ssm_col):
                item[ssm_col] = rnd(getattr(r, ssm_col), dp)
        event_list.append(item)

    return {"events": event_list, "traj": traj_list}


def build_evidence() -> dict | None:
    """Evaluation tables (held-out scenes, SUMO ground truth) so the frontend can show how well the model works."""
    res = ROOT / "evaluation" / "results"
    if not (res / "event_level_vs_sumo.csv").exists():
        return None

    def table(name, index_name):
        p = res / name
        if not p.exists():
            return []
        df = pd.read_csv(p)
        df = df.rename(columns={df.columns[0]: index_name})
        return [{k: (rnd(v, 3) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in r.items()}
                for r in df.to_dict("records")]

    shap_rows = table("shap_global.csv", "feature")
    for r in shap_rows:
        r["name"] = FACTOR_NAMES.get(r["feature"], r["feature"])
    return {
        "event_level": table("event_level_vs_sumo.csv", "method"),
        "moment_level": table("risk_vs_baseline_sumo_labels.csv", "method"),
        "calibration": table("calibration_sumo_labels.csv", "band"),
        "models": table("model_comparison.csv", "model"),
        "ablation": table("ablation.csv", "variant"),
        "shap": shap_rows,
    }


# ---------- orchestration ----------
def main() -> None:
    if not OUT.exists():
        raise SystemExit(f"No outputs/ directory at {OUT}")

    def is_simulation(p: Path) -> bool:
        # Web uploads also write outputs/<job_id>/events.csv; the dashboard covers simulation scenes only.
        try:
            src = pd.read_csv(p / "trajectories.csv", usecols=["source"], nrows=1)["source"]
            return not len(src) or src.iloc[0] != "video"
        except (FileNotFoundError, ValueError):
            return True

    scenes = sorted(p.name for p in OUT.iterdir() if (p / "events.csv").exists() and is_simulation(p))
    if not scenes:
        raise SystemExit("No scenes with events.csv found under outputs/")

    index, overview, hotspots, whatif, compare_rows, events_data = [], {}, {}, {}, [], {}

    for scene in scenes:
        ev = load_events(scene)
        traj = pd.read_csv(OUT / scene / "trajectories.csv",
                           usecols=["t", "track_id", "x", "y", "speed"])
        scenario = scene.rsplit("_s", 1)[0]
        has_video = (OUT / scene / "annotated.mp4").exists()
        gt_path = OUT / scene / "ground_truth.csv"
        n_sumo = int(len(pd.read_csv(gt_path))) if gt_path.exists() else None

        index.append({"id": scene, "label": scene_label(scene), "scenario": scenario,
                      "events": len(ev), "has_video": has_video,
                      "sumo_conflicts": n_sumo})
        overview[scene] = build_overview(scene, ev, traj)
        hotspots[scene] = build_hotspots(scene, ev, traj)
        wf = build_whatif(scene, ev)
        if wf is not None:
            whatif[scene] = wf
        events_data[scene] = build_events(scene, ev, traj)

        compare_rows.append({
            "scenario": scenario, "scene": scene,
            "events": len(ev), "high": int((ev.risk_level == "high").sum()),
            "medium": int((ev.risk_level == "medium").sum()),
            "median_risk": float(ev.risk_peak.median()) if len(ev) else 0.0,
            "sumo": n_sumo,
        })

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {"ttc_danger": TTC_DANGER, "level_cuts": LEVEL_CUTS,
                   "type_names": TYPE_NAMES, "factor_names": FACTOR_NAMES},
        "scenes": index,
        "compare": build_compare(compare_rows),
        "overview": overview,
        "hotspots": hotspots,
        "whatif": whatif,
        "events": events_data,
        "evidence": build_evidence(),
    }

    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    size_kb = DEST.stat().st_size / 1024
    print(f"Wrote {DEST.relative_to(ROOT)}  ({size_kb:.0f} KB, {len(scenes)} scenes)")


if __name__ == "__main__":
    main()
