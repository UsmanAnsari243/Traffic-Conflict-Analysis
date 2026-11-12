"""Export the demo scenes as compact files for the dashboard's Simulation view.

Writes frontend/data/sim/network.json (road geometry) and frontend/data/sim/<scene>.json
(vehicle positions at 5 Hz, in decimetres, plus the detected conflicts). Run after the demo scenes are analysed.
"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from traffic_conflict.utils.config import get, scenes_for  # noqa: E402

OUT = ROOT / "frontend" / "data" / "sim"
STEP = 2                      # keep every 2nd 10 Hz frame -> 5 Hz
TYPE_NAMES = {"rear_end": "Rear-end", "head_on": "Head-on", "crossing": "Crossing",
              "unsafe_lane_merge": "Unsafe lane merge"}


def pts(shape: str):
    return [[round(float(a), 1) for a in p.split(",")[:2]] for p in shape.split()]


def network():
    root = ET.parse(ROOT / get("simulation", "network", default="simulation/sumo/networks/grid.net.xml")).getroot()
    lanes = [{"w": float(l.get("width", 3.2)), "p": pts(l.get("shape"))}
             for e in root.iter("edge") if e.get("function") != "internal" for l in e.iter("lane")]
    junctions = [pts(j.get("shape")) for j in root.iter("junction")
                 if j.get("shape") and j.get("type") not in ("internal", "dead_end")]
    return {"lanes": lanes, "junctions": junctions}


def scene(sid: str):
    t = pd.read_csv(ROOT / "data/processed/trajectories" / f"{sid}.csv", usecols=["frame", "track_id", "x", "y"])
    t = t[t.frame % STEP == 0].assign(i=lambda d: d.frame // STEP)
    vehicles = []
    for vid, g in t.groupby("track_id"):
        g = g.sort_values("i").set_index("i")
        g = g.reindex(range(int(g.index.min()), int(g.index.max()) + 1)).interpolate()     # fill rare gaps
        vehicles.append({"id": int(vid), "i0": int(g.index[0]),
                         "x": (g.x * 10).round().astype(int).tolist(), "y": (g.y * 10).round().astype(int).tolist()})
    ev = pd.read_csv(ROOT / "outputs" / sid / "events.csv")
    events = [{"id": r.event_id, "a": int(r.track_id_a), "b": int(r.track_id_b), "t0": round(r.t_start, 1),
               "t1": round(r.t_end, 1), "peak": round(r.t_peak if "t_peak" in ev else r.t_start, 1),
               "risk": round(float(r.risk_peak)), "level": r.risk_level,
               "type": TYPE_NAMES.get(r.conflict_type, r.conflict_type), "ttc": None if pd.isna(r.min_ttc) or r.min_ttc == float("inf") else round(float(r.min_ttc), 1),
               "why": str(r.summary)} for r in ev.itertuples()]
    return {"id": sid, "dt": STEP / 10, "duration": round(float(t.i.max()) * STEP / 10, 1),
            "vehicles": vehicles, "events": events}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "network.json").write_text(json.dumps(network(), separators=(",", ":")))
    done = []
    for sid in scenes_for("demo"):
        if not (ROOT / "outputs" / sid / "events.csv").exists():
            print("skip (not analysed):", sid); continue
        p = OUT / f"{sid}.json"
        p.write_text(json.dumps(scene(sid), separators=(",", ":")))
        done.append(sid); print(f"{sid}: {p.stat().st_size / 1e6:.2f} MB")
    (OUT / "index.json").write_text(json.dumps(done))
