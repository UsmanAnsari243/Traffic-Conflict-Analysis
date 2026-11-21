"""Runs SUMO scenarios, converts FCD output into the shared trajectory format, and reads SUMO's own
surrogate-safety (SSM) conflict log as an independent ground truth."""
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.config import get
from ..utils.io import TRAJ_COLUMNS


def run_sumo(sumocfg: str, fcd_out: str, seed: int = 42, end: int = 600,
             ssm_out: str | None = None, collision_out: str | None = None, log_out: str | None = None):
    """Run one scenario. With ssm_out, SUMO also logs conflicts (TTC, DRAC, PET) computed by its own code."""
    # SUMO resolves some output paths relative to the .sumocfg folder, so hand it absolute paths
    fcd_out, ssm_out, collision_out, log_out = (str(Path(p).resolve()) if p else None
                                                for p in (fcd_out, ssm_out, collision_out, log_out))
    cmd = ["sumo", "-c", sumocfg, "--fcd-output", fcd_out, "--seed", str(seed), "--end", str(end),
           "--collision.action", "warn", "--no-step-log", "true"]
    if ssm_out:
        s = lambda k, d: str(get("simulation", "ssm", k, default=d))
        cmd += ["--device.ssm.probability", "1", "--device.ssm.measures", "TTC DRAC PET",
                "--device.ssm.thresholds", f"{s('log_ttc_s', 3.0)} {s('log_drac_ms2', 3.0)} {s('log_pet_s', 2.0)}",
                "--device.ssm.range", s("range_m", 50), "--device.ssm.extratime", s("extra_time_s", 5),
                "--device.ssm.file", ssm_out]
    if collision_out:
        cmd += ["--collision-output", collision_out]
    if log_out:
        cmd += ["--log", log_out]          # --log also keeps the warnings (emergency braking)
    subprocess.run(cmd, check=True)


def fcd_to_trajectories(fcd_xml: str, scene_id: str, step_length: float = 0.1,
                        out_hz: float = 10.0, vehicle_length: float = 5.0) -> pd.DataFrame:
    rows = []
    for _, el in ET.iterparse(fcd_xml, events=("end",)):
        if el.tag != "timestep":
            continue
        t = float(el.get("time"))
        for v in el.findall("vehicle"):
            rows.append((t, v.get("id"), float(v.get("x")), float(v.get("y")),
                         float(v.get("speed")), float(v.get("angle")), v.get("type"), v.get("lane")))
        el.clear()
    df = pd.DataFrame(rows, columns=["t", "vid", "x", "y", "speed", "angle", "vtype", "lane"])
    # SUMO angle: degrees, 0 = north, clockwise. Convert to maths heading (0 = east, CCW).
    rad = np.deg2rad(df["angle"])
    df["vx"], df["vy"] = df["speed"] * np.sin(rad), df["speed"] * np.cos(rad)
    df["heading"] = np.arctan2(df["vy"], df["vx"])
    # SUMO x, y is the FRONT bumper; move to the vehicle centre
    df["x"] -= np.sin(rad) * vehicle_length / 2
    df["y"] -= np.cos(rad) * vehicle_length / 2
    df = df.sort_values(["vid", "t"])
    df["accel"] = df.groupby("vid")["speed"].diff() / df.groupby("vid")["t"].diff()
    df["accel"] = df["accel"].fillna(0.0)
    # lane change = same road (edge), different lane index, compared with the vehicle's previous sample
    edge = df["lane"].str.rsplit("_", n=1).str[0]
    idx = df["lane"].str.rsplit("_", n=1).str[1].astype(int)
    prev_edge, prev_idx = edge.groupby(df["vid"]).shift(), idx.groupby(df["vid"]).shift()
    changed = ((edge == prev_edge) & (idx != prev_idx)).astype(float)
    df["lane_change"] = changed.groupby(df["vid"]).transform(lambda s: s.rolling(20, min_periods=1).max())  # last 2 s
    df["frame"] = np.round(df["t"] / step_length).astype(int)
    step = max(1, round(1 / (out_hz * step_length)))
    df = df[df.frame % step == 0].copy()
    # keep SUMO's own vehicle number as track_id so SSM / collision logs join without a lookup table
    df["track_id"] = df["vid"].astype(int) if df["vid"].str.fullmatch(r"\d+").all() else pd.factorize(df["vid"])[0]
    df["scene_id"], df["source"], df["cls"] = scene_id, "sumo", "car"
    df["u"] = df["v"] = np.nan
    return df[TRAJ_COLUMNS + ["lane_change"]].reset_index(drop=True)


# ---------- road context ----------
def junction_zones(net_xml: str | None = None, half: float | None = None) -> list[list[tuple[float, float]]]:
    """One square polygon around every real junction of the network (internal helper nodes skipped)."""
    net_xml = net_xml or get("simulation", "network", default="simulation/sumo/networks/grid.net.xml")
    half = half or get("simulation", "junction_half_size_m", default=10.0)
    zones = []
    for j in ET.parse(net_xml).getroot().iter("junction"):
        if j.get("id", "").startswith(":") or j.get("type") in ("internal", "dead_end"):
            continue
        x, y = float(j.get("x")), float(j.get("y"))
        zones.append([(x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half)])
    return zones


# ---------- ground truth from SUMO's own conflict log ----------
def _val(el, name):
    m = el.find(name)
    if m is None or m.get("value") in (None, "NA"):
        return np.nan, np.nan
    return float(m.get("value")), float(m.get("time"))


def parse_ground_truth(ssm_xml: str, collision_xml: str | None, scene_id: str) -> pd.DataFrame:
    """Pairs SUMO itself flagged as a real conflict, with the moment it was most critical (t_crit).

    A pair is flagged when SUMO's minTTC or PET crosses the thresholds in configs/risk.yaml (max DRAC too, if listed
    in ground_truth.measures), or when the two vehicles collided. One row per (pair, critical moment).
    """
    g = lambda k, d: get("risk", "ground_truth", k, default=d)
    ttc_thr, pet_thr, drac_thr = g("ttc_s", 1.5), g("pet_s", 1.0), g("drac_ms2", 3.35)
    use = set(g("measures", ["ttc", "pet", "collision"]))
    rows = []
    for _, el in ET.iterparse(ssm_xml, events=("end",)):
        if el.tag != "conflict":
            continue
        ttc, t_ttc = _val(el, "minTTC")
        drac, t_drac = _val(el, "maxDRAC")
        pet, t_pet = _val(el, "PET")
        hits = [(t, m, v) for t, m, v, ok in ((t_ttc, "ttc", ttc, ttc < ttc_thr), (t_pet, "pet", pet, pet < pet_thr),
                                              (t_drac, "drac", drac, drac > drac_thr)) if ok and m in use]
        if hits:
            t, m, v = min(hits)                       # earliest violated measure
            rows.append((int(el.get("ego")), int(el.get("foe")), t, m, v))
        el.clear()
    if "collision" in use and collision_xml and Path(collision_xml).exists():
        for _, el in ET.iterparse(collision_xml, events=("end",)):
            if el.tag == "collision":
                rows.append((int(el.get("collider")), int(el.get("victim")), float(el.get("time")), "collision", 0.0))
    gt = pd.DataFrame(rows, columns=["a", "b", "t_crit", "measure", "value"])
    gt = gt.iloc[::-1]                                   # collisions were appended last: keep them over a duplicate SSM row
    if gt.empty:
        return pd.DataFrame(columns=["scene_id", "pair_id", "track_id_a", "track_id_b", "t_crit", "measure", "value"])
    gt["track_id_a"], gt["track_id_b"] = gt[["a", "b"]].min(axis=1), gt[["a", "b"]].max(axis=1)
    gt["pair_id"] = gt.track_id_a.astype(str) + "_" + gt.track_id_b.astype(str)
    gt["scene_id"] = scene_id
    gt["t_crit"] = gt.t_crit.round(1)
    gt = gt.drop_duplicates(["pair_id", "t_crit"])      # SUMO logs each pair once per direction
    cols = ["scene_id", "pair_id", "track_id_a", "track_id_b", "t_crit", "measure", "value"]
    return gt[cols].sort_values(["t_crit", "pair_id"]).reset_index(drop=True)


def parse_emergency_braking(log_path: str, scene_id: str) -> pd.DataFrame:
    """Emergency-braking warnings from SUMO's message log: (vehicle, time)."""
    pat = re.compile(r"Vehicle '(\d+)' performs emergency braking .*time=(\d+(?:\.\d+)?)")
    rows = [(scene_id, int(m.group(1)), float(m.group(2)))
            for line in open(log_path, encoding="utf-8", errors="ignore") if (m := pat.search(line))]
    return pd.DataFrame(rows, columns=["scene_id", "track_id", "t"])
