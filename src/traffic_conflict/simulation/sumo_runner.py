"""Runs SUMO scenarios, converts FCD output into the shared trajectory format, and reads SUMO's own
surrogate-safety (SSM) conflict log as an independent ground truth."""
import os
import re
import shutil
import subprocess
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.config import get
from ..utils.io import TRAJ_COLUMNS


def _sumo_binary_and_env(name: str = "sumo") -> tuple[str, dict[str, str]]:
    env = dict(os.environ)
    exe = shutil.which(name)
    if exe:
        return exe, env
    try:
        import sumo  # type: ignore
        home = Path(sumo.SUMO_HOME)
        env.setdefault("SUMO_HOME", str(home))
        for cand in (home / "bin" / f"{name}.exe", home / "bin" / name):
            if cand.exists():
                return str(cand), env
    except ImportError:
        pass
    return name, env


def run_sumo(sumocfg: str, fcd_out: str, seed: int = 42, end: int = 600,
             ssm_out: str | None = None, collision_out: str | None = None, log_out: str | None = None):
    """Run one scenario. With ssm_out, SUMO also logs conflicts (TTC, DRAC, PET) computed by its own code."""
    # SUMO resolves some output paths relative to the .sumocfg folder, so hand it absolute paths
    fcd_out, ssm_out, collision_out, log_out = (str(Path(p).resolve()) if p else None
                                                for p in (fcd_out, ssm_out, collision_out, log_out))
    exe, env = _sumo_binary_and_env("sumo")
    cmd = [exe, "-c", sumocfg, "--fcd-output", fcd_out, "--seed", str(seed), "--end", str(end),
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
    subprocess.run(cmd, check=True, env=env)


def _map_sumo_vtype(vtype: str | None, is_person: bool = False) -> str:
    if is_person:
        return "person"
    vt = (vtype or "").strip().lower()
    if any(k in vt for k in ("truck", "trailer", "hgv", "lorry")):
        return "truck"
    if any(k in vt for k in ("bus", "coach")):
        return "bus"
    if any(k in vt for k in ("bicycle", "bike", "cyclist")):
        return "bicycle"
    if any(k in vt for k in ("motorcycle", "moto", "scooter")):
        return "motorcycle"
    if any(k in vt for k in ("pedestrian", "person", "ped")):
        return "person"
    return "car"


# SUMO's default vehicle length in metres by vClass; a vType with no vClass is a passenger car
# https://sumo.dlr.de/docs/Vehicle_Type_Parameter_Defaults.html
SUMO_CLASS_LENGTH_M = {"passenger": 5.0, "taxi": 5.0, "truck": 7.1, "trailer": 16.5, "bus": 12.0, "coach": 14.0,
                       "motorcycle": 2.2, "moped": 2.1, "scooter": 1.2, "bicycle": 1.6, "delivery": 6.5,
                       "emergency": 6.5}

# SUMO names vehicles "0", "1", ...; track id 0 means the camera vehicle everywhere else in this project
SUMO_VEHICLE_ZERO_ID = 1_000_000


def _sumo_track_id(vid: str) -> int:
    return int(vid) or SUMO_VEHICLE_ZERO_ID


def renumber_vehicle_zero(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Stored SUMO trajectories and labels written before the renumbering still call vehicle "0" track 0."""
    if df is None:
        return None
    out = df.copy()
    for col in ("track_id", "track_id_a", "track_id_b"):
        if col in out:
            out.loc[out[col] == 0, col] = SUMO_VEHICLE_ZERO_ID
    if "track_id_a" in out:
        pair = out[["track_id_a", "track_id_b"]]
        out["track_id_a"], out["track_id_b"] = pair.min(axis=1), pair.max(axis=1)
        out["pair_id"] = out.track_id_a.astype(str) + "_" + out.track_id_b.astype(str)
    return out


def vtype_lengths(sumocfg: str) -> dict[str, float]:
    """Length of every vType a scenario declares in its route and additional files."""
    base, lengths = Path(sumocfg).parent, {}
    for el in ET.parse(sumocfg).getroot().iter():
        if el.tag not in ("route-files", "additional-files"):
            continue
        for name in el.get("value", "").split(","):
            path = base / name.strip()
            if name.strip() and path.exists():
                for vt in ET.parse(path).getroot().iter("vType"):
                    default = SUMO_CLASS_LENGTH_M.get(vt.get("vClass", "passenger"), 5.0)
                    lengths[vt.get("id")] = float(vt.get("length") or default)
    return lengths


def fcd_to_trajectories(fcd_xml: str, scene_id: str, step_length: float = 0.1,
                        out_hz: float = 10.0, vehicle_length: float = 5.0,
                        lengths: dict[str, float] | None = None) -> pd.DataFrame:
    """`lengths` maps vType to metres (see vtype_lengths); a type not in it is taken as `vehicle_length` long."""
    rows = []
    for _, el in ET.iterparse(fcd_xml, events=("end",)):
        if el.tag != "timestep":
            continue
        t = float(el.get("time"))
        for v in el.findall("vehicle"):
            rows.append((t, v.get("id"), float(v.get("x")), float(v.get("y")),
                         float(v.get("speed")), float(v.get("angle")), v.get("type"), v.get("lane"), False))
        for p in el.findall("person"):
            rows.append((t, p.get("id"), float(p.get("x")), float(p.get("y")),
                         float(p.get("speed") or 0.0), float(p.get("angle") or 0.0),
                         p.get("type") or "person", p.get("lane") or p.get("edge") or "", True))
        el.clear()
    if not rows:
        return pd.DataFrame(columns=TRAJ_COLUMNS + ["lane_change"])

    df = pd.DataFrame(rows, columns=["t", "vid", "x", "y", "speed", "angle", "vtype", "lane", "is_person"])
    # SUMO numbers persons and vehicles separately; keep a clash anywhere in the run from merging two road users
    clash = df["is_person"] & df["vid"].isin(set(df.loc[~df["is_person"], "vid"]))
    df.loc[clash, "vid"] = "person:" + df.loc[clash, "vid"]
    df["cls"] = [_map_sumo_vtype(vt, ip) for vt, ip in zip(df["vtype"], df["is_person"])]
    # SUMO angle: degrees, 0 = north, clockwise. Convert to maths heading (0 = east, CCW).
    rad = np.deg2rad(df["angle"])
    df["vx"], df["vy"] = df["speed"] * np.sin(rad), df["speed"] * np.cos(rad)
    df["heading"] = np.arctan2(df["vy"], df["vx"])
    # SUMO vehicle x, y is the FRONT bumper; shift to centre (persons are already centred)
    length = df["vtype"].map(lengths or {}).astype(float).fillna(vehicle_length)
    half_len = np.where(df["is_person"], 0.0, length / 2.0)
    df["x"] -= np.sin(rad) * half_len
    df["y"] -= np.cos(rad) * half_len
    df = df.sort_values(["vid", "t"])
    df["accel"] = df.groupby("vid")["speed"].diff() / df.groupby("vid")["t"].diff()
    df["accel"] = df["accel"].fillna(0.0)
    # lane change = same road (edge), different lane index, compared with the vehicle's previous sample
    lane_s = df["lane"].fillna("").astype(str)
    has_idx = lane_s.str.contains(r"_\d+$", regex=True)
    edge = pd.Series(np.where(has_idx, lane_s.str.rsplit("_", n=1).str[0], lane_s), index=df.index)
    idx = pd.to_numeric(
        pd.Series(np.where(has_idx, lane_s.str.rsplit("_", n=1).str[1], -1), index=df.index),
        errors="coerce",
    ).fillna(-1).astype(int)
    prev_edge, prev_idx = edge.groupby(df["vid"]).shift(), idx.groupby(df["vid"]).shift()
    changed = ((~df["is_person"]) & has_idx & (edge == prev_edge) & (idx != prev_idx)).astype(float)
    df["lane_change"] = changed.groupby(df["vid"]).transform(lambda s: s.rolling(20, min_periods=1).max())  # last 2 s
    df["frame"] = np.round(df["t"] / step_length).astype(int)
    step = max(1, round(1 / (out_hz * step_length)))
    df = df[df.frame % step == 0].copy()
    # Keep numeric SUMO vehicle IDs intact so SSM / collision logs join cleanly, offset non-numeric IDs (e.g. persons)
    is_num = df["vid"].astype(str).str.fullmatch(r"\d+")
    if is_num.all():
        df["track_id"] = [_sumo_track_id(v) for v in df["vid"]]
    else:
        num_vals = df.loc[is_num, "vid"].astype(int)
        offset = int(num_vals.max()) + 10000 if len(num_vals) else 10000
        non_num_map = {v: offset + i for i, v in enumerate(df.loc[~is_num, "vid"].unique())}
        df["track_id"] = [_sumo_track_id(v) if n else non_num_map[v] for v, n in zip(df["vid"], is_num)]
    df["scene_id"], df["source"] = scene_id, "sumo"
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
    skipped = 0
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
            if el.get("ego", "").isdigit() and el.get("foe", "").isdigit():
                rows.append((_sumo_track_id(el.get("ego")), _sumo_track_id(el.get("foe")), t, m, v))
            else:
                skipped += 1
        el.clear()
    if "collision" in use and collision_xml and Path(collision_xml).exists():
        for _, el in ET.iterparse(collision_xml, events=("end",)):
            if el.tag == "collision":
                if el.get("collider", "").isdigit() and el.get("victim", "").isdigit():
                    rows.append((_sumo_track_id(el.get("collider")), _sumo_track_id(el.get("victim")),
                                 float(el.get("time")), "collision", 0.0))
                else:
                    skipped += 1
    if skipped:
        warnings.warn(f"{scene_id}: skipped {skipped} ground-truth events with non-numeric SUMO ids", stacklevel=2)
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
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        rows = [(scene_id, _sumo_track_id(m.group(1)), float(m.group(2)))
                for line in f if (m := pat.search(line))]
    return pd.DataFrame(rows, columns=["scene_id", "track_id", "t"])
