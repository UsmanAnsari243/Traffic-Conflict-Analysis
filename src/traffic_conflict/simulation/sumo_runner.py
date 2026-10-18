"""Runs SUMO scenarios and converts FCD output into the same trajectory format as video."""
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from ..utils.io import TRAJ_COLUMNS


def run_sumo(sumocfg: str, fcd_out: str, seed: int = 42, end: int = 600):
    subprocess.run(["sumo", "-c", sumocfg, "--fcd-output", fcd_out,
                    "--seed", str(seed), "--end", str(end),
                    "--collision.action", "warn", "--no-step-log", "true"], check=True)


def fcd_to_trajectories(fcd_xml: str, scene_id: str, step_length: float = 0.1,
                        out_hz: float = 10.0, vehicle_length: float = 5.0) -> pd.DataFrame:
    rows = []
    for _, el in ET.iterparse(fcd_xml, events=("end",)):
        if el.tag != "timestep":
            continue
        t = float(el.get("time"))
        for v in el.findall("vehicle"):
            rows.append((t, v.get("id"), float(v.get("x")), float(v.get("y")),
                         float(v.get("speed")), float(v.get("angle")), v.get("type")))
        el.clear()
    df = pd.DataFrame(rows, columns=["t", "vid", "x", "y", "speed", "angle", "vtype"])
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
    df["frame"] = np.round(df["t"] / step_length).astype(int)
    step = max(1, round(1 / (out_hz * step_length)))
    df = df[df.frame % step == 0].copy()
    df["track_id"] = pd.factorize(df["vid"])[0]
    df["scene_id"], df["source"], df["cls"] = scene_id, "sumo", "car"
    df["u"] = df["v"] = np.nan
    return df[TRAJ_COLUMNS].reset_index(drop=True)
