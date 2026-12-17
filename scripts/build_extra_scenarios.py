"""Build multi-topology SUMO scenarios for diverse traffic-conflict training:

  1. highway_cutin   3-lane high-speed (110 km/h) mainline + lane-drop/merge weave (dense-free flow)
  2. rural_opposing  undivided 2-way road (90 km/h) with opposite-lane overtaking (--opposites.guess)
  3. arterial_cross  sparse high-speed (80 km/h) unsignalized 4-way crossing (abrupt lateral cut-offs)

These expand training diversity across sparse density (1-15 pairs), high speeds (70-130 km/h),
and opposing/crossing maneuvers missing from the 50 km/h 3x3 urban grid.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import sumo

ROOT = Path(__file__).resolve().parents[1]
SUMO_HOME = sumo.SUMO_HOME
BIN = Path(SUMO_HOME) / "bin"
SUMO_DIR = ROOT / "simulation" / "sumo"

FAST_SAFE = {
    "accel": "2.8", "decel": "4.5", "sigma": "0.25", "tau": "1.2", "minGap": "2.5",
    "speedFactor": "1.0", "speedDev": "0.08",
}
CUTIN_AGGRESSIVE = {
    "accel": "3.8", "decel": "6.5", "sigma": "0.65", "tau": "0.30", "minGap": "0.4",
    "speedFactor": "1.28", "speedDev": "0.12",
    "lcAssertive": "8.0", "lcCooperative": "0.05", "lcSpeedGain": "10.0", "lcPushy": "1.0",
    "lcKeepRight": "0.0", "lcOvertakeRight": "1.0", "lcOpposite": "1.0",
    "jmIgnoreFoeProb": "0.65", "jmIgnoreFoeSpeed": "32", "jmTimegapMinor": "0.25",
}
SLOW_TRUCK = {
    "vClass": "truck", "length": "9.0", "accel": "1.5", "decel": "3.5", "sigma": "0.2",
    "tau": "1.4", "minGap": "3.0", "speedFactor": "0.45", "speedDev": "0.05",
}
BICYCLE_VRU = {
    "vClass": "bicycle", "length": "1.8", "width": "0.65", "accel": "1.4", "decel": "3.5",
    "sigma": "0.3", "tau": "1.0", "minGap": "1.0", "maxSpeed": "6.5", "speedFactor": "1.0", "speedDev": "0.12",
}
MOTORCYCLE_VRU = {
    "vClass": "motorcycle", "length": "2.1", "width": "0.8", "accel": "3.5", "decel": "5.5",
    "sigma": "0.4", "tau": "0.6", "minGap": "1.0", "speedFactor": "1.15", "speedDev": "0.15",
}


def _attrs(d: dict[str, str]) -> str:
    return " ".join(f'{k}="{v}"' for k, v in d.items())


def _write_vtypes(path: Path, safe_p: float, agg_p: float, truck_p: float,
                  bike_p: float = 0.0, moto_p: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vtypes = [
        f'  <vType id="fast_safe" {_attrs(FAST_SAFE)}/>',
        f'  <vType id="cutin_agg" {_attrs(CUTIN_AGGRESSIVE)}/>',
        f'  <vType id="slow_truck" {_attrs(SLOW_TRUCK)}/>',
    ]
    names = ["fast_safe", "cutin_agg", "slow_truck"]
    probs = [safe_p, agg_p, truck_p]
    if bike_p > 0.0:
        vtypes.append(f'  <vType id="bicycle_vru" {_attrs(BICYCLE_VRU)}/>')
        names.append("bicycle_vru")
        probs.append(bike_p)
    if moto_p > 0.0:
        vtypes.append(f'  <vType id="moto_vru" {_attrs(MOTORCYCLE_VRU)}/>')
        names.append("moto_vru")
        probs.append(moto_p)
    vtypes_block = "\n".join(vtypes)
    prob_str = " ".join(f"{p:.2f}" for p in probs)
    names_str = " ".join(names)
    path.write_text(
        f"""<additional>
{vtypes_block}
  <vTypeDistribution id="mix" vTypes="{names_str}" probabilities="{prob_str}"/>
</additional>
""",
        encoding="utf-8",
    )


def _write_sumocfg(name: str, net_name: str) -> None:
    sc_dir = SUMO_DIR / "scenarios" / name
    sc_dir.mkdir(parents=True, exist_ok=True)
    (sc_dir / f"{name}.sumocfg").write_text(
        f"""<configuration>
  <input>
    <net-file value="../../networks/{net_name}"/>
    <route-files value="../../routes/{name}.rou.xml"/>
  </input>
  <time><step-length value="0.1"/></time>
</configuration>
""",
        encoding="utf-8",
    )


def _run_netconvert(tmp_dir: Path, nodes_xml: str, edges_xml: str, out_net: Path, extra_flags: list[str], env: dict[str, str]) -> Path:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    nodes = tmp_dir / "n.nod.xml"
    edges = tmp_dir / "e.edg.xml"
    nodes.write_text(nodes_xml, encoding="utf-8")
    edges.write_text(edges_xml, encoding="utf-8")
    subprocess.run(
        [str(BIN / "netconvert"), "--node-files", str(nodes), "--edge-files", str(edges),
         "--no-turnarounds", "true", *extra_flags, "-o", str(out_net)],
        check=True,
        env=env,
    )
    for f in tmp_dir.iterdir():
        f.unlink()
    tmp_dir.rmdir()
    return out_net


def build_highway_net(env: dict[str, str]) -> Path:
    # 1.2 km corridor with a 3->2 lane bottleneck weave + zipper merge ramp (keeps traffic flowing at 90-130 km/h)
    nodes_xml = """<nodes>
  <node id="n0" x="-600.0" y="0.0" type="priority"/>
  <node id="n1" x="-100.0" y="0.0" type="zipper"/>
  <node id="n2" x="250.0" y="0.0" type="priority"/>
  <node id="n3" x="700.0" y="0.0" type="priority"/>
  <node id="r1_in" x="-420.0" y="-45.0" type="priority"/>
  <node id="r2_out" x="550.0" y="-45.0" type="priority"/>
</nodes>
"""
    edges_xml = """<edges>
  <edge id="hw_0" from="n0" to="n1" numLanes="3" speed="30.6" priority="10"/>
  <edge id="hw_1" from="n1" to="n2" numLanes="2" speed="30.6" priority="10"/>
  <edge id="hw_2" from="n2" to="n3" numLanes="3" speed="30.6" priority="10"/>
  <edge id="ramp1" from="r1_in" to="n1" numLanes="1" speed="27.8" priority="8"/>
  <edge id="offramp" from="n2" to="r2_out" numLanes="1" speed="27.8" priority="6"/>
</edges>
"""
    return _run_netconvert(SUMO_DIR / "networks/_tmp_hw", nodes_xml, edges_xml, SUMO_DIR / "networks/highway.net.xml", [], env)


def build_rural_net(env: dict[str, str]) -> Path:
    # Undivided 2-way highway with midpoint node so routes span W->M->E and E->M->W with opposite-lane overtaking
    nodes_xml = """<nodes>
  <node id="W" x="-600.0" y="0.0" type="priority"/>
  <node id="M" x="0.0" y="0.0" type="priority"/>
  <node id="E" x="600.0" y="0.0" type="priority"/>
</nodes>
"""
    edges_xml = """<edges>
  <edge id="W_M" from="W" to="M" numLanes="1" speed="25.0" priority="8"/>
  <edge id="M_E" from="M" to="E" numLanes="1" speed="25.0" priority="8"/>
  <edge id="E_M" from="E" to="M" numLanes="1" speed="25.0" priority="8"/>
  <edge id="M_W" from="M" to="W" numLanes="1" speed="25.0" priority="8"/>
</edges>
"""
    return _run_netconvert(
        SUMO_DIR / "networks/_tmp_rural",
        nodes_xml,
        edges_xml,
        SUMO_DIR / "networks/rural.net.xml",
        ["--opposites.guess", "true", "--opposites.guess.fix-lengths", "true"],
        env,
    )


def build_arterial_net(env: dict[str, str]) -> Path:
    # Unsignalized high-speed 80 km/h 2-lane 4-way crossroad (sparse cross-traffic, left-turn opposing & cut-offs; 2 lanes prevents SUMO SSM link warnings)
    nodes_xml = """<nodes>
  <node id="W" x="-400.0" y="0.0" type="priority"/>
  <node id="C" x="0.0" y="0.0" type="priority"/>
  <node id="E" x="400.0" y="0.0" type="priority"/>
  <node id="S" x="0.0" y="-300.0" type="priority"/>
  <node id="N" x="0.0" y="300.0" type="priority"/>
</nodes>
"""
    edges_xml = """<edges>
  <edge id="W_C" from="W" to="C" numLanes="2" speed="22.2" priority="10"/>
  <edge id="C_W" from="C" to="W" numLanes="2" speed="22.2" priority="10"/>
  <edge id="C_E" from="C" to="E" numLanes="2" speed="22.2" priority="10"/>
  <edge id="E_C" from="E" to="C" numLanes="2" speed="22.2" priority="10"/>
  <edge id="S_C" from="S" to="C" numLanes="2" speed="19.4" priority="2"/>
  <edge id="C_S" from="C" to="S" numLanes="2" speed="19.4" priority="2"/>
  <edge id="C_N" from="C" to="N" numLanes="2" speed="19.4" priority="2"/>
  <edge id="N_C" from="N" to="C" numLanes="2" speed="19.4" priority="2"/>
</edges>
"""
    return _run_netconvert(SUMO_DIR / "networks/_tmp_art", nodes_xml, edges_xml, SUMO_DIR / "networks/arterial.net.xml", [], env)


def build_routes(name: str, net_file: Path, period: float, vtype_probs: tuple[float, ...],
                 env: dict[str, str], fringe_factor: float = 20.0) -> None:
    routes_dir = SUMO_DIR / "routes"
    vt = routes_dir / f"{name}.vtypes.xml"
    _write_vtypes(vt, *vtype_probs)
    trips = routes_dir / f"{name}.trips.xml"
    rou = routes_dir / f"{name}.rou.xml"
    subprocess.run(
        [
            sys.executable, f"{SUMO_HOME}/tools/randomTrips.py",
            "-n", str(net_file),
            "-o", str(trips),
            "-r", str(rou),
            "-e", "600",
            "-p", str(period),
            "--seed", "42",
            "--allow-fringe",
            "--fringe-factor", str(fringe_factor),
            "--trip-attributes", 'type="mix" departSpeed="max" departLane="best" departPos="free"',
            "--additional-file", str(vt),
            "--validate",
        ],
        check=True,
        env=env,
    )
    trips.unlink(missing_ok=True)


def simulate_extra_training_scenes(seeds: list[int] | None = None, end_s: int = 300) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from traffic_conflict.risk.dataset import build_scene_features, save_scene
    from traffic_conflict.simulation.sumo_runner import (
        fcd_to_trajectories,
        junction_zones,
        parse_ground_truth,
        run_sumo,
        vtype_lengths,
    )
    from traffic_conflict.utils.config import cfg

    if seeds is None:
        s = cfg("splits")
        seeds = list(dict.fromkeys(
            (s.get("extra_train_seeds") or [])
            + (s.get("extra_val_seeds") or [])
            + (s.get("extra_test_seeds") or [])
        )) or [1, 4, 5, 6, 8, 101, 102, 103, 104, 105]
    specs = [
        ("highway_cutin", "highway.net.xml"),
        ("rural_opposing", "rural.net.xml"),
        ("arterial_cross", "arterial.net.xml"),
    ]
    raw = ROOT / "data" / "raw" / "simulation"
    raw.mkdir(parents=True, exist_ok=True)
    total_rows = total_lbl = total_ssm = 0
    for sc, net_name in specs:
        zones = junction_zones(str(SUMO_DIR / "networks" / net_name), half=15.0)
        cfg = str(SUMO_DIR / "scenarios" / sc / f"{sc}.sumocfg")
        sc_rows = sc_lbl = sc_ssm = 0
        for seed in seeds:
            scene = f"{sc}_s{seed}"
            fcd, ssm, coll, log = (str(raw / f"{scene}{ext}") for ext in (".fcd.xml", ".ssm.xml", ".collisions.xml", ".log"))
            run_sumo(cfg, fcd, seed=seed, end=end_s, ssm_out=ssm, collision_out=coll, log_out=log)
            traj = fcd_to_trajectories(fcd, scene, lengths=vtype_lengths(cfg))
            gt = parse_ground_truth(ssm, coll, scene)
            feats = build_scene_features(traj, zone=zones, gt=gt)
            save_scene(scene, feats)
            sc_rows += len(feats)
            sc_lbl += int(feats["label"].sum())
            sc_ssm += int(feats["label_ssm"].sum())
        total_rows += sc_rows
        total_lbl += sc_lbl
        total_ssm += sc_ssm
        print(f"  {sc} ({len(seeds)} seeds): rows={sc_rows:,}, label_pos={sc_lbl:,}, ssm_pos={sc_ssm:,}")
    print(f"Extra training corpus saved: total rows={total_rows:,}, label_pos={total_lbl:,}, ssm_pos={total_ssm:,}")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true", help="run extra training seeds and save feature parquets")
    ap.add_argument("--with-vru", action=argparse.BooleanOptionalAction, default=True,
                    help="mix bicycles & motorcycles into arterial_cross VRU scenarios")
    ap.add_argument("--end", type=int, default=300)
    args = ap.parse_args()

    env = dict(os.environ, SUMO_HOME=SUMO_HOME)
    hw_net = build_highway_net(env)
    rural_net = build_rural_net(env)
    art_net = build_arterial_net(env)

    # Sparse high-speed regimes so density stays ~1-20 and speed stays 18-35 m/s without jamming
    build_routes("highway_cutin", hw_net, period=3.5, vtype_probs=(0.25, 0.55, 0.15, 0.0, 0.05), env=env, fringe_factor=25.0)
    _write_sumocfg("highway_cutin", "highway.net.xml")

    build_routes("rural_opposing", rural_net, period=3.4, vtype_probs=(0.15, 0.55, 0.30), env=env, fringe_factor=50.0)
    _write_sumocfg("rural_opposing", "rural.net.xml")

    art_probs = (0.20, 0.52, 0.08, 0.12, 0.08) if args.with_vru else (0.25, 0.65, 0.10)
    build_routes("arterial_cross", art_net, period=2.6, vtype_probs=art_probs, env=env, fringe_factor=25.0)
    _write_sumocfg("arterial_cross", "arterial.net.xml")

    print("Built multi-topology networks and routes: highway_cutin, rural_opposing, arterial_cross")
    if args.simulate:
        simulate_extra_training_scenes(end_s=args.end)


if __name__ == "__main__":
    main()
