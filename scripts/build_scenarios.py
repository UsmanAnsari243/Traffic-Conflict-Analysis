"""CLI: (re)generate the SUMO network, routes and .sumocfg for the four core 3x3 scenarios.

python scripts/build_scenarios.py
Scenarios differ only in driver behaviour on the same 3x3 junction grid:
  safe_interaction       100% careful drivers, light traffic (one new car every 2.5 s)
  potentially_dangerous  25% aggressive drivers, dense traffic (one every 1.2 s)
  near_miss              60% aggressive drivers, dense traffic
  after_intervention     near_miss traffic, but the aggressive drivers are made careful
                         (no speeding, no ignoring right of way, normal following gap)
"""
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import sumo

SUMO_HOME = sumo.SUMO_HOME
BIN = Path(SUMO_HOME) / "bin"
ROOT = Path("simulation/sumo")
NET = ROOT / "networks/grid.net.xml"

CAREFUL = {"accel": "2.6", "decel": "4.5", "sigma": "0.3", "tau": "1.2", "minGap": "2.5", "speedFactor": "1.0"}
AGGRESSIVE = {"accel": "3.5", "decel": "6.0", "sigma": "0.8", "tau": "0.4", "minGap": "0.8", "speedFactor": "1.3",
              "lcAssertive": "3", "lcCooperative": "0.2", "lcSpeedGain": "5.0", "lcPushy": "0.8",
              "lcKeepRight": "0.0", "lcOvertakeRight": "1.0",
              "jmIgnoreFoeProb": "0.5", "jmIgnoreFoeSpeed": "12", "jmTimegapMinor": "0.5"}
TAMED = dict(AGGRESSIVE, sigma="0.3", tau="1.2", minGap="2.5", speedFactor="1.0",
             lcAssertive="1.0", lcCooperative="1.0", lcSpeedGain="1.0", lcPushy="0.0",
             jmIgnoreFoeProb="0", jmTimegapMinor="1.0")
# scenario: (share of aggressive drivers, seconds between new vehicles)
SCENARIOS = {"safe_interaction": (0.0, 2.5), "potentially_dangerous": (0.25, 1.2), "near_miss": (0.6, 1.2)}


def vtypes_xml(share: float) -> str:
    attrs = lambda d: " ".join(f'{k}="{v}"' for k, v in d.items())
    return f"""<additional>
  <vType id="careful" {attrs(CAREFUL)}/>
  <vType id="aggressive" {attrs(AGGRESSIVE)}/>
  <vTypeDistribution id="mix" vTypes="careful aggressive" probabilities="{1 - share:.2f} {share:.2f}"/>
</additional>
"""


def sumocfg(name: str) -> str:
    return f"""<configuration>
  <input>
    <net-file value="../../networks/grid.net.xml"/>
    <route-files value="../../routes/{name}.rou.xml"/>
  </input>
  <time><step-length value="0.1"/></time>
</configuration>
"""


def main():
    env = dict(os.environ, SUMO_HOME=SUMO_HOME)
    NET.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(BIN / "netgenerate"), "--grid", "--grid.number", "3", "--grid.length", "100",
                    "--default.lanenumber", "2", "--default-junction-type", "priority",
                    "--no-turnarounds", "true", "-o", str(NET)], check=True, env=env)
    routes = ROOT / "routes"
    for name, (share, period) in SCENARIOS.items():
        vt = routes / f"{name}.vtypes.xml"
        vt.write_text(vtypes_xml(share))
        subprocess.run([sys.executable, f"{SUMO_HOME}/tools/randomTrips.py", "-n", str(NET),
                        "-o", str(routes / f"{name}.trips.xml"), "-r", str(routes / f"{name}.rou.xml"),
                        "-e", "600", "-p", str(period), "--seed", "1", "--trip-attributes", 'type="mix"',
                        "--additional-file", str(vt), "--validate"], check=True, env=env)
    # after_intervention: identical vehicles and routes to near_miss, aggressive type tamed
    tree = ET.parse(routes / "near_miss.rou.xml")
    for vt in tree.getroot().iter("vType"):
        if vt.get("id") == "aggressive":
            for k, v in TAMED.items():
                vt.set(k, v)
    tree.write(routes / "after_intervention.rou.xml")
    for name in [*SCENARIOS, "after_intervention"]:
        d = ROOT / "scenarios" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.sumocfg").write_text(sumocfg(name))
    for f in routes.glob("*.trips.xml"):
        f.unlink()
    print("built", NET, "and 4 scenarios")


if __name__ == "__main__":
    main()
