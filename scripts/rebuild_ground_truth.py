"""CLI: re-read SUMO's saved conflict logs (data/raw/simulation/*.ssm.xml) with the current thresholds in
configs/risk.yaml, without re-running the simulations. Use after changing ground_truth.* settings.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traffic_conflict.simulation.sumo_runner import parse_ground_truth

raw, out = Path("data/raw/simulation"), Path("data/processed/ground_truth")
out.mkdir(parents=True, exist_ok=True)
for ssm in sorted(raw.glob("*.ssm.xml")):
    scene = ssm.name.removesuffix(".ssm.xml")
    gt = parse_ground_truth(str(ssm), str(raw / f"{scene}.collisions.xml"), scene)
    gt.to_csv(out / f"{scene}.csv", index=False)
    print(f"{scene}: {len(gt)} conflicts {gt.measure.value_counts().to_dict()}")
