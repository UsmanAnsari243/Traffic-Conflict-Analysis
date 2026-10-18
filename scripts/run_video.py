"""CLI: python scripts/run_video.py --video data/raw/videos/x.mp4 --calib configs/calib_x.json runs the full pipeline."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cv2

from traffic_conflict.pipeline.run_pipeline import analyse
from traffic_conflict.tracking.tracker import track_video
from traffic_conflict.trajectory.calibration import load_homography
from traffic_conflict.trajectory.motion import tracks_to_trajectories
from traffic_conflict.utils.visualization import render_video

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--calib", required=True)
ap.add_argument("--model", default="models/risk/gbm.joblib")
args = ap.parse_args()

scene = Path(args.video).stem
fps = cv2.VideoCapture(args.video).get(cv2.CAP_PROP_FPS)
tracks, proc_fps = track_video(args.video, scene, weights="models/detector/yolov8n.pt")
Path("data/interim/tracks").mkdir(parents=True, exist_ok=True)
tracks.to_csv(f"data/interim/tracks/{scene}.csv", index=False)
print(f"tracked {tracks.track_id.nunique()} vehicles at {proc_fps:.1f} FPS")

traj = tracks_to_trajectories(tracks, load_homography(args.calib), fps)
traj["scene_id"] = scene
Path("data/processed/trajectories").mkdir(parents=True, exist_ok=True)
traj.to_csv(f"data/processed/trajectories/{scene}.csv", index=False)

pairs, events = analyse(traj, args.model, f"outputs/{scene}")
print("events:", len(events))
if len(events):
    render_video(args.video, tracks, events, f"outputs/{scene}/annotated.mp4")
