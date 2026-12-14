"""CLI: click >=4 road points on a video frame, type their real coordinates in metres -> calibration JSON.

python scripts/calibrate.py --video data/raw/videos/junction1.mp4 --out configs/calib_junction1.json
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traffic_conflict.trajectory.calibration import (fit_homography, reprojection_error_m,
                                                     save_calibration)

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

ok, frame = cv2.VideoCapture(args.video).read()
if not ok:
    sys.exit(f"Could not read a frame from {args.video} (missing file or unsupported codec)")
clicks = []


def on_click(event, u, v, *_):
    if event == cv2.EVENT_LBUTTONDOWN:
        clicks.append([u, v])
        cv2.circle(frame, (u, v), 6, (0, 0, 255), -1)
        cv2.putText(frame, str(len(clicks)), (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


cv2.namedWindow("calibrate")
cv2.setMouseCallback("calibrate", on_click)
print("Click 4+ points ON THE ROAD SURFACE (lane-marking corners work best). Press q when done.")
while True:
    cv2.imshow("calibrate", frame)
    if cv2.waitKey(20) & 0xFF == ord("q") or cv2.getWindowProperty("calibrate", cv2.WND_PROP_VISIBLE) < 1:
        break
cv2.destroyAllWindows()
if len(clicks) < 4:
    sys.exit(f"Calibration needs at least 4 points; got {len(clicks)}. Nothing was saved.")

world = []
for i, (u, v) in enumerate(clicks, 1):
    x, y = map(float, input(f"Point {i} at pixel ({u},{v}) -> real x y in metres: ").split())
    world.append([x, y])
H = fit_homography(clicks, world)
print(f"Mean reprojection error: {reprojection_error_m(H, clicks, world):.2f} m (want < 0.5 m)")
save_calibration(args.out, clicks, world)
print("saved", args.out)
