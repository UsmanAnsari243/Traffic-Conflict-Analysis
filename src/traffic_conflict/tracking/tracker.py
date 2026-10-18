"""Stages 01-02: YOLO detection + ByteTrack tracking in one pass -> tracks.csv."""
import time

import pandas as pd
from ultralytics import YOLO

# COCO class ids the pretrained YOLO already knows
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def track_video(video_path: str, scene_id: str, weights: str = "yolov8n.pt",
                conf: float = 0.4, tracker: str = "bytetrack.yaml") -> tuple[pd.DataFrame, float]:
    """Run detector + tracker over a video. Returns (tracks dataframe, processing FPS)."""
    model = YOLO(weights)
    rows, n_frames, t0 = [], 0, time.time()
    results = model.track(source=video_path, stream=True, persist=True, conf=conf,
                          classes=list(VEHICLE_CLASSES), tracker=tracker, verbose=False)
    for frame_idx, r in enumerate(results):
        n_frames += 1
        if r.boxes.id is None:          # no confirmed tracks in this frame
            continue
        ids = r.boxes.id.int().tolist()
        xyxy = r.boxes.xyxy.tolist()
        cls = r.boxes.cls.int().tolist()
        confs = r.boxes.conf.tolist()
        for tid, (x1, y1, x2, y2), c, s in zip(ids, xyxy, cls, confs):
            rows.append(dict(scene_id=scene_id, frame=frame_idx, track_id=tid,
                             cls=VEHICLE_CLASSES[c], conf=round(s, 3),
                             x1=x1, y1=y1, x2=x2, y2=y2))
    fps = n_frames / (time.time() - t0)
    return pd.DataFrame(rows), fps
