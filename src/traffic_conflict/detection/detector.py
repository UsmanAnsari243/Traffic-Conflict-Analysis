"""Wraps a pretrained YOLO detector and returns per-frame bounding boxes.

The full pipeline uses tracking.tracker.track_video, which runs detection and ByteTrack in one pass.
This class is for detection-only experiments (e.g. notebook 02) and for measuring detector FPS alone.
"""
from ultralytics import YOLO

from ..tracking.tracker import VEHICLE_CLASSES


class VehicleDetector:
    def __init__(self, weights_path: str, conf_threshold: float = 0.4):
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold

    def detect(self, frame):
        """Return a list of detections: (x1, y1, x2, y2, score, class_name)."""
        r = self.model.predict(frame, conf=self.conf_threshold, classes=list(VEHICLE_CLASSES),
                               verbose=False)[0]
        return [(*box, score, VEHICLE_CLASSES[int(c)])
                for box, score, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                         r.boxes.cls.tolist())]
