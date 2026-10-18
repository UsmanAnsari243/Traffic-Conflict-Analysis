"""Downloads pretrained YOLO weights into models/detector/."""
import shutil
from pathlib import Path

from ultralytics import YOLO

dest = Path("models/detector/yolov8n.pt")
dest.parent.mkdir(parents=True, exist_ok=True)
YOLO("yolov8n.pt")                      # ultralytics downloads into the current folder
shutil.move("yolov8n.pt", dest)
print("saved", dest)
