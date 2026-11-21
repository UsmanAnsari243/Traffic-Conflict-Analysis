"""Creates a synthetic traffic video clip (5s, 25 FPS) for immediate demo and testing."""
from pathlib import Path
import cv2
import numpy as np


def generate_demo_video(out_path: str = "data/samples/demo_traffic.mp4") -> str:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    w, h = 1280, 720
    fps = 25.0
    duration = 5.0
    n_frames = int(fps * duration)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(dest), fourcc, fps, (w, h))

    for i in range(n_frames):
        t = i / fps
        # Draw asphalt road
        frame = np.full((h, w, 3), 40, dtype=np.uint8)
        # Road lane boundaries
        cv2.line(frame, (100, 100), (0, h), (200, 200, 200), 4)
        cv2.line(frame, (w - 100, 100), (w, h), (200, 200, 200), 4)
        cv2.line(frame, (w // 2, 100), (w // 2, h), (220, 200, 50), 3)

        # Vehicle 1 (Lead car, blue) moving forward, decelerates at t=2.0s
        if t < 2.0:
            y1 = int(250 + t * 40)
        else:
            y1 = int(330 + (t - 2.0) * 10)  # slows down heavily
        x1 = w // 2 - 120

        # Vehicle 2 (Following car, red) approaches fast
        y2 = int(120 + t * 65)
        x2 = w // 2 - 120

        # Draw vehicle bodies
        cv2.rectangle(frame, (x1 - 30, y1 - 40), (x1 + 30, y1 + 40), (220, 100, 50), -1)
        cv2.rectangle(frame, (x1 - 30, y1 - 40), (x1 + 30, y1 + 40), (255, 255, 255), 2)
        cv2.putText(frame, "LEAD", (x1 - 25, y1 - 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.rectangle(frame, (x2 - 30, y2 - 40), (x2 + 30, y2 + 40), (50, 50, 230), -1)
        cv2.rectangle(frame, (x2 - 30, y2 - 40), (x2 + 30, y2 + 40), (255, 255, 255), 2)
        cv2.putText(frame, "TAILGATER", (x2 - 35, y2 - 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        out.write(frame)

    out.release()
    print(f"Generated demo video: {dest} ({n_frames} frames)")
    return str(dest)


if __name__ == "__main__":
    generate_demo_video()
