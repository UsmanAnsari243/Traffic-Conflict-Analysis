"""Leave only the headless OpenCV build installed.

ultralytics depends on opencv-python, so installing it also installs the windowed build next to
opencv-python-headless. Both write the same cv2 package; this removes the windowed one and
reinstalls the headless one so the files on disk are the headless ones.
"""
import subprocess
import sys

pip = [sys.executable, "-m", "pip"]
subprocess.run(pip + ["uninstall", "-y", "opencv-python", "opencv-python-headless"], check=True)
subprocess.run(pip + ["install", "--no-deps", "opencv-python-headless>=4.9"], check=True)
