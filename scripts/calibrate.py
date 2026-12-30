"""
calibrate.py

Run this once per monitor/resolution setup. It takes a full-screen
screenshot, shows it in an OpenCV window, and lets you drag boxes over:
  - your health bar
  - opponent health bar
  - a region roughly covering the play area (used for distance estimation)

Saves the pixel coordinates to configs/regions.json for capture.py to use.

Usage:
    1. Launch Tekken 8, get into Practice mode against a dummy, pause on
       a frame where both health bars are visible.
    2. Alt-tab out (or run this from a second monitor) and run:
         python scripts/calibrate.py
    3. Drag a box over each region when prompted, press ENTER to confirm,
       ESC to skip.
"""

from __future__ import annotations
import ctypes
import json
from pathlib import Path
import sys
import cv2
import mss
import numpy as np

REGION_NAMES = ["player_health", "opponent_health", "play_area"]
OUT_PATH = Path(__file__).resolve().parent.parent / "configs" / "regions.json"


def enable_dpi_awareness() -> None:
    """Ensure physical pixel coordinates match between mss and OpenCV on Windows."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass


def select_region(img: np.ndarray, label: str):
    print(f"Drag a box over: {label}  (ENTER to confirm, ESC to skip)")
    box = cv2.selectROI(f"Select: {label}", img, showCrosshair=True)
    cv2.destroyWindow(f"Select: {label}")
    x, y, w, h = box
    if w == 0 or h == 0:
        return None
    return {"left": int(x), "top": int(y), "width": int(w), "height": int(h)}


def main():
    enable_dpi_awareness()
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        shot = np.array(sct.grab(monitor))

    img_bgr = shot[:, :, :3]
    regions = {}
    for name in REGION_NAMES:
        box = select_region(img_bgr, name)
        if box is not None:
            regions[name] = box

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(regions, f, indent=2)
    print(f"Saved {len(regions)} regions to {OUT_PATH}")


if __name__ == "__main__":
    main()
