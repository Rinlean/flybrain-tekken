"""
capture.py

Fast screen capture using `mss` (wraps native OS capture APIs -- on
Windows this rides on DXGI/GDI under the hood, cheap enough to hit
60+ fps without eating your whole latency budget the way a slow
screenshot-then-decode pipeline would).

You configure regions once using configs/regions.json (see calibrate.py
for a helper to find pixel coordinates), then this module just grabs
those crops every frame.
"""

from __future__ import annotations
import json
import numpy as np
import mss


class RegionCapture:
    def __init__(self, config_path: str):
        with open(config_path) as f:
            self.regions: dict = json.load(f)
        self.sct = mss.mss()

    def grab(self, region_name: str) -> np.ndarray:
        """Returns an HxWx4 (BGRA) numpy array for the named region."""
        box = self.regions[region_name]  # {"left":, "top":, "width":, "height":}
        shot = self.sct.grab(box)
        return np.array(shot)  # BGRA

    def grab_all(self) -> dict[str, np.ndarray]:
        return {name: self.grab(name) for name in self.regions}

    def full_frame(self, monitor_index: int = 1) -> np.ndarray:
        shot = self.sct.grab(self.sct.monitors[monitor_index])
        return np.array(shot)
