"""
vision.py

Cheap, fast game-state extraction from screen crops. Deliberately avoids
heavy OCR/neural detectors for the core signals (health, damage events)
since those need to run every frame with minimal latency -- simple color
thresholding on a known bar region is both faster and more reliable than
a vision model here.

Tekken health bars: colored bar that shrinks from full width as damage
is taken (yellow "chip" segment trails behind the current red/white
health during combos). We keep it simple for v1: measure what fraction
of the bar's pixels are "healthy color" vs background/empty.

You WILL need to tune the color ranges below by sampling actual pixel
colors from your captured health bar crop -- character skins/stage
lighting can shift things slightly. Use the `sample_colors` helper.
"""

from __future__ import annotations
import numpy as np
import cv2


# Starting-point HSV ranges for Tekken 8's health bar:
# green (healthy), yellow/orange (active damage), red (Rage <25% HP).
# TUNE THESE against your own capture -- run sample_colors() on a
# screenshot crop first.
HEALTH_COLOR_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "healthy": [
        ((35, 80, 80), (85, 255, 255)),    # green healthy bar
        ((15, 80, 80), (35, 255, 255)),    # yellow/orange active damage
        ((0, 80, 80), (15, 255, 255)),     # red Rage (low hue wrap)
        ((165, 80, 80), (179, 255, 255)),  # red Rage (high hue wrap)
    ],
}


def sample_colors(bgr_crop: np.ndarray, n_samples: int = 10):
    """Print HSV values at random points in a crop -- use this against a
    screenshot of a full health bar to calibrate HEALTH_COLOR_RANGES."""
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    rng = np.random.default_rng(0)
    for _ in range(n_samples):
        y, x = rng.integers(0, h), rng.integers(0, w)
        print(f"pixel ({x},{y}) HSV = {hsv[y, x]}")


def health_fraction(
    bgra_crop: np.ndarray,
    anchor: str = "left",
    color_key: str = "healthy",
    min_col_fill: float = 0.3,
    max_gap: int = 2,
) -> float:
    """Returns estimated fraction [0,1] of the health bar that's still
    'alive' colored, scanning outward from the anchored edge (`"left"`
    for P1, `"right"` for P2) with a small gap tolerance so stray pixels
    on the far edge cannot inflate HP."""
    if anchor not in ("left", "right"):
        raise ValueError(f"anchor must be 'left' or 'right', got {anchor!r}")
    if bgra_crop.size == 0 or bgra_crop.shape[0] == 0 or bgra_crop.shape[1] == 0:
        return 0.0

    bgr = bgra_crop[:, :, :3]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=bool)
    for lo, hi in HEALTH_COLOR_RANGES[color_key]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi)) > 0

    col_fill = mask.mean(axis=0)  # fraction of column height matching color
    filled = col_fill >= min_col_fill
    if anchor == "right":
        filled = filled[::-1]

    gap = 0
    last_filled = -1
    for idx, is_filled in enumerate(filled):
        if is_filled:
            last_filled = idx
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break

    return float(last_filled + 1) / len(filled)


class HealthTracker:
    """Tracks health fraction over time and reports damage EVENTS (deltas)
    so the sim can fire a reward pulse exactly when damage occurs, rather
    than every frame."""

    def __init__(self, smoothing: float = 0.5):
        self.last_value: float | None = None
        self.smoothing = smoothing

    def update(self, raw_fraction: float) -> tuple[float, float]:
        """Returns (smoothed_value, delta). delta < 0 means health dropped
        (damage taken) since the last update."""
        if self.last_value is None:
            self.last_value = raw_fraction
            return raw_fraction, 0.0
        smoothed = (self.smoothing * raw_fraction
                    + (1 - self.smoothing) * self.last_value)
        delta = smoothed - self.last_value
        self.last_value = smoothed
        return smoothed, delta


def estimate_distance(play_area_bgra: np.ndarray) -> float:
    """Placeholder distance estimator: returns a rough [0,1] proxy for
    horizontal distance between the two characters using a simple
    foreground-blob heuristic. This is intentionally crude for v1 --
    swap in a small trained detector (e.g. a lightweight YOLO on
    character bounding boxes) once the rest of the loop is validated,
    since character silhouettes vary a lot by costume/stage.
    """
    bgr = play_area_bgra[:, :, :3]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # crude: threshold + find the two largest contours' x-centers
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) < 2:
        return 0.5  # unknown -> neutral

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
    centers = []
    for c in contours:
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        centers.append(M["m10"] / M["m00"])
    if len(centers) < 2:
        return 0.5

    width = play_area_bgra.shape[1]
    dist = abs(centers[0] - centers[1]) / width
    return float(np.clip(dist, 0.0, 1.0))
