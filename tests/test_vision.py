import numpy as np
from vision.vision import health_fraction


def test_health_fraction_ignores_stray_noise_pixel_on_far_edge():
    # 10x100 BGRA crop: left 50 cols green (BGR 0,255,0), plus 1 stray green pixel at col 99
    crop = np.zeros((10, 100, 4), dtype=np.uint8)
    crop[:, :50, 1] = 255
    crop[0, 99, 1] = 255
    frac = health_fraction(crop, anchor="left")
    assert 0.48 <= frac <= 0.52


def test_health_fraction_supports_right_anchored_p2_bar():
    crop = np.zeros((10, 100, 4), dtype=np.uint8)
    crop[:, 70:, 1] = 255  # 30% remaining on right side
    frac = health_fraction(crop, anchor="right")
    assert 0.28 <= frac <= 0.32


def test_health_fraction_empty_bar_returns_zero():
    crop = np.zeros((10, 100, 4), dtype=np.uint8)
    crop[:, 99, 1] = 255  # stray green column on far edge of empty P1 bar
    assert health_fraction(crop, anchor="left") == 0.0


def test_health_fraction_detects_yellow_and_red_rage_health_and_gap_boundary():
    # Red Rage bar (BGR: 0, 0, 220) across left 20 cols with a 2-col UI gap at cols 10-11
    crop = np.zeros((10, 100, 4), dtype=np.uint8)
    crop[:, :20, 2] = 220
    crop[:, 10:12, :] = 0  # 2-col gap bridged
    crop[:, 25:30, 2] = 220  # separated by 5-col gap -> ignored
    frac = health_fraction(crop, anchor="left")
    assert 0.18 <= frac <= 0.22

    # Yellow active health (BGR: 0, 220, 220) across right 40 cols
    ycrop = np.zeros((10, 100, 4), dtype=np.uint8)
    ycrop[:, 60:, 1] = 220
    ycrop[:, 60:, 2] = 220
    assert 0.38 <= health_fraction(ycrop, anchor="right") <= 0.42


def test_health_tracker_reports_negative_delta_on_damage():
    from vision.vision import HealthTracker

    tracker = HealthTracker(smoothing=0.5)
    val0, d0 = tracker.update(1.0)
    assert val0 == 1.0 and d0 == 0.0
    val1, d1 = tracker.update(0.6)
    assert val1 < 1.0 and d1 < 0.0
