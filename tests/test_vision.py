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
