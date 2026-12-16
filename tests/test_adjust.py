from dataclasses import replace

import numpy as np
import pytest

from core.settings import Settings
from features.adjust import (
    COLOR_SPACES,
    MIN_ROI,
    THRESHOLDS,
    apply,
    crop,
    odd_kernel,
    roi_rect,
)


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)
    return frame


def test_identity(frame):
    base = Settings()
    assert (apply(frame, base) == frame).all(), "defaults must be a passthrough"


def test_blur(frame):
    base = Settings()
    assert (apply(frame, replace(base, blur_kind="Gaussian", blur=1)) == frame).all()
    for kind in ("Gaussian", "Median"):
        smoothed = apply(frame, replace(base, blur_kind=kind, blur=5))
        assert smoothed.shape == frame.shape and not (smoothed == frame).all(), kind


def test_colour_spaces_keep_three_channels(frame):
    base = Settings()
    for name in COLOR_SPACES:
        out = apply(frame, replace(base, color_space=name))
        assert out.ndim == 3 and out.shape[2] == 3, f"{name} must stay displayable"


def test_thresholds_are_binary(frame):
    base = Settings()
    for kind in THRESHOLDS[1:]:
        out = apply(frame, replace(base, threshold_kind=kind))
        assert out.shape == frame.shape, kind
        assert set(np.unique(out)) <= {0, 255}, f"{kind} must be binary"


def test_tone_controls_keep_shape(frame):
    base = Settings()
    tuned = replace(base, brightness=20, contrast=1.5, saturation=1.2, gamma=0.8)
    assert apply(frame, tuned).shape == frame.shape


def test_crop_matches_rectangle(frame):
    base = Settings()
    assert roi_rect(frame.shape, base) is None, "off means off"
    # frame is 64 tall, 96 wide
    roi = replace(base, roi_on=True, roi_x=10, roi_y=8, roi_w=40, roi_h=30)
    assert roi_rect(frame.shape, roi) == (10, 8, 40, 30)
    out = apply(frame, roi)
    assert out.shape == (30, 40, 3), out.shape
    assert (out == frame[8:38, 10:50]).all(), "the crop is not the rectangle asked for"


def test_zero_extent_reaches_edge(frame):
    base = Settings()
    roi = replace(base, roi_on=True, roi_x=10, roi_y=8, roi_w=40, roi_h=30)
    assert roi_rect(frame.shape, replace(roi, roi_x=0, roi_y=0, roi_w=0, roi_h=0)) == (
        0,
        0,
        96,
        64,
    )
    assert (apply(frame, replace(roi, roi_x=0, roi_y=0, roi_w=0, roi_h=0)) == frame).all()


def test_crop_owns_pixels(frame):
    base = Settings()
    roi = replace(base, roi_on=True, roi_x=10, roi_y=8, roi_w=40, roi_h=30)
    crop(frame, roi)[:] = 0
    assert frame.any(), "crop returned a view into the caller's frame"


def test_roi_fits_small_frames(frame):
    base = Settings()
    roi = replace(base, roi_on=True, roi_x=10, roi_y=8, roi_w=40, roi_h=30)
    assert roi_rect(frame.shape, replace(roi, roi_w=9000, roi_h=9000)) == (0, 0, 96, 64)
    assert roi_rect(frame.shape, replace(roi, roi_x=95, roi_y=63, roi_w=1, roi_h=1)) == (
        96 - MIN_ROI,
        64 - MIN_ROI,
        MIN_ROI,
        MIN_ROI,
    )
    tiny = np.zeros((8, 8, 3), np.uint8)  # frame smaller than MIN_ROI
    assert roi_rect(tiny.shape, roi) == (0, 0, 8, 8)


def test_kernel_is_positive_and_odd():
    assert odd_kernel(0) == 1 and odd_kernel(4) == 5 and odd_kernel(-3) == 1
