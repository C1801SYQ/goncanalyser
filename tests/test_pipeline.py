from dataclasses import replace

import cv2
import numpy as np
import pytest

from core.pipeline import analyse, process, summarise
from core.settings import VIEWS, Settings


@pytest.fixture
def region():
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    cv2.rectangle(frame, (60, 40), (100, 80), (255, 255, 255), -1)
    rect = (40, 20, 80, 70)  # x, y, w, h — contains the white square
    x, y, w, h = rect

    # Otsu and a blur are exactly the two operators that leak: Otsu takes its
    # level from whatever histogram it is handed, and a blur reads neighbours
    # across the border. Anything analysed on the full frame and cropped after
    # would fail this.
    roi_on = Settings(
        roi_on=True,
        roi_x=x,
        roi_y=y,
        roi_w=w,
        roi_h=h,
        threshold_kind="Otsu",
        blur_kind="Gaussian",
        blur=5,
        edge_kind="Canny",
        contours_on=True,
        detector="ORB",
        corner_kind="Harris",
    )
    return frame, roi_on


def test_roi_excludes_surrounding_pixels(region):
    frame, roi_on = region
    x, y, w, h = roi_on.roi_x, roi_on.roi_y, roi_on.roi_w, roi_on.roi_h
    scribbled = np.zeros_like(frame)  # obliterate everything…
    scribbled[y : y + h, x : x + w] = frame[y : y + h, x : x + w]  # …but the region
    assert analyse(frame, roi_on).metrics == analyse(scribbled, roi_on).metrics, (
        "pixels outside the region changed the numbers"
    )

    # The negative, or the assert above would also pass for a chain that ignores
    # its input entirely.
    roi_off = replace(roi_on, roi_on=False)
    assert analyse(frame, roi_off).metrics != analyse(scribbled, roi_off).metrics


def test_full_frame_roi_matches_disabled_roi(region):
    frame, roi_on = region
    roi_off = replace(roi_on, roi_on=False)
    whole = replace(roi_on, roi_x=0, roi_y=0, roi_w=0, roi_h=0)
    assert analyse(frame, whole).metrics == analyse(frame, roi_off).metrics
    assert analyse(frame, whole).rows == analyse(frame, roi_off).rows


def test_composite_preserves_surround(region):
    frame, roi_on = region
    y = roi_on.roi_y
    out, _ = process(frame, roi_on)
    assert out.shape == frame.shape, out.shape
    # Outside the rectangle the raw frame shows through untouched, apart from the
    # one-pixel outline drawn on its border.
    assert (out[: y - 1, :] == frame[: y - 1, :]).all(), "the surround was processed"


def test_roi_keypoints_use_frame_coordinates(region):
    frame, roi_on = region
    x, y, w, h = roi_on.roi_x, roi_on.roi_y, roi_on.roi_w, roi_on.roi_h
    for row in analyse(frame, roi_on).rows["keypoints"]:
        assert x <= row["x"] < x + w and y <= row["y"] < y + h, row


def test_views_with_roi(region):
    frame, roi_on = region

    for view in VIEWS:
        got, _ = process(frame, replace(roi_on, view=view))
        assert got.ndim == 3 and got.shape[2] == 3, view
    assert process(frame, replace(roi_on, view="Histogram"))[0].shape[:2] == (256, 512)


def test_oversized_region_fits_frame(region):
    frame, roi_on = region

    huge = replace(roi_on, roi_x=5000, roi_y=5000, roi_w=9000, roi_h=9000)
    assert process(frame, huge)[0].shape == frame.shape
    assert analyse(frame, huge).roi == (0, 0, 160, 120)


def test_tiny_region_fits_bottom_right(region):
    frame, roi_on = region

    speck = replace(roi_on, roi_x=158, roi_y=118, roi_w=1, roi_h=1)
    rx, ry, rw, rh = analyse(frame, speck).roi
    assert (rw, rh) == (16, 16) and rx + rw <= 160 and ry + rh <= 120, (rx, ry, rw, rh)
    assert process(frame, speck)[0].shape == frame.shape


@pytest.fixture
def scene():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)
    cv2.rectangle(frame, (20, 20), (60, 50), (255, 255, 255), -1)  # something to find
    return frame


def test_defaults_preserve_pixels_and_measure_colour(scene):
    frame = scene
    base = Settings()
    out, metrics = process(frame, base)
    assert (out == frame).all(), "identity settings must not touch the pixels"
    assert not analyse(frame, base).ops, "nothing switched on must draw nothing"
    # Colour statistics are the exception to "off by default" — they are always
    # measured, because three calcHist calls are cheaper than the checkbox.
    assert set(metrics) == {f"{c}_{k}" for c in "BGR" for k in ("mean", "sd")}, metrics


def test_views_without_features(scene):
    frame = scene
    base = Settings()
    for view in VIEWS:
        out, _ = process(frame, replace(base, view=view))
        assert out.ndim == 3 and out.shape[2] == 3, f"{view} is not displayable"


def test_overlays_compose_with_every_view(scene):
    frame = scene
    base = Settings()
    everything = replace(
        base,
        view="Edges",
        edge_kind="Canny",
        hough_kind="Lines",
        corner_kind="Harris",
        contours_on=True,
        blobs_on=True,
        detector="ORB",
        hog_on=True,
        lbp_on=True,
    )
    out, metrics = process(frame, everything)
    assert out.shape == frame.shape, "an overlay resized the frame"
    assert metrics, "everything on must measure something"
    assert summarise(metrics)

    # Overlays compose with any canvas, which is the whole point of splitting
    # `ops` from `canvases`.
    for view in VIEWS:
        assert process(frame, replace(everything, view=view))[0].ndim == 3, view
