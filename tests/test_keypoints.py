from dataclasses import replace

import cv2
import numpy as np
import pytest

from core.pipeline import Result
from core.settings import Settings
from features.keypoints import DETECTORS, detect, run


@pytest.fixture
def checkerboard():
    board = np.zeros((240, 240), np.uint8)
    for y in range(0, 240, 40):
        for x in range(0, 240, 40):
            if (x // 40 + y // 40) % 2:
                board[y : y + 40, x : x + 40] = 255
    frame = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
    base = Settings(kp_sensitivity=0.8)
    return board, frame, base


@pytest.mark.parametrize("name", DETECTORS[1:])
def test_detect_and_describe(checkerboard, name):
    board, _, base = checkerboard
    s = replace(base, detector=name)
    found, described = detect(board, s)
    assert found, f"{name} found nothing on a checkerboard"
    assert described is not None and len(described) == len(found), name


@pytest.mark.parametrize("name", DETECTORS[1:])
def test_report_and_draw(checkerboard, name):
    board, frame, base = checkerboard
    s = replace(base, detector=name)
    found, _ = detect(board, s)
    out = Result(canvases={"Source": frame})
    run(frame, s, out)
    assert out.metrics["keypoints"] == len(found), name
    assert len(out.rows["keypoints"]) == len(found), name
    # The overlay must not resize or retype the canvas it is handed.
    canvas = frame.copy()
    for op in out.ops:
        op(canvas)
    assert canvas.shape == frame.shape and canvas.dtype == np.uint8, name
    assert not (canvas == frame).all(), f"{name} drew nothing"


@pytest.mark.parametrize("name", DETECTORS[1:])
def test_limit_and_sensitivity(checkerboard, name):
    board, _, base = checkerboard
    s = replace(base, detector=name)
    # The cap is re-applied here, not left to the detector's own parameter.
    assert len(detect(board, replace(s, kp_max=5))[0]) <= 5, name

    # Turning sensitivity up must never find fewer keypoints.
    loose = len(detect(board, replace(s, kp_sensitivity=1.0, kp_max=10**6))[0])
    strict = len(detect(board, replace(s, kp_sensitivity=0.0, kp_max=10**6))[0])
    assert loose >= strict, f"{name} sensitivity runs backwards: {strict} -> {loose}"


def test_descriptor_lengths(checkerboard):
    board, _, base = checkerboard
    assert detect(board, replace(base, detector="SIFT"))[1].shape[1] == 128
    assert detect(board, replace(base, detector="ORB"))[1].shape[1] == 32


def test_disabled_detector_emits_nothing(checkerboard):
    _, frame, _ = checkerboard
    out = Result(canvases={"Source": frame})
    run(frame, Settings(), out)
    assert not out.metrics and not out.ops
