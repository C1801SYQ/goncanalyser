import json

import cv2
import numpy as np
import pytest

from dataset.coco import fixture

pytest.importorskip("matplotlib")
from dataset.stats import FIGURES, Pixels, analyse


def _drain(steps):
    """Run a generator out and hand back its return value."""
    while True:
        try:
            next(steps)
        except StopIteration as finished:
            return finished.value


@pytest.fixture(scope="module")
def analysis(tmp_path_factory):
    root = tmp_path_factory.mktemp("stats")
    ann_path, images_dir = fixture(root, count=4)
    dest = root / "out"

    steps = analyse(ann_path, images_dir, str(dest), n=4, category="square")
    seen, result = [], None
    while result is None:
        try:
            seen.append(next(steps))
        except StopIteration as finished:
            result = finished.value
    return dest, seen, result


def test_progress(analysis):
    _, seen, _ = analysis
    assert [(a, b) for a, b, _ in seen] == [(1, 4), (2, 4), (3, 4), (4, 4)], seen
    assert seen[-1][2] == "4 of 4 images measured", seen[-1]


def test_report_is_serialisable(analysis):
    _, _, result = analysis
    assert result["figures"] == [f"{n}.png" for n in FIGURES], result["figures"]
    assert json.dumps(result), "the result must be plain data — it crosses a signal"


def test_counts(analysis):
    _, _, result = analysis
    summary = result["summary"]
    assert summary["images_sampled"] == 4 and summary["images_measured"] == 4, summary
    assert summary["annotations"] == 4 and summary["undecodable"] == 0
    assert summary["masks_decoded"] == 4, summary


def test_foreground_contrast(analysis):
    _, _, result = analysis
    summary = result["summary"]
    assert summary["mask_mean"] > summary["background_mean"] * 3, summary
    assert summary["mean_ratio"] > 3, summary
    assert summary["background_sd"] > 0, "the background is noise, not flat"


def test_figures(analysis):
    dest, _, _ = analysis
    for name in FIGURES:
        img = cv2.imread(str(dest / f"{name}.png"))
        assert img is not None and img.shape[0] > 100, name
        assert img.std() > 5, f"{name}.png is blank"


def test_saved_summary(analysis):
    dest, _, result = analysis
    summary = result["summary"]
    assert json.loads((dest / "summary.json").read_text()) == summary


def test_sample_limits_only_pixel_measurements(tmp_path):
    root = tmp_path
    ann_path, images_dir = fixture(root, count=4)
    one = _drain(analyse(ann_path, images_dir, str(root / "one"), n=1, category="square"))
    assert one["summary"]["annotations"] == 4, one["summary"]
    assert one["summary"]["images_measured"] == 1, one["summary"]


def test_unknown_class_lists_available_names(tmp_path):
    root = tmp_path
    ann_path, images_dir = fixture(root, count=4)
    try:
        _drain(analyse(ann_path, images_dir, str(root / "no"), n=1, category="aardvark"))
    except ValueError as exc:
        assert "square" in str(exc), exc
    else:
        raise AssertionError("an unknown class must raise")


def test_full_frame_mask_has_no_background():
    pixels = Pixels()
    pixels.add(np.full((20, 30, 3), 200, np.uint8), np.full((20, 30), 255, np.uint8))
    assert pixels.images == 0, "a full-frame mask was measured against nothing"
