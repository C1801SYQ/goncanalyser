import csv
import json
from dataclasses import asdict

import cv2
import numpy as np
import pytest

from core.settings import Settings
from features.report import FORMATS, write


@pytest.fixture
def source(tmp_path):
    rng = np.random.default_rng(0)
    root, dest = tmp_path / "in", tmp_path / "out"
    root.mkdir()
    for i in range(3):
        img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
        cv2.rectangle(img, (10, 10), (40, 40), (255, 255, 255), -1)
        cv2.imwrite(str(root / f"{i}.png"), img)

    s = Settings(threshold_kind="Otsu", contours_on=True, detector="ORB", view="Edges")
    return root, dest, s


@pytest.fixture
def report(source):
    root, dest, s = source
    steps = write(str(root), s, str(dest), FORMATS)
    seen, summary = [], None
    while summary is None:
        try:
            seen.append(next(steps))
        except StopIteration as finished:
            summary = finished.value
    return root, dest, s, seen, summary


def test_progress(report):
    _, _, _, seen, summary = report
    assert seen == [(1, 3), (2, 3), (3, 3)], seen
    assert summary["frames"] == 3 and "settings.json" in summary["written"], summary


def test_settings_json(report):
    root, dest, s, _, _ = report
    saved = json.loads((dest / "settings.json").read_text())
    assert saved["frames"] == 3 and saved["source"] == str(root), saved
    assert saved["settings"] == asdict(s), saved["settings"]
    assert "metrics" not in saved, saved


def test_metrics_csv(report):
    _, dest, _, _, _ = report
    with (dest / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 and rows[0]["frame"] == "0"
    assert "contours" in rows[0], rows[0]


def test_keypoint_csv(report):
    _, dest, _, _, _ = report
    with (dest / "keypoints.csv").open(newline="") as stream:
        keypoints = list(csv.DictReader(stream))
    assert keypoints and set(keypoints[0]) >= {"frame", "x", "y", "response"}
    assert {r["frame"] for r in keypoints} == {"0", "1", "2"}


def test_overlay_files(report):
    _, dest, _, _, _ = report
    overlays = sorted((dest / "overlays").glob("*.png"))
    assert len(overlays) == 3, overlays
    assert cv2.imread(str(overlays[0])).shape == (64, 64, 3)


def test_motion_exports_rows_and_crops(tmp_path):
    clip = tmp_path / "clip"
    clip.mkdir()
    for i in range(3):
        img = np.zeros((64, 64, 3), np.uint8)
        cv2.rectangle(img, (5 + i * 10, 20), (25 + i * 10, 40), (255, 255, 255), -1)
        cv2.imwrite(str(clip / f"{i}.png"), img)

    moving = tmp_path / "moving"
    list(
        write(str(clip), Settings(motion_algo="Frame difference"), str(moving), ("csv", "objects"))
    )
    rows = list(csv.DictReader((moving / "motion.csv").open()))
    assert rows and set(rows[0]) >= {"frame", "x", "y", "w", "h", "area", "speed"}
    # Frame 0 has nothing to difference against; the ones after it do.
    assert {r["frame"] for r in rows} <= {"1", "2"} and rows[0]["frame"] != "0"
    assert list((moving / "objects").glob("*.png")), "no object crops written"


def test_settings_only_skips_analysis(source, tmp_path):
    root, _, s = source
    only = tmp_path / "settings-only"
    steps = write(str(root), s, str(only), ("settings",))
    assert list(steps) == [], "settings-only re-analysed the source"
    assert (only / "settings.json").exists()
    assert not (only / "metrics.csv").exists() and not (only / "overlays").exists()
    # …and it still knows how long the source is, without having read it.
    assert json.loads((only / "settings.json").read_text())["frames"] == 3
