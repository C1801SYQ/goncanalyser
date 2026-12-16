from dataclasses import replace

import cv2
import numpy as np
import pytest

from core.pipeline import Result
from core.settings import Settings
from features.texture import LBP_METHODS, hog_of, lbp_of, run


@pytest.fixture
def samples():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (64, 64), dtype=np.uint8)
    flat = np.full((64, 64), 128, np.uint8)
    base = Settings(hog_on=True, lbp_on=True)

    def measure(img, s=base):
        out = Result()
        run(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), s, out)
        return out

    return noise, flat, base, measure


def test_hog_geometry(samples):
    noise, _, base, _ = samples
    vector, image = hog_of(noise, base)
    cells = 64 // base.hog_cell
    blocks = cells - base.hog_block + 1
    expected = blocks * blocks * base.hog_block**2 * base.hog_orientations
    assert vector.size == expected, f"{vector.size} != {expected}"
    assert image.shape == noise.shape and image.dtype == np.uint8


def test_lbp_code_range(samples):
    noise, _, base, _ = samples
    codes = lbp_of(noise, base)
    assert codes.min() >= 0 and codes.max() <= base.lbp_points + 1, (codes.min(), codes.max())


def test_lbp_on_flat_image(samples):
    _, flat, base, measure = samples
    for method in LBP_METHODS:
        s = replace(base, lbp_method=method)
        assert lbp_of(flat, s).shape == flat.shape, method
        assert np.isfinite(lbp_of(flat, s)).all(), method
        assert measure(flat, s).metrics["lbp_bins"] >= 1, method


def test_noise_has_more_entropy(samples):
    noise, flat, _, measure = samples
    busy, plain = measure(noise), measure(flat)
    assert busy.metrics["lbp_entropy"] > plain.metrics["lbp_entropy"], "noise must be busier"
    assert busy.canvases["HOG"].shape[:2] == noise.shape
    assert busy.canvases["LBP"].shape[:2] == noise.shape
    assert len(busy.rows["lbp"]) == busy.metrics["lbp_bins"]


def test_disabled_features(samples):
    noise, _, _, measure = samples
    off = measure(noise, Settings())
    assert not off.metrics and not off.canvases
