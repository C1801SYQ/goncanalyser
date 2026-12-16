import numpy as np

from core.pipeline import Result
from core.settings import Settings
from features.color import PLOT_H, PLOT_W, SPACES, histograms, plot, run


def test_black_fills_bin_zero():
    black = np.zeros((32, 32, 3), np.uint8)
    counts = histograms(black, "RGB")
    assert counts.shape == (3, 256)
    assert counts[0, 0] == 32 * 32 and counts[0, 1:].sum() == 0, "all black is bin 0"


def test_grey_histogram_and_plots():
    grey = np.full((32, 32, 3), 128, np.uint8)
    assert histograms(grey, "RGB")[1, 128] == 32 * 32

    for space in SPACES:
        img = plot(histograms(grey, space), space)
        assert img.shape == (PLOT_H, PLOT_W, 3) and img.dtype == np.uint8, space
        assert img.any(), f"{space} drew nothing"


def test_uniform_colour_metrics():
    grey = np.full((32, 32, 3), 128, np.uint8)
    out = Result()
    run(grey, Settings(hist_space="RGB"), out)
    assert out.metrics["R_mean"] == 128.0, out.metrics
    assert out.metrics["R_sd"] == 0.0, out.metrics
    assert len(out.rows["histogram"]) == 256
    assert out.canvases["Histogram"].shape == (PLOT_H, PLOT_W, 3)
