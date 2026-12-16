"""The per-frame chain. Pure OpenCV — no Qt, no threads, no widgets.

Keeping this Qt-free is deliberate: every function here can be exercised from a
plain script or a test without spinning up a QApplication, and the GUI layer
stays a thin shell that only moves values around.

One frame runs through it once, and that single run feeds the viewer, the status
bar and the report export. Nothing is computed twice and nothing gets a second
code path.

    adjust -> structure -> keypoints -> texture -> colour

Each feature contributes to three collectors on a `Result`:

* **canvases** — whole-frame images it can offer as *the* view ("Edges", "HOG"…).
* **ops** — callables that paint geometry (keypoints, contours, lines) onto
  whichever canvas the user picked, so overlays compose with any view.
* **metrics** — plain numbers, which are what the status bar shows and the report
  summarises per frame.
* **rows** — per-object detail (one dict per contour, keypoint, blob). Kept apart
  from `metrics` because these are what the CSV export writes, and a status bar
  cannot show four hundred contours.

Splitting canvases from ops is what makes "Canny view with SIFT keypoints drawn
on top" work without either feature knowing the other exists.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from features import adjust, color, keypoints, motion, structure, texture

from .settings import Settings

ROI_COLOR = (0, 255, 255)  # the outline drawn around an active region


@dataclass
class Result:
    """The three collectors every feature writes into."""

    canvases: dict[str, np.ndarray] = field(default_factory=dict)
    ops: list = field(default_factory=list)  # each is (canvas) -> None
    metrics: dict = field(default_factory=dict)
    rows: dict[str, list[dict]] = field(default_factory=dict)
    roi: tuple[int, int, int, int] | None = None  # (x, y, w, h) in frame pixels


# Fixed order. Adjust runs first and separately — it produces the frame the rest
# read. Motion is next so its overlay ends up *under* the detectors' — a heatmap
# painted last would bury every box drawn before it. Colour is last only because
# it is the one feature that reads the frame and draws nothing on it.
FEATURES = (motion, structure, keypoints, texture, color)


# Row keys that hold a coordinate, so a region's results can be reported in frame
# space. Everything else a feature emits — `bin`, `code`, `area`, `response` —
# is not a position and must be left alone.
X_KEYS = ("x", "x1", "x2")
Y_KEYS = ("y", "y1", "y2")


def analyse(bgr: np.ndarray, s: Settings, state=None) -> Result:
    """Run every enabled feature over one frame. No compositing, no drawing.

    `state` is a `motion.MotionState` belonging to whoever is driving the frames —
    the one thing in the chain that cannot be recomputed from this frame alone.
    Every feature takes it and only `motion` reads it, which keeps this loop a
    single line and keeps the special case out of the middle of it. `None` means
    "one frame, on its own", which is what every still-image caller means.
    """
    out = Result()
    frame = adjust.run(bgr, s, out)
    for module in FEATURES:
        module.run(frame, s, out, state)

    if out.roi is not None:
        # The features measured a cropped frame, so every coordinate they
        # produced is region-relative. Exports would be silently wrong otherwise
        # — a keypoint at (5, 5) of the region is not at (5, 5) of the frame, and
        # nothing in the CSV would say so. Done after the ops are built, so the
        # overlays, which draw on the region, are unaffected.
        x, y, _, _ = out.roi
        for rows in out.rows.values():
            for row in rows:
                for key in X_KEYS:
                    if key in row:
                        row[key] += x
                for key in Y_KEYS:
                    if key in row:
                        row[key] += y
    return out


def composite(out: Result, s: Settings) -> np.ndarray:
    """The chosen canvas with every overlay painted on it.

    Separate from `analyse` because the worker and the report exporter both need
    the metrics *and* the picture, and running the chain twice to get both would
    double the cost of the one expensive thing in the app.
    """
    # Fall back rather than fail: holding a view whose feature was just switched
    # off is normal, and blanking the viewer for it is worse than showing source.
    canvas = out.canvases.get(s.view, out.canvases["Source"]).copy()
    for op in out.ops:
        op(canvas)

    if out.roi is None:
        return canvas
    x, y, w, h = out.roi
    # The Histogram plot is 512x256 whatever the region is, so it is shown as
    # itself rather than squeezed into a rectangle it does not fit.
    if canvas.shape[:2] != (h, w):
        return canvas
    # Compositing the region first and pasting after is what avoids translating
    # every overlay: the ops already drew at region coordinates, and this moves
    # all of them at once.
    frame = out.canvases["Full"].copy()
    frame[y : y + h, x : x + w] = canvas
    cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), ROI_COLOR, 1)
    return frame


def process(bgr: np.ndarray, s: Settings) -> tuple[np.ndarray, dict]:
    """Run the chain and composite. Returns (frame to display, metrics)."""
    out = analyse(bgr, s)
    return composite(out, s), out.metrics


def summarise(metrics: dict) -> str:
    """One status-bar line. Empty when nothing is switched on."""
    return "  ".join(f"{k}={v}" for k, v in metrics.items())
