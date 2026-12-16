"""One interface over the three things you can load: a video, a folder, an image.

A single image is a folder of one, and a folder is a video you cannot scrub
smoothly — so this is one class with two backends rather than three classes. The
window, the worker and the report exporter all just ask for frame *n*.

The sequential fast path matters and is the reason `read` tracks its own
position: `CAP_PROP_POS_FRAMES` forces a keyframe hunt and re-decode, so setting
it once per frame during playback is many times slower than reading ahead.
"""

from pathlib import Path

import cv2
import numpy as np

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".ppm", ".pgm"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg"}

IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;All files (*)"
VIDEO_FILTER = "Video (*.mp4 *.mov *.avi *.mkv *.m4v *.webm);;All files (*)"
ANY_FILTER = (
    "Image or video ("
    + " ".join(f"*{e}" for e in sorted(IMAGE_EXT | VIDEO_EXT))
    + ");;All files (*)"
)


class SourceError(Exception):
    """The path is not something we can read frames out of."""


class FrameSource:
    """Frames by index, from a video file or a list of images."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.frames: list[Path] = []
        self.capture: cv2.VideoCapture | None = None
        self._next = 0  # the frame index the capture is positioned at

        if self.path.is_dir():
            self.frames = sorted(
                p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_EXT
            )
            if not self.frames:
                raise SourceError(f"no images in {self.path}")
        elif self.path.suffix.lower() in IMAGE_EXT:
            self.frames = [self.path]
        else:
            self.capture = cv2.VideoCapture(str(self.path))
            if not self.capture.isOpened():
                raise SourceError(f"cannot open {self.path}")

    @property
    def is_video(self) -> bool:
        return self.capture is not None

    @property
    def count(self) -> int:
        if self.capture is None:
            return len(self.frames)
        # Some containers report 0 or a wild number. Treat anything non-positive
        # as unknown and let the read loop discover the end by failing.
        return max(0, int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT)))

    @property
    def fps(self) -> float:
        """0 for stills, which is how the worker knows not to advance on its own."""
        if self.capture is None:
            return 0.0
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        return fps if fps and fps > 1 else 0.0

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) in pixels, or (0, 0) if that cannot be established.

        Asked for directly rather than inferred from a painted frame, because the
        Histogram view paints a 512x256 plot instead of the frame and would give
        the wrong answer. Video reports its own dimensions without decoding
        anything; a folder has to read its first image.
        """
        if self.capture is not None:
            w = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return (max(0, w), max(0, h))
        first = self.read(0)
        return (0, 0) if first is None else (first.shape[1], first.shape[0])

    def name(self, index: int) -> str:
        """A label for this frame — the file name for stills, the number for video."""
        if self.capture is None:
            return self.frames[index].name if 0 <= index < len(self.frames) else str(index)
        return f"{self.path.name}:{index}"

    def read(self, index: int) -> np.ndarray | None:
        """Frame `index` as BGR, or None past the end."""
        if self.capture is None:
            if not 0 <= index < len(self.frames):
                return None
            # imread returns None on an unreadable or non-image file rather than
            # raising, so a stray .png that is really a text file just gets skipped.
            return cv2.imread(str(self.frames[index]), cv2.IMREAD_COLOR)

        if index != self._next:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, index))
        ok, frame = self.capture.read()
        if not ok:
            return None
        self._next = index + 1
        return frame

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
