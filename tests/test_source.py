import cv2
import numpy as np
import pytest

from core.source import FrameSource, SourceError


@pytest.fixture
def images(tmp_path):
    rng = np.random.default_rng(0)
    images = [rng.integers(0, 255, (32, 48, 3), dtype=np.uint8) for _ in range(5)]
    for i, img in enumerate(images):
        cv2.imwrite(str(tmp_path / f"f{i:02d}.png"), img)
    return images


def test_folder_supports_random_access(tmp_path, images):
    folder = FrameSource(str(tmp_path))
    assert folder.count == 5 and not folder.is_video and folder.fps == 0.0
    assert folder.size == (48, 32), folder.size
    assert folder.read(0).shape == (32, 48, 3)
    assert folder.read(4) is not None and folder.read(5) is None
    assert folder.name(0) == "f00.png"
    # Random access must not depend on what was read before it.
    assert (folder.read(2) == folder.read(2)).all()


def test_single_image_has_one_frame(tmp_path, images):
    single = FrameSource(str(tmp_path / "f01.png"))
    assert single.count == 1 and single.read(0) is not None and single.read(1) is None


def test_video_can_seek_backwards(tmp_path, images):
    video_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (48, 32))
    for img in images:
        writer.write(img)
    writer.release()

    clip = FrameSource(str(video_path))
    assert clip.is_video and clip.fps == 10.0, clip.fps
    assert clip.count == 5, clip.count
    # Reported by the container, so asking must not disturb the read position.
    assert clip.size == (48, 32), clip.size
    assert clip.read(0).shape == (32, 48, 3)
    # Sequential reads take the fast path; the seek back must still work.
    assert clip.read(1) is not None and clip.read(2) is not None
    assert clip.read(0) is not None, "seeking backwards failed"
    clip.release()


def test_missing_file_and_empty_folder_raise(tmp_path):
    (tmp_path / "empty").mkdir()
    for path in (tmp_path / "nope.mp4", tmp_path / "empty"):
        with pytest.raises(SourceError):
            FrameSource(str(path))
