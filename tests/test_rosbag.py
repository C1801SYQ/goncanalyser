from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("rosbags.rosbag2")
pytest.importorskip("rosbags.image")
from rosbags.typesys import Stores, get_typestore

from dataset.rosbag import extract, image_topics


def _fixture(tmp_path: Path, count: int = 3, encoding: str = "bgr8", name: str = "fixture") -> str:
    """A tiny bag on disk: `count` solid frames on one topic, `encoding` each.
    Returns the bare `.db3` path, with `metadata.yaml` removed, to match the
    real on-disk situation this tool has to handle. `name` keeps two fixtures
    built under the same `tmp_path` from colliding on disk.
    """
    import shutil

    import numpy as np
    from rosbags.rosbag2 import Writer

    typestore = get_typestore(Stores.LATEST)
    Image = typestore.types["sensor_msgs/msg/Image"]
    Header = typestore.types["std_msgs/msg/Header"]
    Time = typestore.types["builtin_interfaces/msg/Time"]

    h, w = 4, 6
    channels, dtype = (1, "uint16") if encoding == "mono16" else (3, "uint8")
    step = w * channels * np.dtype(dtype).itemsize
    bagdir = tmp_path / f"{name}_bag"
    with Writer(bagdir, version=9) as writer:
        connection = writer.add_connection("/camera/image", Image.__msgtype__, typestore=typestore)
        for i in range(count):
            pixel = i * 10000 if encoding == "mono16" else i * 10
            data = np.full(h * w * channels, pixel, dtype=dtype).view("uint8")
            frame = Image(
                header=Header(stamp=Time(sec=i, nanosec=0), frame_id="cam"),
                height=h,
                width=w,
                encoding=encoding,
                is_bigendian=0,
                step=step,
                data=data,
            )
            writer.write(connection, i, typestore.serialize_cdr(frame, Image.__msgtype__))

    db3 = next(bagdir.glob("*.db3"))
    bare = tmp_path / f"{name}.db3"
    shutil.copy(db3, bare)
    return str(bare)


@pytest.fixture
def bag(tmp_path):
    return _fixture(tmp_path, count=3)


def test_topics_without_metadata(bag):
    assert not (Path(bag).parent / "metadata.yaml").exists(), "fixture leaked metadata.yaml"

    assert image_topics(bag) == ["/camera/image"], image_topics(bag)


def test_colour_frames_are_extracted_in_order(bag, tmp_path):
    dest = tmp_path / "out"
    steps = extract(bag, "/camera/image", str(dest), fmt="png")
    seen, result = [], None
    while result is None:
        try:
            seen.append(next(steps))
        except StopIteration as finished:
            result = finished.value
    assert seen[0][:2] == (1, 3) and seen[-1][:2] == (3, 3), (seen[0], seen[-1])
    assert result["frames"] == 3 and len(result["written"]) == 3, result

    for i, name in enumerate(sorted(dest.iterdir())):
        assert name.name == f"frame_{i:06d}.png", name.name
        pixel = cv2.imread(str(name))[0, 0]
        assert (pixel == i * 10).all(), (name, pixel)


def test_unknown_topic_raises(bag, tmp_path):
    with pytest.raises(ValueError, match="no topic"):
        list(extract(bag, "/no/such/topic", str(tmp_path / "out")))


def test_depth_preserves_16_bit_pixels_even_when_jpeg_requested(tmp_path):
    depth_bag = _fixture(tmp_path, count=2, encoding="mono16", name="depth")
    depth_dest = tmp_path / "depth"
    last_tick = list(extract(depth_bag, "/camera/image", str(depth_dest), fmt="jpg"))[-1]
    assert last_tick[:2] == (2, 2), last_tick
    names = sorted(p.name for p in depth_dest.iterdir())
    assert names == ["frame_000000.png", "frame_000001.png"], names
    second = cv2.imread(str(depth_dest / "frame_000001.png"), cv2.IMREAD_UNCHANGED)
    assert second.dtype == np.uint16 and second[0, 0] == 10000, (second.dtype, second[0, 0])
