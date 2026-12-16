"""Pull frames out of a ROS2 bag as PNG/JPG, for the same annotation/tuning
workflow every other `dataset` tool feeds.

The bags this reads are bare `.db3` SQLite files with no `metadata.yaml`
alongside them — `AnyReader` still works: a rosbag2 `.db3`'s `topics` table
carries topic names and types on its own, `metadata.yaml` is only ever a
convenience summary of what is already in there. `default_typestore` is a
fallback for bags that also lack embedded message definitions (older
recordings); it is never used when the bag carries its own.
"""

from pathlib import Path

import cv2
from rosbags.highlevel import AnyReader
from rosbags.image import ImageError, message_to_cvimage
from rosbags.typesys import Stores, get_typestore

IMAGE_MSGTYPES = {"sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"}


def _reader(bag_path: str) -> AnyReader:
    return AnyReader([Path(bag_path)], default_typestore=get_typestore(Stores.LATEST))


def image_topics(bag_path: str) -> list[str]:
    """Topic names on the bag whose type this tool can turn into a picture."""
    with _reader(bag_path) as reader:
        return [c.topic for c in reader.connections if c.msgtype in IMAGE_MSGTYPES]


def extract(bag_path: str, topic: str, out_dir: str, fmt: str = "png"):
    """Generator yielding (done, total, label); dumps every frame on `topic`.

    Numbered by position in the topic, not by a separate write-count, so a
    frame that fails to decode leaves a gap rather than shifting every frame
    after it — the number in a filename stays the frame's place in the bag.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with _reader(bag_path) as reader:
        connections = [c for c in reader.connections if c.topic == topic]
        if not connections:
            raise ValueError(f"no topic {topic!r} in this bag")
        total = sum(c.msgcount for c in connections)

        written = []
        for index, (connection, _timestamp, rawdata) in enumerate(
            reader.messages(connections=connections)
        ):
            msg = reader.deserialize(rawdata, connection.msgtype)
            try:
                # Not forced to 'bgr8': a depth topic is mono16, and forcing
                # it to 8-bit BGR clips the far side of its range away (a real
                # RealSense Depth_0 topic came back max 56669 -> max 220).
                # Left alone, a colour topic still comes out as a normal BGR
                # array — only a non-colour encoding is affected.
                image = message_to_cvimage(msg)
            except ImageError:
                # An encoding rosbags doesn't know, or a frame whose declared
                # size doesn't match its data — one bad message is not a
                # reason to throw away the frames already written.
                yield index + 1, total, f"frame {index + 1}/{total}"
                continue
            # JPEG is 8-bit only; cv2 silently downcasts anything else to it
            # with just a stderr warning, which for a 16-bit depth frame is
            # the same precision loss forcing 'bgr8' above was avoiding. PNG
            # holds any depth cv2 can write, so it overrides the requested
            # format rather than quietly losing data to it.
            ext = fmt if image.dtype == "uint8" else "png"
            name = f"frame_{index:06d}.{ext}"
            cv2.imwrite(str(out / name), image)
            written.append(name)
            yield index + 1, total, f"frame {index + 1}/{total}"

    return {"dir": str(out), "topic": topic, "frames": len(written), "written": written}
