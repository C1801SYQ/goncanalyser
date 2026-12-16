from itertools import groupby

import numpy as np
import pytest

from dataset.coco import Coco, _rle, _uncompress, fixture, load, plan, read


def _compress(counts: list[int]) -> str:
    """The encoder, so the decoder can be checked by round-trip.

    Test scaffolding, and deliberately not part of the module: nothing here
    writes annotation files. A hand-typed compressed string would be a
    fixture nobody could verify by reading it.
    """
    out = []
    for i, value in enumerate(counts):
        x = int(value) - (int(counts[i - 2]) if i > 2 else 0)
        more = True
        while more:
            c = x & 0x1F
            x >>= 5  # arithmetic in Python as in C, which is what sign needs
            more = x != -1 if c & 0x10 else x != 0
            out.append(chr((c | 0x20 if more else c) + 48))
    return "".join(out)


@pytest.fixture
def coco():
    coco = Coco({"images": [], "annotations": [], "categories": []})
    return coco


@pytest.fixture
def rectangle():
    # A rectangle that is not symmetric under transpose, encoded the way COCO
    # does it — column-major, runs alternating from zero — and decoded back.
    height, width = 60, 80
    truth = np.zeros((height, width), np.uint8)
    truth[10:20, 5:15] = 1
    flat = truth.T.ravel()  # column-major, which is the whole point
    counts = [len(list(g)) for _, g in groupby(flat)]
    if flat[0]:
        counts.insert(0, 0)  # the first run is always background
    return height, width, truth, counts


def test_column_major_runs(rectangle):
    height, width, truth, counts = rectangle
    assert sum(counts) == height * width
    got = _rle(counts, [height, width])
    assert got.shape == (height, width), got.shape
    assert (got == truth).all(), "RLE came back transposed or shifted"


def test_crowd_annotation(rectangle, coco):
    height, width, truth, counts = rectangle
    crowd = {"segmentation": {"counts": counts, "size": [height, width]}, "iscrowd": 1}
    assert (coco.instance(crowd, height, width) == truth * 255).all()


def test_compressed_runs(rectangle, coco):
    height, width, truth, counts = rectangle
    # Compressed RLE, which is what most exports actually write. Round-tripped
    # through the real encoding rather than a handmade string: the deltas only
    # start at the fourth run and only then go negative, so a short fixture would
    # never exercise the branch that sign-extends.
    packed = _compress(counts)
    assert isinstance(packed, str) and packed
    assert _uncompress(packed) == counts, "compressed RLE did not round-trip"
    dense = {"segmentation": {"counts": packed, "size": [height, width]}}
    assert (coco.instance(dense, height, width) == truth * 255).all()
    assert coco.skipped == 0, "a decodable annotation was counted as a failure"


def test_negative_deltas():
    wobbly = [0, 7, 3, 40, 2, 9, 1, 60, 5]
    assert _uncompress(_compress(wobbly)) == wobbly, "sign extension is wrong"


def test_invalid_segmentations_count_as_skipped(coco):
    assert coco.instance({"segmentation": {"counts": "\x00", "size": [1, 1]}}, 1, 1) is None
    assert coco.instance({"segmentation": {"nope": 1}}, 1, 1) is None
    assert coco.skipped == 2, coco.skipped


def test_polygon_and_degenerate_vertices(coco):
    height, width = 60, 80
    poly = coco.instance({"segmentation": [[5, 10, 15, 10, 15, 20, 5, 20]]}, height, width)
    assert poly[15, 10] == 255 and poly[5, 5] == 0, "polygon landed in the wrong place"
    assert coco.instance({"segmentation": [[1, 2, 3, 4]]}, height, width) is None
    assert coco.instance({"segmentation": []}, height, width) is None


@pytest.fixture
def dataset(tmp_path):
    ann_path, images_dir = fixture(tmp_path)
    data = load(ann_path)
    square = data.category_id("square")
    return data, images_dir, square


def test_class_filter(dataset):
    data, _, square = dataset
    assert len(data.images) == 4 and len(data.anns) == 4

    square = data.category_id("square")
    assert data.image_ids(square) == [0, 1, 2, 3]
    # A class nobody annotated has no images, and so is never sampled.
    assert data.image_ids(data.category_id("unused")) == []
    try:
        data.category_id("aardvark")
    except ValueError as exc:
        assert "square" in str(exc), "the error must list the valid names"
    else:
        raise AssertionError("an unknown class name must raise")


def test_reproducible_sample(dataset):
    data, _, square = dataset
    assert plan(data, 2, square) == plan(data, 2, square)
    assert len(plan(data, 2, square)) == 2 and len(plan(data, 99, square)) == 4


def test_binary_mask(dataset):
    data, images_dir, square = dataset
    name, bgr, mask = read(data, images_dir, 0, square)
    assert name == "0.png" and bgr.shape[:2] == mask.shape == (60, 80)
    assert set(np.unique(mask)) <= {0, 255}, "a GT mask must stay binary"
    # The square is where the annotation says, and the surround is empty.
    assert mask[22, 22] == 255 and mask[2, 2] == 0
    assert 0.05 < np.count_nonzero(mask) / mask.size < 0.2, "the fixture drifted"


def test_missing_image(dataset):
    data, images_dir, square = dataset
    data.images[0]["file_name"] = "gone.png"
    assert read(data, images_dir, 0, square) is None
