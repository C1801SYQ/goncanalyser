import csv
import json
from dataclasses import asdict

import numpy as np
import pytest

from core.settings import Settings
from dataset.coco import fixture, load, plan, read

pytest.importorskip("optuna")
from dataset.optimise import PINNED, SPACE, STEP, evaluate, score, search, seed_params


@pytest.fixture
def gt():
    gt = np.zeros((40, 60), np.uint8)
    gt[10:30, 15:45] = 255
    return gt


def test_perfect_empty_and_full_frame_scores(gt):
    assert score(gt, gt) == 1.5, score(gt, gt)  # IoU 1, recall 1, no spill
    assert score(np.zeros_like(gt), gt) == 0.0  # nothing found, nothing spilled
    everything = score(np.full_like(gt, 255), gt)
    assert everything < score(gt, gt), everything
    # Predicting the whole frame: IoU is the mask's share, recall is 1, and the
    # background penalty is the full gamma. Any other value means a wrong divisor.
    assert abs(everything - (np.count_nonzero(gt) / gt.size + 0.5 - 0.5)) < 1e-9, everything


def test_partial_recall_and_spill_penalty(gt):
    half = np.zeros_like(gt)
    half[10:20, 15:45] = 255
    assert abs(score(half, gt) - (0.5 + 0.5 * 0.5)) < 1e-9, score(half, gt)
    # …and γ is what stops "predict more" from always paying.
    assert score(half, gt) > score(np.full_like(gt, 255), gt)


def test_objective_weights(gt):
    half = np.zeros_like(gt)
    half[10:20, 15:45] = 255
    assert score(half, gt, (1.0, 0.0, 0.0)) == 0.5
    assert score(np.full_like(gt, 255), gt, (0.0, 0.0, 1.0)) == -1.0


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("study")
    ann_path, images_dir = fixture(root, count=3)
    dest = root / "out"

    # workers=1: the pool plumbing (pickling, submit/wait/tell, generator
    # teardown) still runs for real, but completion order stays the ask
    # order, so the study — and this check — stay reproducible. With more
    # than one worker, completions can settle out of ask order, which
    # changes what TPE samples next: real parallelism, at the cost of
    # `seed=0` only pinning the sampler's own draws, not wall-clock timing.
    steps = search(ann_path, images_dir, str(dest), trials=25, n=3, category="square", workers=1)
    seen, result = [], None
    while result is None:
        try:
            seen.append(next(steps))
        except StopIteration as finished:
            result = finished.value
    return ann_path, images_dir, dest, seen, result


def test_progress_tracks_best_iou(study):
    _, _, _, seen, _ = study
    assert seen[0][:2] == (1, 25) and seen[-1][:2] == (25, 25), (seen[0], seen[-1])
    # The label carries the best IoU so far, which is the only thing worth
    # watching during a search — and unlike f(θ), it may only ever improve:
    # a trade-off can trade IoU against recall or spill, never make the best
    # IoU seen so far worse.
    ious = [float(note.rsplit("IoU ", 1)[1]) for _, _, note in seen]
    assert ious == sorted(ious), "best IoU so far went backwards"


def test_search_beats_defaults(study):
    _, _, _, _, result = study
    assert result["front"], "no non-dominated trial survived the search"
    assert result["score"] > result["baseline"], result
    assert result["score"] > 1.0, f"25 trials found only {result['score']}"
    assert result["images"] == 3 and result["trials"] == 25


def test_best_settings_reproduce_score(study):
    ann_path, images_dir, _, _, result = study
    coco = load(ann_path)
    cat = coco.category_id("square")
    samples = [got for i in plan(coco, 3, cat) if (got := read(coco, images_dir, i, cat))]
    again = evaluate(samples, Settings(**result["best"]))
    # `score` is rounded to 4 decimals for display, so the tolerance is the
    # rounding step's own, not float noise.
    assert abs(again - result["score"]) < 5e-5, (again, result["score"])


def test_front_contains_reusable_settings(study):
    _, _, _, _, result = study
    for entry in result["front"]:
        assert set(entry) >= {"settings", "parts", "score", "oversegmented", "changed"}
        assert Settings(**entry["settings"]).contours_on
        assert not Settings(**entry["settings"]).roi_on


def test_saved_settings(study):
    _, _, dest, _, result = study
    saved = json.loads((dest / "best_settings.json").read_text())
    assert saved["settings"] == result["best"]
    assert Settings(**saved["settings"]).contours_on, "the mask maker was not saved on"
    assert not Settings(**saved["settings"]).roi_on, "a region would score a crop"


def test_front_json(study):
    _, _, dest, _, result = study
    reopened = json.loads((dest / "front.json").read_text())
    assert reopened["front"] == result["front"], "front.json does not match the live result"
    assert {"dir", "images", "baseline", "weights", "trials"} <= set(reopened)


def test_front_csv(study):
    _, _, dest, _, result = study
    with (dest / "front.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == min(10, len(result["front"])), len(rows)
    assert set(SPACE) <= set(rows[0]), "a searched knob is missing from the CSV header"
    assert float(rows[0]["score"]) == result["front"][0]["score"], rows[0]


def test_search_grid_round_trip(study):
    _, _, _, _, result = study
    for field, spec in SPACE.items():
        value = result["best"][field]
        if spec[0] == "float":
            assert abs(round(value / STEP) * STEP - value) < 1e-9, (field, value)
        assert seed_params(result["best"])[field] == value, f"{field} does not round-trip"


def test_seed_clamps_filters_and_snaps():
    clamped = seed_params({"brightness": 5000, "blur": -3, "detector": "SIFT", "gamma": 1.25})
    assert clamped == {"brightness": 100, "blur": 0, "gamma": 1.25}, clamped
    assert seed_params({"color_space": "CMYK"}) == {}, "an unknown choice must not be enqueued"
    # A value between two slider stops is snapped to one, not left where it is.
    assert seed_params({"gamma": 1.2567})["gamma"] == 1.26, seed_params({"gamma": 1.2567})


def test_parameters_are_tunable_settings():
    assert set(SPACE) <= {f for f in asdict(Settings())}, "SPACE names a field Settings lacks"
    assert not set(SPACE) & set(PINNED), "a pinned value must not also be searched"
