"""Search the settings that best reproduce a dataset's ground-truth masks.

Three terms describe what "best" means, searched together rather than folded
into one number:

    IoU(Mθ, Mgt)                     — overlap with the truth
    recall = |Mθ ∩ Mgt| / |Mgt|       — coverage of the truth
    spill  = |Mθ \\ Mgt| / |I \\ Mgt|   — share of the background caught

IoU alone would be enough for a benchmark. Recall is what stops a timid
threshold that finds a clean sliver of every object from winning; spill is what
stops "predict everything" from winning back, normalised by how much background
there is so the price of over-segmenting does not depend on how big the objects
happen to be in this dataset. TPE searches all three as a Pareto front —
tightening the mask trades IoU against recall, so nothing "wins" outright — and

    f(θ) = α·IoU + β·recall − γ·spill

is kept only to rank the front afterwards into one recommended trade-off, the
same weights the panel always exposed.

**What is actually searched, and why it is twelve parameters and not thirty-five.**

`Mθ` is the "Contour mask" canvas, and there is exactly one route to it:

    adjust.apply() -> canvases["Threshold"] -> structure._contours() -> "Contour mask"

`features/structure.py:_contours` reads the Threshold canvas and nothing else. So
HOG, LBP, SIFT, ORB, Canny, Hough, Harris and the blob detector — everything in
the Global and Local tabs, and most of Structures — cannot move `f(θ)` by a single
pixel. They produce descriptors, keypoints and overlay `ops`. Handing them to the
optimiser would not be more thorough, it would be twenty-three dimensions of noise
charged at a second a trial.

Two values are pinned rather than searched: `contours_on`, because it is what
produces a mask at all, and `roi_on`, because a ground-truth mask covers the whole
frame and scoring a crop against one measures the crop.
"""

import csv
import json
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import optuna

from core.pipeline import analyse as run_chain
from core.settings import Settings
from features.adjust import BLURS, COLOR_SPACES, COLOUR_RANGES, THRESHOLDS, to_gray
from features.structure import CONTOUR_MODES

from .coco import load, plan, read

WEIGHTS = (1.0, 0.5, 0.5)  # alpha, beta, gamma

# field -> ("int" | "float" | "cat", …bounds or choices). The vocabularies come
# from the feature modules that consume them, exactly as `ui/controls/*.py` takes
# them, so a new colour space or threshold mode reaches the optimiser for free.
#
# The floats carry a step, and it is the panel's own resolution: `Knob` fakes
# decimals on an integer Qt slider with `scale=100`, so 2.9167 is a number the
# controls cannot hold. Without the step the winner would quietly become a
# slightly different setting the moment Apply put it into a slider, and the score
# reported next to it would no longer be the score you get.
STEP = 0.01  # ui.controls.base.Knob, scale=100
SPACE: dict[str, tuple] = {
    "brightness": ("int", -100, 100),
    "contrast": ("float", 0.5, 3.0),
    "saturation": ("float", 0.0, 3.0),
    "gamma": ("float", 0.3, 3.0),
    "color_space": ("cat", tuple(COLOR_SPACES)),
    "blur_kind": ("cat", BLURS),
    "blur": ("int", 0, 31),
    # Not the Colour range kinds: without the Target colour and its tolerances in
    # the search they would only ever try the default red. Searching those is its
    # own feature (see issue #3, Out of Scope).
    "threshold_kind": ("cat", tuple(k for k in THRESHOLDS if k not in COLOUR_RANGES)),
    "threshold": ("int", 0, 255),
    "adaptive_block": ("int", 3, 51),
    "contour_mode": ("cat", tuple(CONTOUR_MODES)),
    "contour_min_area": ("int", 0, 5000),
}

PINNED = {"contours_on": True, "roi_on": False}


def score(pred: np.ndarray, gt: np.ndarray, weights: tuple = WEIGHTS) -> float:
    """f(θ) for one frame. 1 + β is perfect; an empty prediction is 0."""
    alpha, beta, gamma = weights
    p, t = pred > 0, gt > 0
    intersection = np.count_nonzero(p & t)
    return (
        alpha * intersection / (np.count_nonzero(p | t) or 1)
        + beta * intersection / (np.count_nonzero(t) or 1)
        - gamma * np.count_nonzero(p & ~t) / (np.count_nonzero(~t) or 1)
    )


def predict(bgr: np.ndarray, s: Settings) -> np.ndarray:
    """`Mθ` — the chain's filled contour mask for these settings."""
    out = run_chain(bgr, replace(s, **PINNED))
    canvas = out.canvases.get("Contour mask")
    return np.zeros(bgr.shape[:2], np.uint8) if canvas is None else to_gray(canvas)


def evaluate(samples: list, s: Settings, weights: tuple = WEIGHTS) -> float:
    """Mean f(θ) over the held sample. Unaveraged, a big image would outvote ten."""
    try:
        return float(np.mean([score(predict(bgr, s), mask, weights) for _, bgr, mask in samples]))
    except cv2.error:
        # A parameter combination OpenCV refuses is a bad point, not a reason to
        # throw away the ninety trials already paid for. Scoring it below the
        # worst real value is also how TPE learns to stop proposing it.
        return -1.0


def decompose(samples: list, s: Settings) -> dict:
    """The three terms of f(θ) separately, plus how much frame the mask covers.

    f(θ) on its own cannot tell an accurate mask from one that swallows the
    frame. On a dataset whose objects are ~1% of the image, a mask covering ten
    times the ground truth scores within half a percent of a tight one, because
    the spill term is divided by the background and the background is nearly
    everything. These are the numbers that do separate them, and `coverage`
    against `truth` is the one to read first: ten times larger is ten times
    larger no matter what the weighted total says.

    This is now the search's objective function, not only its post-hoc report,
    so a parameter combination OpenCV refuses has to score rather than crash a
    trial — the worst point on every term, the same call `evaluate` makes.
    """
    try:
        iou, recall, spill, coverage, truth = [], [], [], [], []
        for _, bgr, gt in samples:
            p, t = predict(bgr, s) > 0, gt > 0
            hit = np.count_nonzero(p & t)
            iou.append(hit / (np.count_nonzero(p | t) or 1))
            recall.append(hit / (np.count_nonzero(t) or 1))
            spill.append(np.count_nonzero(p & ~t) / (np.count_nonzero(~t) or 1))
            coverage.append(np.count_nonzero(p) / p.size)
            truth.append(np.count_nonzero(t) / t.size)
        return {
            "iou": round(float(np.mean(iou)), 4),
            "recall": round(float(np.mean(recall)), 4),
            "spill": round(float(np.mean(spill)), 4),
            "coverage": round(float(np.mean(coverage)), 4),
            "truth": round(float(np.mean(truth)), 4),
        }
    except cv2.error:
        return {"iou": 0.0, "recall": 0.0, "spill": 1.0, "coverage": 0.0, "truth": 0.0}


def settings_of(params: dict, base: Settings | None = None) -> Settings:
    """A trial's parameters as a full `Settings`, with the pinned values applied."""
    return replace(base or Settings(), **params, **PINNED)


def _suggest(trial) -> dict:
    """One trial's parameters, snapped to the grid the panel can hold.

    Snapped through `seed_params` rather than used raw: Optuna builds a stepped
    float as `low + k * step`, which lands on 1.2000000000000002 rather than 1.2.
    That evaluates identically and *displays* identically, and then fails to equal
    itself after a round trip through a slider — the kind of difference that is
    only ever seen as "Apply did not apply".
    """
    out = {}
    for field, spec in SPACE.items():
        if spec[0] == "int":
            out[field] = trial.suggest_int(field, spec[1], spec[2])
        elif spec[0] == "float":
            out[field] = trial.suggest_float(field, spec[1], spec[2], step=STEP)
        else:
            out[field] = trial.suggest_categorical(field, list(spec[1]))
    return seed_params(out)


def seed_params(values: dict) -> dict:
    """The searchable subset of a settings dict, clamped into the search space.

    Clamped rather than trusted: the panel's sliders are wider than these bounds in
    places, and Optuna rejects an enqueued value outside the distribution it is
    asked to sample from. Floats are also snapped onto `STEP`, for the same reason
    — an enqueued value off the grid is not a point the sampler can represent.
    """
    out = {}
    for field, spec in SPACE.items():
        if field not in values:
            continue
        value = values[field]
        if spec[0] == "cat":
            if value in spec[1]:
                out[field] = value
        elif spec[0] == "int":
            out[field] = int(min(spec[2], max(spec[1], int(value))))
        else:
            snapped = spec[1] + round((float(value) - spec[1]) / STEP) * STEP
            out[field] = round(float(min(spec[2], max(spec[1], snapped))), 4)
    return out


_POOL_SAMPLES: list = []  # set once per worker process by `_init_pool`


def _init_pool(samples: list) -> None:
    """Runs once per worker process, so the sample crosses the pickle once — not
    once a trial, which for a hundred-plus trials would cost more than it saves.
    """
    global _POOL_SAMPLES
    _POOL_SAMPLES = samples


def _score_trial(params: dict) -> dict:
    """Runs in a worker process: one trial's objective terms."""
    return decompose(_POOL_SAMPLES, settings_of(params))


def _write_front_csv(path: Path, front: list[dict]) -> None:
    """The front, human-skimmable: rank, score, terms, then the searched knobs.

    Capped at ten rows on purpose — this is a report to skim in a spreadsheet, not
    a second copy of the data; `front.json` next to it carries the whole thing.
    """
    fields = ["rank", "score", "iou", "recall", "spill", "coverage", "truth", "oversegmented", *SPACE]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rank, entry in enumerate(front[:10], start=1):
            writer.writerow({
                "rank": rank,
                "score": entry["score"],
                "oversegmented": entry["oversegmented"],
                **entry["parts"],  # iou, recall, spill, coverage, truth
                **{field: entry["settings"][field] for field in SPACE},
            })


def search(
    ann_path: str,
    images_dir: str,
    out_dir: str,
    trials: int = 100,
    n: int = 50,
    category: str = "",
    weights: tuple = WEIGHTS,
    seed: dict | None = None,
    workers: int | None = None,
):
    """Generator yielding (done, total, label); returns the Pareto front when exhausted.

    The sample is decoded **once** and held for the whole study. Re-reading it per
    trial would cost more than the chain does, and re-*drawing* it would make the
    objective stochastic — two trials could then differ only in which images they
    happened to be scored on, which is not a comparison.

    Trials run on a process pool: nothing about trial *k* depends on trial
    *k-1*'s result, only on which point in the space TPE asks for next, so they
    parallelise cleanly. One core is left free for the GUI thread that is
    polling this generator.
    """
    # Optuna logs a paragraph per trial at INFO. A hundred trials of it buries
    # whatever the app itself has to say.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    coco = load(ann_path)
    cat = coco.category_id(category) if category else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    samples = [got for i in plan(coco, n, cat) if (got := read(coco, images_dir, i, cat))]
    if not samples:
        raise ValueError("no readable annotated images in that dataset")

    # TPESampler handles `directions=[...]` natively — same Bayesian sampler as
    # the single-objective search, still cheap on the handful-of-trials budgets
    # this dialog allows. NSGA-II was the other candidate, but it only starts
    # evolving once a full generation (population_size, default 50) has run,
    # which a short study never reaches — it would sample almost blindly the
    # whole way through instead of converging.
    study = optuna.create_study(
        directions=["maximize", "maximize", "minimize"],  # iou, recall, spill
        sampler=optuna.samplers.TPESampler(seed=0),
    )
    baseline = settings_of(seed_params(seed), Settings()) if seed else Settings()
    if seed:
        # Trial zero is the tuning already on screen, so the search starts from
        # human judgement and the result is always comparable against it.
        study.enqueue_trial(seed_params(seed))

    trials = int(trials)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    workers = max(1, min(workers, trials))

    done, best_iou = 0, -1.0
    with ProcessPoolExecutor(workers, initializer=_init_pool, initargs=(samples,)) as pool:
        pending: dict = {}
        while done < trials:
            while len(pending) < workers and done + len(pending) < trials:
                trial = study.ask()
                pending[pool.submit(_score_trial, _suggest(trial))] = trial
            settled, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in settled:
                trial = pending.pop(future)
                parts = future.result()
                study.tell(trial, [parts["iou"], parts["recall"], parts["spill"]])
                done += 1
                best_iou = max(best_iou, parts["iou"])
                # The best IoU so far, not just the count. A search is minutes
                # long and the count alone cannot answer the only question worth
                # asking while it runs, which is whether it is still finding
                # anything — and unlike f(θ), a trade-off can never make IoU
                # itself go down, only trade it against recall or spill.
                yield (
                    done,
                    trials,
                    f"trial {done}/{trials} · pareto front {len(study.best_trials)} "
                    f"· best IoU {best_iou:.4f}",
                )

    before = evaluate(samples, replace(baseline, **PINNED), weights)
    alpha, beta, gamma = weights

    # Through the same snap the trials went through, or a trade-off comes back
    # off the grid — `trial.params` returns what Optuna stored, not what was
    # evaluated.
    front = []
    for trial in study.best_trials:
        settings = settings_of(seed_params(trial.params))
        values = asdict(settings)
        parts = decompose(samples, settings)
        front.append({
            "settings": values,
            "parts": parts,
            # `evaluate`, not the front-member's own (rounded) parts, so this
            # number is exactly what applying these settings would score.
            "score": round(evaluate(samples, settings, weights), 4),
            # The trade-off covering far more frame than the ground truth means
            # the spill weight is too small to bite on objects this size, not
            # that the search failed. Said here because IoU alone cannot show it.
            "oversegmented": parts["coverage"] > 3 * parts["truth"],
            "changed": {k: v for k, v in values.items() if v != getattr(baseline, k)},
        })
    front.sort(key=lambda row: row["score"], reverse=True)
    best = front[0]

    (out / "best_settings.json").write_text(
        json.dumps(
            {"source": ann_path, "frames": len(samples), "settings": best["settings"]}, indent=2
        )
        + "\n"
    )
    _write_front_csv(out / "front.csv", front)

    # Everything `ParetoDialog` needs to show this front again, without a search:
    # `front` is the whole thing, not just the ten `front.csv` skims for a human,
    # because "Choose result…" is choosing among what the dialog showed live, and
    # a trade-off dropped here could not be brought back.
    report = {
        "dir": str(out),
        "images": len(samples),
        "trials": trials,
        "weights": list(weights),
        "baseline": round(before, 4),
        "front": front,
    }
    (out / "front.json").write_text(json.dumps(report, indent=2) + "\n")

    return {
        **report,
        # `best`/`score`/`parts`/`oversegmented`/`changed` are just `front[0]`'s
        # fields lifted to the top level, so a caller that only wants the one
        # winner does not need to know a front exists.
        "best": best["settings"],
        "score": best["score"],
        "parts": best["parts"],
        "oversegmented": best["oversegmented"],
        "changed": best["changed"],
        "written": ["best_settings.json", "front.csv", "front.json"],
    }
