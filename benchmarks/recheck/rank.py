# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Rules that say where to look again, and how well their order recovers missed objects.

Every rule gives each place the number of missed objects it expects there, summed over the classes.
The robot checks places in that order. Places where a class was already reported expect none of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from benchmarks.absence.classes import CLASSES, KEEP_SCORE
from benchmarks.absence.learned import SCORE_BINS, fit_logistic, rising
from benchmarks.recheck.replay import DETECTORS, OUT, SIDE_M

MIN_LATER = 0.25  # the second half must have seen this share of a place, or nobody can check it
IN_VIEW = 4  # frames, two seconds
CELL_M2 = SIDE_M**2


@dataclass
class Replay:
    """One recording: its places, the evidence in the memory, and the objects."""

    video: str
    place: np.ndarray  # seen, looks, best look, free (all from the memory), seen later
    score: np.ndarray  # places x classes: best score inside
    noticed: np.ndarray  # places x classes: reported with confidence in or near the place
    independent: np.ndarray  # places x classes: chance of a miss in every frame
    dependent: np.ndarray
    can_check: np.ndarray
    present: np.ndarray  # places x classes: an annotated object's centre is there
    target: np.ndarray  # places x classes: number of missed objects the second look reports
    in_view: np.ndarray  # the same, only objects that were in view in at least IN_VIEW frames
    missed: int  # objects without a detection in the memory
    distance: np.ndarray  # places x frames of the memory: metres from the camera

    @classmethod
    def load(cls, video: str, det: str, yes_score: float, half: bool = False) -> Replay:
        """``half``: the memory is the first half of the recording, otherwise all of it."""
        with np.load(OUT / f"{video}.npz") as f:
            z = {k: f[k] for k in f.files}
        for k in ("place", "score", "chance"):
            z[k] = z[k][0 if half else 1]
        j = DETECTORS.index(det)
        noticed = z["score"][:, :, j, 1] >= yes_score
        can = z["place"][:, 4] >= MIN_LATER
        present, target, in_view = np.zeros((3, *noticed.shape))
        early, late = z["obj_found"][:, j].T
        early = early if half else early | late
        for o, (c, cell) in enumerate(zip(z["obj_class"], z["obj_cell"], strict=True)):
            if cell >= 0:
                present[cell, c] = 1
                back = not early[o] and late[o] and can[cell] and not noticed[cell, c]
                target[cell, c] += back
                in_view[cell, c] += back and z["obj_in_view"][o, 0] >= IN_VIEW
        org = z["org"][: int(z["half"])] if half else z["org"]
        distance = np.linalg.norm(z["corner"][:, None] + SIDE_M / 2 - org[None], axis=2)
        return cls(
            video, z["place"], z["score"][:, :, j, 0], noticed, z["chance"][:, :, j, 0],
            z["chance"][:, :, j, 1], can, present, target, in_view, int((~early).sum()), distance,
        )  # fmt: skip


def columns(r: Replay, det: str, with_score: bool) -> np.ndarray:
    """Regressors of the learned rules, (places * classes) x n."""
    seen, looks, best, free = r.place[:, :4].T
    looks = np.log1p(looks)
    base = np.stack([seen, looks, best, free, seen * looks], 1)
    out = [np.repeat(base, len(CLASSES), 0)]
    if with_score:
        s = r.score.ravel()
        out += [
            np.log(np.maximum(s, KEEP_SCORE[det] / 2) / KEEP_SCORE[det])[:, None],
            (s > 0)[:, None],
        ]
    return np.concatenate(out, 1).astype(float)


def fit(rooms: list[Replay], det: str) -> dict:
    """Everything a rule needs, from labelled recordings that are not the test ones."""
    n_places = sum(len(r.place) for r in rooms)
    n_there = np.sum([r.present.sum(0) for r in rooms], 0)
    density = (n_there + 0.5) / (n_places + 1) / CELL_M2
    score = np.concatenate([r.score.ravel() for r in rooms])
    there = np.concatenate([r.present.ravel() for r in rooms]) > 0
    seen = np.concatenate([np.repeat(r.place[:, 0], len(CLASSES)) for r in rooms]) >= 0.5
    b = np.searchsorted(SCORE_BINS[det], score, side="right")
    n = len(SCORE_BINS[det]) + 1
    one = np.bincount(b[seen & there], minlength=n) + 1.0
    zero = np.bincount(b[seen & ~there], minlength=n) + 1.0
    ratio = np.log(one / one.sum()) - np.log(zero / zero.sum())
    model = {
        "density": density.tolist(),
        "ratio": np.clip(rising(ratio, one + zero), -6, 6).tolist(),
    }
    open_ = np.concatenate([~r.noticed.ravel() for r in rooms])
    c = np.concatenate([np.tile(np.arange(len(CLASSES)), len(r.place)) for r in rooms])
    for name, with_score in (("learned_coverage", False), ("soft_evidence", True)):
        x = np.concatenate([columns(r, det, with_score) for r in rooms])
        w = np.ones(open_.sum())  # no reweighting: the output has to be a probability
        model[name] = fit_logistic(x[open_], c[open_], there[open_].astype(float), w)
    return model


def expected(r: Replay, det: str, model: dict) -> dict[str, np.ndarray]:
    """Rule -> places x classes, the expected number of missed objects."""
    prior = np.array(model["density"])[None] * CELL_M2
    seen = r.place[:, 0][:, None]
    b = np.searchsorted(SCORE_BINS[det], r.score, side="right")
    lr = np.exp(np.array(model["ratio"]))[b]

    def bayes(chance: np.ndarray) -> np.ndarray:
        odds = prior / (1 - prior) * chance
        return odds / (1 + odds)

    out = {
        "least_seen": np.broadcast_to(1 - seen, r.score.shape),
        "independent_looks": bayes(r.independent),
        "dependent_looks": bayes(r.dependent),
        "exposure_times_score": bayes(1 - seen + seen * lr),
        "score_only": bayes(lr),
    }
    for name in ("learned_coverage", "soft_evidence"):
        m = model[name]
        x = columns(r, det, name == "soft_evidence")
        z = (x - np.array(m["mean"])) / np.array(m["sd"]) @ np.array(m["weights"])
        z = z.reshape(r.score.shape) + m["bias"] + np.array(m["class_offset"])[None]
        out[name] = 1 / (1 + np.exp(-z))
    return {k: np.where(r.noticed, 0, v) for k, v in out.items()}


GRID = np.linspace(0, 1, 101)


def recovery(r: Replay, value: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Missed objects found after checking each share of the places, best places first.

    Ties are broken by the average over all orders.
    """
    v, gain = value[r.can_check], target.sum(1)[r.can_check]
    order = np.argsort(-v, kind="stable")
    v, gain = v[order], gain[order].astype(float)
    _, group = np.unique(-v, return_inverse=True)
    gain = (np.bincount(group, gain) / np.bincount(group))[group]
    done = np.r_[0, np.cumsum(gain)]
    return np.interp(GRID, np.linspace(0, 1, len(done)), done)
