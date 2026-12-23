"""When may a memory answer "No, it was not there"?

A memory without a detection of a cup on the table may have seen an empty table, may never have
looked at it, or may have missed the cup. This module turns that into three answers, *yes*, *no* and
*cannot say*, and bounds how often *no* is wrong in rooms it has not seen:

1. :class:`LowScoreEvidence` weighs the detector's highest score at the place, even one far below
   the detection threshold, by how much of the place was observed. This is the evidence term of
   ECROM (arXiv 2610.00330) plus how common the class is on a floor area of that size.
2. :func:`choose_threshold` picks how much evidence a *no* needs, from labelled rooms, with
   conformal risk control (arXiv 2208.02814).
3. :class:`AbsenceRule` answers. A place that was hardly seen is always *cannot say*.

``seen_fraction`` can come from :meth:`vestige.spatial.sightline.SightlineIndex.coverage`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike


class Answer(StrEnum):
    """What a memory can say about an object, a place and a time."""

    YES = "yes"
    NO = "no"
    CANNOT_SAY = "cannot say"


def _rising(value: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """The closest non-decreasing sequence (pool adjacent violators)."""
    blocks: list[tuple[float, float, int]] = []
    for v, w in zip(value, weight, strict=True):
        blocks.append((float(v), float(w), 1))
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v1, w1, n1 = blocks.pop()
            v0, w0, n0 = blocks.pop()
            blocks.append(((v0 * w0 + v1 * w1) / (w0 + w1), w0 + w1, n0 + n1))
    return np.concatenate([np.full(n, v) for v, _, n in blocks])


def _density(area: np.ndarray, there: np.ndarray) -> float:
    """Objects per square metre that best explain in which places the class was present."""
    lo, hi = 1e-6, 1e3
    if not there.any():  # never seen: as if half an object had been found
        return float(0.5 / max(area.sum(), lo))
    for _ in range(60):  # the slope of the log-likelihood falls: bisect on a log scale
        d = float(np.sqrt(lo * hi))
        slope = (area[there] / np.expm1(d * area[there])).sum() - area[~there].sum()
        lo, hi = (d, hi) if slope > 0 else (lo, d)
    return d


@dataclass(frozen=True)
class LowScoreEvidence:
    """Log-odds that an object is absent, from its class, the place and the best score there."""

    edges: np.ndarray
    """Score boundaries between bins."""
    log_ratio: np.ndarray
    """Per bin: log of how much likelier such a score is with the object there than without."""
    density: dict[str, float]
    """Per class: expected objects per square metre of the places asked about."""

    @classmethod
    def fit(
        cls,
        label: Sequence[str] | np.ndarray,
        top_score: ArrayLike,
        seen_fraction: ArrayLike,
        present: ArrayLike,
        area_m2: ArrayLike,
        *,
        bins: int = 10,
        mostly_seen: float = 0.5,
    ) -> LowScoreEvidence:
        """Learn from labelled queries: was an object of this class in this place or not?

        Pass every query, also those with a confident detection: the ratio compares all of them.

        ``top_score`` is 0 where the detector gave the class no score. Store detections with a low
        cut-off: a detector that reports only confident boxes leaves nothing to learn from.
        """
        names = np.asarray(label)
        score, seen = np.asarray(top_score, float), np.asarray(seen_fraction, float)
        there, area = np.asarray(present, bool), np.asarray(area_m2, float)
        use = seen >= mostly_seen
        if not (use & there).any() or not (use & ~there).any():
            raise ValueError("need mostly seen places with the object present and absent")
        positive = score[use & (score > 0)]
        inner = np.quantile(positive, np.linspace(0, 1, bins + 1)[1:-1]) if len(positive) else []
        edges = np.unique(np.r_[np.nextafter(0, 1), inner])
        b = np.searchsorted(edges, score, side="right")
        one = np.bincount(b[use & there], minlength=len(edges) + 1) + 1.0
        zero = np.bincount(b[use & ~there], minlength=len(edges) + 1) + 1.0
        ratio = np.log(one / one.sum()) - np.log(zero / zero.sum())
        density = {str(c): _density(area[names == c], there[names == c]) for c in np.unique(names)}
        return cls(edges, _rising(ratio, one + zero), density)

    def __call__(
        self,
        label: Sequence[str] | np.ndarray,
        top_score: ArrayLike,
        seen_fraction: ArrayLike,
        area_m2: ArrayLike,
    ) -> np.ndarray:
        """Evidence for absence: higher means more surely absent. Unknown classes raise KeyError."""
        area = np.asarray(area_m2, float)
        if (area <= 0).any():
            raise ValueError("area_m2 must be above 0")
        expected = np.array([self.density[str(c)] for c in label]) * area
        c = np.clip(np.asarray(seen_fraction, float), 0, 1)
        b = np.searchsorted(self.edges, np.asarray(top_score, float), side="right")
        # chance of at least one object: 1 - exp(-expected), so its odds are exp(expected) - 1
        prior = np.log(np.expm1(expected))
        out: np.ndarray = -prior - np.log(1 - c + c * np.exp(self.log_ratio[b]))
        return out


def choose_threshold(
    evidence: ArrayLike, present: ArrayLike, room: ArrayLike, target: float = 0.1
) -> float:
    """The least evidence a *no* needs so that wrong ones stay at or below ``target``.

    The loss of a room is the share of its present objects that would be called absent. If the
    labelled rooms and the new ones are exchangeable, the expected loss of a new room is at most
    ``target``. This is an average over rooms, not a promise for each room. Do not reuse the rooms
    the evidence was fitted on. Returns infinity, never *no*, when there are too few rooms.
    """
    if not 0 < target < 1:
        raise ValueError("target must be between 0 and 1")
    s, there, where = np.asarray(evidence, float), np.asarray(present, bool), np.asarray(room)
    grid = np.unique(s)
    rooms = np.unique(where[there])
    if not len(rooms):
        return float("inf")
    loss = np.zeros(len(grid))
    for k in rooms:
        mine = np.sort(s[there & (where == k)])
        loss += 1 - np.searchsorted(mine, grid, side="left") / len(mine)
    safe = (loss + 1) / (len(rooms) + 1) <= target
    return float(grid[int(np.argmax(safe))]) if safe.any() else float("inf")


@dataclass(frozen=True)
class AbsenceRule:
    """Answers yes, no or cannot say."""

    evidence: LowScoreEvidence
    threshold: float
    """From :func:`choose_threshold`."""
    detection: float
    """The score from which the detector's box counts as a detection."""
    min_seen: float = 0.05
    """Below this share of the place observed, the answer is never *no*."""

    def answer(self, label: str, top_score: float, seen_fraction: float, area_m2: float) -> Answer:
        """``top_score``: the highest score the detector gave ``label`` in the place and time.

        Estimated positions are off by some decimetres. Do not trust a *no* when a confident
        detection of ``label`` lies just outside the place: check that before calling.
        """
        if top_score >= self.detection:
            return Answer.YES
        if seen_fraction < self.min_seen or label not in self.evidence.density:
            return Answer.CANNOT_SAY
        s = float(self.evidence([label], [top_score], [seen_fraction], [area_m2])[0])
        return Answer.NO if s >= self.threshold else Answer.CANNOT_SAY
