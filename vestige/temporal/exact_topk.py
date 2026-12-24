# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Exact top-k under similarity and recency, from plain similarity searches.

A vector index orders by similarity only. Re-ranking its first page by recency
is not enough: a fresh memory that is a little less similar never reaches the
page, although it should win.

:class:`RecencySearch` tells the caller what to search next until no unseen
memory can enter the top-k. After a full page whose worst similarity is
``s``, every unseen memory in the searched time span scores at most
``decay_score(s, age)``. That falls with age, so it exceeds the current k-th
best score only for memories younger than some age ``A``. The next search needs
that time span only. ``A`` shrinks and the page grows, so the loop ends. The
idea is the stopping rule of the threshold algorithm (Fagin, Lotem and Naor,
2003), applied to an index that can filter by time.

The result is exact if the searches are. An approximate index (Qdrant's HNSW)
can still miss a neighbour.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from vestige.temporal.decay import MAX_EXPONENT, decay_score

_PAGE_GROWTH = 4


class RecencySearch:
    """Drives repeated searches of one collection.

    Search with :attr:`fetch` as the limit and, when :attr:`since_ms` is set,
    with ``timestamp_ms >= since_ms``. Pass the page to :meth:`feed` and repeat
    while it returns True. :attr:`found` then holds every hit seen.

    Args:
        limit: How many results are wanted.
        fetch: Size of the first page.
        now_ms: Time from which ages are counted.
        lambda_: Decay rate per millisecond; 0 ranks by similarity alone.
        survives: Final check of a hit; others do not count towards ``limit``.
    """

    def __init__(
        self,
        limit: int,
        fetch: int,
        now_ms: int,
        lambda_: float,
        survives: Callable[[dict], bool],
    ) -> None:
        self.fetch = fetch
        self.since_ms: int | None = None
        self.searches = 0
        self._limit = limit
        self._now_ms = now_ms
        self._lambda = lambda_
        self._survives = survives
        self._found: dict[object, dict] = {}
        self._scores: dict[object, float] = {}

    @property
    def found(self) -> list[dict]:
        return list(self._found.values())

    def feed(self, page: list[dict]) -> bool:
        """Take one page, best similarity first. True when another search is needed."""
        self.searches += 1
        for hit in page:
            if hit["id"] not in self._found:
                self._found[hit["id"]] = hit
                if self._survives(hit):
                    age = max(0.0, self._now_ms - hit["timestamp_ms"])
                    self._scores[hit["id"]] = decay_score(hit["score"], age, self._lambda)
        if len(page) < self.fetch:
            return False  # nothing unseen is left in the time span
        best = sorted(self._scores.values(), reverse=True)[: self._limit]
        kth = best[-1] if len(best) == self._limit else -math.inf
        age = oldest_age_that_can_win(page[-1]["score"], kth, self._lambda)
        if age <= 0:
            return False
        if math.isfinite(age):
            # One millisecond of slack covers the rounding of the logarithm.
            since = math.floor(self._now_ms - age) - 1
            self.since_ms = since if self.since_ms is None else max(self.since_ms, since)
        self.fetch *= _PAGE_GROWTH
        return True


def oldest_age_that_can_win(similarity: float, kth: float, lambda_: float) -> float:
    """Age in ms below which ``decay_score(similarity, age)`` can exceed *kth*.

    0 means never, infinity means at any age.
    """
    if similarity <= kth:
        return 0.0  # decay never raises a score
    if lambda_ <= 0 or kth == -math.inf or similarity == 0:
        return math.inf
    if similarity > 0:
        if kth <= 0:
            return math.inf
        exponent = math.log(similarity) - math.log(kth)
    else:
        exponent = math.log(-kth) - math.log(-similarity)
    # Beyond the clamp of decay_score, age no longer changes the score.
    return math.inf if exponent >= MAX_EXPONENT else exponent / lambda_
