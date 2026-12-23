"""The calibrated threshold keeps its promise on simulated rooms, and refuses when it cannot."""

from __future__ import annotations

import numpy as np

from benchmarks.absence.guarantee import outcome, threshold


def _rooms(rng, n):
    """Rooms differ in how misleading their evidence is: queries in a room are not independent."""
    s, p, r = [], [], []
    for k in range(n):
        shift = rng.normal(0, 1.0)
        m = rng.integers(3, 30)
        s.append(rng.normal(shift, 1, m))
        p.append(np.ones(m, bool))
        s.append(rng.normal(2.5, 1, 40))
        p.append(np.zeros(40, bool))
        r.append(np.full(m + 40, k))
    return np.concatenate(s), np.concatenate(p), np.concatenate(r)


def test_wrong_no_rate_is_kept_on_average():
    rng = np.random.default_rng(0)
    got = []
    for _ in range(300):
        s, p, r = _rooms(rng, 40)
        cal = r < 30
        t = threshold(s[cal], p[cal], r[cal], 0.10)
        got.append(outcome(s[~cal], p[~cal], r[~cal], t)["wrong_no"])
    assert np.mean(got) <= 0.105
    assert np.mean(got) > 0.05  # and it is not uselessly strict


def test_never_says_no_with_too_few_rooms():
    s, p, r = _rooms(np.random.default_rng(1), 5)
    assert threshold(s, p, r, 0.10) == float("inf")
    assert outcome(s, p, r, float("inf"))["useful_no"] == 0
