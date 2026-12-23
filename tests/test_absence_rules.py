"""The pieces every rule shares: curves, the score ratio, the veto and the room weights."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.absence.learned import NEVER, apply, fit_logistic, fit_ratio, rising, room_weights
from benchmarks.absence.rules import curves, measure


def test_perfect_evidence_gets_every_useful_no_and_no_evidence_gets_none():
    present = [np.r_[np.ones(20, bool), np.zeros(20, bool)]] * 3
    perfect = measure(curves([np.where(p, 0.0, 1.0) for p in present], present))
    blind = measure(curves([np.zeros(40)] * 3, present))
    assert perfect[:2].tolist() == [1.0, 1.0]
    assert perfect[2] == pytest.approx(1.0)
    assert blind[:2].tolist() == [0.0, 0.0]
    assert blind[2] == pytest.approx(0.5)


def test_rooms_weigh_the_same_whatever_their_size():
    big, small = np.ones(1000, bool), np.ones(10, bool)
    s = [np.r_[np.ones(1000), 5.0], np.r_[np.zeros(10), 5.0]]
    c = curves(s, [np.r_[big, False], np.r_[small, False]])
    assert np.nanmean(c.wrong, 0)[c.grid == 1.0] == 0.5


def test_a_room_without_present_queries_is_left_out_of_the_wrong_no_rate():
    c = curves(
        [np.array([0.0, 1.0]), np.array([1.0])], [np.array([True, False]), np.array([False])]
    )
    assert np.isnan(c.wrong[1]).all()
    assert measure(c)[0] == 1.0


def test_a_noticed_query_is_answered_no_only_when_everything_is():
    s = np.array([NEVER, 0.2, 0.9])
    c = curves([s], [np.array([True, False, False])])
    assert c.wrong[0].tolist() == [1.0, 0.0, 0.0, 0.0]


def test_rising_pools_only_what_falls():
    assert rising(np.array([1.0, 3.0, 2.0, 4.0]), np.ones(4)).tolist() == [1.0, 2.5, 2.5, 4.0]


def test_score_ratio_rises_with_the_score():
    rng = np.random.default_rng(0)
    present = rng.random(4000) < 0.3
    top = np.where(present, rng.beta(4, 3, 4000), rng.beta(1.2, 8, 4000))
    ratio = fit_ratio(top, present, np.ones(4000), "dfine")
    assert ratio == sorted(ratio)
    assert ratio[0] < 0 < ratio[-1]


def test_logistic_finds_the_feature_that_matters():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3000, 2))
    y = (rng.random(3000) < 1 / (1 + np.exp(-2 * x[:, 0]))).astype(float)
    cls = rng.integers(0, 15, 3000)
    m = fit_logistic(x, cls, y, np.ones(3000))
    assert m["weights"][0] > 1.5 > 0.2 > abs(m["weights"][1])
    s = apply(m, x, cls)
    assert s[y == 0].mean() > s[y == 1].mean()  # high evidence for absence means empty


def test_room_weights_balance_states_and_rooms():
    present = np.r_[np.ones(5, bool), np.zeros(95, bool), np.ones(50, bool), np.zeros(50, bool)]
    room = np.repeat([0, 1], 100)
    w = room_weights(present, room)
    assert w[present].sum() == pytest.approx(w[~present].sum())
    assert w[present & (room == 0)].sum() == pytest.approx(w[present & (room == 1)].sum())
