"""The correction that every rival gets in benchmarks.memory_test.calibrated."""

import numpy as np

from benchmarks.memory_test.calibrated import corrected, isotonic


def test_the_correction_rises_and_never_hurts_on_its_own_data():
    rng = np.random.default_rng(0)
    x = rng.random(400).round(2)
    y = (rng.random(400) < 0.2 + 0.4 * x).astype(float)
    fixed = corrected(np.sort(x), isotonic(x, y))
    assert (np.diff(fixed) >= 0).all()
    assert ((corrected(x, isotonic(x, y)) - y) ** 2).mean() <= ((x - y) ** 2).mean()


def test_a_rule_that_says_zero_or_one_learns_how_often_it_is_right():
    x = np.array([0.0, 0, 0, 0, 1, 1, 1, 1])
    y = np.array([0.0, 0, 0, 1, 1, 1, 1, 0])
    assert corrected(np.array([0.0, 1.0]), isotonic(x, y)).tolist() == [0.25, 0.75]


def test_equal_neighbours_are_pooled_when_the_truth_falls():
    x, y = np.array([0.1, 0.2, 0.3]), np.array([0.0, 1.0, 0.0])
    assert corrected(x, isotonic(x, y)).tolist() == [0.0, 0.5, 0.5]
