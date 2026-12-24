"""The new-view measurement must find an answer that I put in."""

import numpy as np

from benchmarks.recheck.new_view import RUN, numbers, pairs, sums, turned


def test_angles_wrap_around() -> None:
    assert turned(np.array(179.0), np.array(-179.0)) == 2


def test_pairs_keep_the_time_and_angle_rules() -> None:
    t = np.array([0.0, 1.0, 5.0, 6.0, 40.0])
    angle = np.array([0.0, 0.0, 5.0, 90.0, 0.0])
    got = pairs(t, angle, np.zeros(5, bool), np.zeros(5))
    # 0-1 is too soon, all pairs with the last frame are too late, 2-3 is too soon
    assert [bool(p[0]) for p in got] == [False, True, False, True]


def test_a_run_needs_misses_from_one_view() -> None:
    t = np.arange(4) * 4.0
    missed = np.zeros(4, bool)
    assert RUN == 3
    assert [p[4] for p in pairs(t, np.zeros(4), missed, t)][-1]
    turning = np.array([0.0, 50.0, 100.0, 100.0])
    assert not any(p[4] for p in pairs(t, turning, missed, t))


def test_finds_the_share_of_lasting_misses() -> None:
    """From one view, half of the misses last. A new view draws all of them anew."""
    rng = np.random.default_rng(0)
    rows = []
    for thing in range(4000):
        for new in (0, 1):
            first = rng.random() < 0.3
            again = first if not new and rng.random() < 0.5 else rng.random() < 0.3
            rows.append((thing, new, not first, not again, 0.7, False))
    got = numbers(sums(rows))
    assert np.allclose(got["lasting"], [0.5, 0.0], atol=0.05)
    assert np.allclose(got["found after a miss"], [0.35, 0.7], atol=0.05)
