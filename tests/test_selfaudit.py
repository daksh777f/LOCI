# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The self-audit test: estimate what a memory never found from what it found."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba", reason="needs numba")
pytest.importorskip("scipy", reason="needs scipy")

from benchmarks.selfaudit.gate import two_halves  # noqa: E402
from benchmarks.selfaudit.model import Data, fit, share_never  # noqa: E402


def world(n: int, frames: int, seed: int) -> tuple:
    """Objects with a hidden difficulty each, looked at ``frames`` times."""
    rng = np.random.default_rng(seed)
    obj = np.repeat(np.arange(n), frames)
    odds = -1.5 + 1.5 * np.repeat(rng.normal(size=n), frames)
    y = rng.random(len(obj)) < 1 / (1 + np.exp(-odds))
    return np.ones((len(obj), 1)), np.zeros(len(obj), int), obj, np.arange(len(obj)), y


def test_the_gradient_is_exact_with_and_without_the_correction() -> None:
    d = Data(*world(12, 6, 0), n_cls=1)
    th, w = np.array([-0.7, 0.2, 0.3, -0.5]), np.arange(12.0)
    for found in (False, True):
        g = d.run(th, w, found)[1]
        for i in range(4):
            e = np.eye(4)[i] * 1e-5
            up, down = (w @ d.run(th + s * e, w, found)[0] for s in (1, -1))
            assert g[i] == pytest.approx((up - down) / 2e-5, abs=1e-4)


def test_the_chance_of_never_being_found_agrees_with_simulation() -> None:
    x, c, obj, _, y = world(1, 7, 1)
    look = np.array([0, 0, 1, 1, 1, 2, 2])
    d = Data(x, c, obj, look, y, n_cls=1)
    rng, n = np.random.default_rng(2), 200_000
    odds = -0.4 + 1.2 * rng.normal(size=(n, 1)) + 0.8 * rng.normal(size=(n, 3))[:, look]
    never = ~(rng.random((n, 7)) < 1 / (1 + np.exp(-odds))).any(1)
    got = d.never(np.array([-0.4, 0.0, np.log(1.2), np.log(0.8)]))[0]
    assert got == pytest.approx(never.mean(), abs=0.005)


def test_the_correction_works_when_the_model_is_true_and_the_sample_is_large() -> None:
    x, c, obj, look, y = world(1500, 8, 3)
    found = np.bincount(obj, y) > 0
    keep, truth, got = found[obj], (~found).mean(), {}
    for corrected in (False, True):
        d = Data(x[keep], c[keep], obj[keep], look[keep], y[keep], n_cls=1, nodes=(21, 9))
        got[corrected] = share_never(d.never(fit(d, corrected)[0]), np.ones(d.n))
    assert got[False] < 0.8 * truth  # survivors only
    assert got[True] == pytest.approx(truth, abs=0.05)


def test_an_object_that_was_out_of_view_in_one_half_was_not_missed_there() -> None:
    t = {
        "obj": np.array([0, 0, 1, 1, 2]),
        "late": np.array([False, True, False, True, False]),
        "y": np.array([True, True, True, False, True]),  # object 2 never appears in the late half
        "visit": np.array(["a", "a", "a"]),
    }
    assert two_halves(t, np.ones(3)) == pytest.approx(1 / 3)  # asked 3 times, object 1 missed late
