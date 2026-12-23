# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The re-check benchmark: geometry shortcut, ranking and scoring."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.absence.features import KEYS
from benchmarks.absence.geometry import Views, visible

fast = pytest.importorskip("benchmarks.recheck.fast", reason="needs numba")


def _views(n: int = 12) -> Views:
    rng = np.random.default_rng(3)
    turn = rng.uniform(0, 2 * np.pi, n)
    side = np.stack([-np.sin(turn), np.cos(turn), 0 * turn], 1)
    ahead = np.stack([np.cos(turn), np.sin(turn), 0 * turn - 0.4], 1)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    down = np.cross(ahead, side)
    rot = np.stack([side, down, ahead], 1)
    org = np.c_[rng.uniform(-1, 1, (n, 2)), np.full(n, 1.5)]
    depth = rng.integers(300, 5500, (n, 192, 256))
    depth[rng.random(depth.shape) < 0.05] = 0
    return Views(
        {
            "t": np.arange(n) / 2,
            "R": rot,
            "p": -np.einsum("fij,fj->fi", rot, org),
            "K": np.tile([256.0, 192, 210, 210, 128, 96], (n, 1)),
            "depth_mm": depth,
        }
    )


def test_fast_visibility_equals_the_study_version():
    views, rng = _views(), np.random.default_rng(4)
    met = 0
    for _ in range(300):
        center, size = rng.uniform([-3, -3, 0], [3, 3, 2]), rng.uniform(0.2, 2.0, 3)
        slow = visible(views, center, size)
        slow = np.stack([slow[k] for k in KEYS], 1).astype(np.float32)
        quick = fast.visible_boxes(views, center[None], size)[0]
        np.testing.assert_allclose(quick, slow, rtol=1e-5)
        met += (slow[:, 0] > 0).sum()
    assert met > 300  # the boxes were really in view, also from the inside


def _replay(rank, target: list[int]):
    n = len(target)
    k = len(rank.CLASSES)
    zero = np.zeros((n, k))
    hit = zero.copy()
    hit[:, 0] = target
    return rank.Replay(
        video="x", place=np.ones((n, 5)), score=zero, noticed=zero > 0, independent=zero,
        dependent=zero, can_check=np.ones(n, bool), present=hit > 0, target=hit, in_view=hit,
        missed=sum(target), distance=np.ones((n, 1)),
    )  # fmt: skip


def test_recovery_counts_objects_in_the_order_of_the_rule():
    rank = pytest.importorskip("benchmarks.recheck.rank")
    r = _replay(rank, [0, 0, 1, 0])
    best = rank.recovery(r, np.array([0.0, 0, 1, 0]), r.target)
    worst = rank.recovery(r, np.array([1.0, 1, 0, 1]), r.target)
    tied = rank.recovery(r, np.zeros(4), r.target)
    assert best[25] == 1 and worst[75] == 0 and worst[100] == 1
    np.testing.assert_allclose(tied, rank.GRID, atol=1e-9)  # no order: in proportion to the work
