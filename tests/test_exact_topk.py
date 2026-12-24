# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Recency ranking must return the true top-k, not a re-ordered similarity page."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from vestige import LocalVestigeClient, WorldState
from vestige.temporal.consolidation import ConsolidationPolicy
from vestige.temporal.decay import apply_decay, decay_score, lambda_from_half_life
from vestige.temporal.exact_topk import oldest_age_that_can_win

NOW = 1_700_000_000_000
HOUR = 3_600_000
DIM = 16


@pytest.mark.parametrize("score", [0.9, 0.0, -0.9])
def test_an_older_memory_never_ranks_above_an_equal_newer_one(score: float) -> None:
    hits = [{"id": i, "score": score, "timestamp_ms": NOW - i * HOUR} for i in (3, 1, 2)]
    decayed = [h["decayed_score"] for h in apply_decay(hits, NOW, lambda_from_half_life(HOUR))]
    assert decayed == sorted(decayed, reverse=True)
    if score:
        assert [h["id"] for h in hits] == [1, 2, 3]


def test_the_age_limit_is_where_the_scores_cross() -> None:
    lam = lambda_from_half_life(HOUR)
    for s, kth in ((0.9, 0.3), (0.9, 1e-200), (-0.2, -0.7), (-5.0, -40.0)):
        age = oldest_age_that_can_win(s, kth, lam)
        assert decay_score(s, age * 0.999, lam) > kth > decay_score(s, age * 1.001, lam)
    assert oldest_age_that_can_win(0.3, 0.3, lam) == 0
    assert oldest_age_that_can_win(-0.5, 0.1, lam) == 0
    for s, kth in ((0.5, 0.0), (0.0, -0.1), (0.5, float("-inf")), (0.9, 0.9e-307)):
        assert oldest_age_that_can_win(s, kth, lam) == float("inf")


@pytest.mark.parametrize("distance", ["cosine", "dot", "euclidean"])
@pytest.mark.parametrize("days", [0.01, 1, 400])
def test_matches_brute_force(distance: str, days: float) -> None:
    rng = np.random.default_rng(int(days * 100))
    n, lam = 1500, lambda_from_half_life(HOUR)
    vectors, points = rng.normal(size=(n, DIM)), rng.random((n, 3))
    times = NOW - rng.integers(0, int(days * 24 * HOUR), n)
    client = LocalVestigeClient(vector_size=DIM, distance=distance, decay_lambda=lam)
    ids = client.insert_batch(
        [
            WorldState(x=p[0], y=p[1], z=p[2], timestamp_ms=int(t), vector=v.tolist(), scene_id="s")
            for p, t, v in zip(points.tolist(), times, vectors, strict=True)
        ]
    )
    for trial in range(12):
        q = vectors[rng.integers(n)] + rng.normal(size=DIM) * 0.3
        if distance == "euclidean":
            sims = -np.linalg.norm(vectors - q, axis=1)
        else:
            sims = vectors @ q
            if distance == "cosine":
                sims = sims / np.linalg.norm(vectors, axis=1) / np.linalg.norm(q)
        inside = np.ones(n, dtype=bool)
        box = window = None
        if trial % 3 == 1:
            box = {"x_max": 0.4}
            inside = points[:, 0] <= 0.4
        if trial % 3 == 2:
            window = (int(np.quantile(times, 0.2)), int(np.quantile(times, 0.8)))
            inside = (times >= window[0]) & (times <= window[1])
        truth = np.array(
            [
                decay_score(s, NOW - t, lam)
                for s, t in zip(sims.tolist(), times.tolist(), strict=True)
            ]
        )
        best = sorted(np.flatnonzero(inside), key=lambda i: (-truth[i], -sims[i]))[:10]
        with patch("vestige.local_client.time.time", return_value=NOW / 1000):
            got = client.query(q.tolist(), spatial_bounds=box, time_window_ms=window, limit=10)
        assert [s.id for s in got] == [ids[i] for i in best]


def test_matches_brute_force_across_raw_memories_and_summaries() -> None:
    rng = np.random.default_rng(3)
    lam = lambda_from_half_life(60_000)
    client = LocalVestigeClient(
        vector_size=DIM,
        epoch_size_ms=5_000,
        decay_lambda=lam,
        consolidation_policy=ConsolidationPolicy(raw_window_epochs=20, summary_epoch_ratio=4),
    )
    vectors = rng.normal(size=(600, DIM))
    with patch("vestige.local_client.time.time", return_value=NOW / 1000):
        client.insert_batch(
            [
                WorldState(
                    x=0.5,
                    y=0.5,
                    z=0.5,
                    timestamp_ms=NOW - 1_000 * i,
                    vector=v.tolist(),
                    scene_id="s",
                )
                for i, v in enumerate(vectors)
            ]
        )
        stored = {
            name: client._store.scroll(collection=name, limit=10_000)
            for name in (client._data_collection, client._summary_collection)
        }
        assert all(stored.values())
        for _ in range(10):
            q = rng.normal(size=DIM)
            truth = {}
            for point in (p for points in stored.values() for p in points):
                v = np.asarray(point["vector"])
                sim = float(v @ q / np.linalg.norm(v) / np.linalg.norm(q))
                truth[point["id"]] = decay_score(sim, NOW - point["payload"]["timestamp_ms"], lam)
            got = client.query(q.tolist(), limit=10)
            assert [s.id for s in got] == sorted(truth, key=lambda i: -truth[i])[:10]
