# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""A box query on the edge store uses range conditions only and returns the exact top-k."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("qdrant_edge")

from vestige.edge import EdgeMemoryStore, Memory  # noqa: E402

DIM = 16
BOX = {"x_min": 0.25, "x_max": 0.5, "y_min": 0.1, "y_max": 0.6, "z_min": 0.0, "z_max": 0.5}


@pytest.fixture
def store(tmp_path):
    s = EdgeMemoryStore(tmp_path / "edge", DIM, "robot-a")
    yield s
    s.close()


def test_box_and_window_match_brute_force(store):
    rng = np.random.default_rng(0)
    pos = rng.random((300, 3))
    vec = rng.normal(size=(300, DIM))
    for i, (p, v) in enumerate(zip(pos, vec, strict=True)):
        store.put(
            Memory(key=f"m{i}", vector=v.tolist(), x=p[0], y=p[1], z=p[2], timestamp_ms=1_000 + i)
        )
    lo = np.array([BOX["x_min"], BOX["y_min"], BOX["z_min"]])
    hi = np.array([BOX["x_max"], BOX["y_max"], BOX["z_max"]])
    inside = ((pos >= lo) & (pos <= hi)).all(1) & (np.arange(300) >= 50)
    query = rng.normal(size=DIM)
    score = vec @ query / np.linalg.norm(vec, axis=1)
    want = [f"m{i}" for i in np.argsort(-np.where(inside, score, -np.inf))[:5]]

    hits = store.search(vector=query.tolist(), bounds=BOX, time_window_ms=(1_050, 9_999), limit=5)

    assert inside.sum() > 5
    assert [h.payload["key"] for h in hits] == want


def test_box_edges_are_included(store):
    for key, x in (("low", 0.25), ("high", 0.5), ("out", 0.51)):
        store.put(Memory(key=key, vector=[1.0] * DIM, x=x, y=0.3, z=0.0, timestamp_ms=1_000))
    hits = store.search(vector=[1.0] * DIM, bounds=BOX, limit=5)
    assert {h.payload["key"] for h in hits} == {"low", "high"}


def test_filter_has_no_hilbert_condition(store):
    keys = {c.key for c in store._filter(BOX, (0, 1)).must}
    assert keys == {"x", "y", "z", "timestamp_ms"}
