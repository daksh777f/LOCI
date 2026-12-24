# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""A spatial box must return the same memories with and without Hilbert buckets."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest

from vestige import LocalVestigeClient, VestigeClient, WorldState
from vestige.local_client import _state_to_payload

DIM = 8


def _states(rng: np.random.Generator, n: int) -> list[WorldState]:
    return [
        WorldState(
            x=float(p[0]),
            y=float(p[1]),
            z=float(p[2]),
            timestamp_ms=int(t),
            vector=v.tolist(),
            scene_id="s",
        )
        for p, t, v in zip(
            rng.random((n, 3)), rng.integers(0, 60_000, n), rng.normal(size=(n, DIM)), strict=True
        )
    ]


@pytest.mark.parametrize("mode", ["range", "hilbert"])
def test_box_and_window_match_brute_force(mode: str) -> None:
    rng = np.random.default_rng(7)
    states = _states(rng, 400)
    client = LocalVestigeClient(vector_size=DIM, decay_lambda=0.0, spatial_index=mode)
    ids = client.insert_batch(states)
    vectors = np.array([s.vector for s in states])
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    for _ in range(20):
        lo, size = rng.random(3) * 0.7, 0.1 + rng.random() * 0.4
        t0 = int(rng.integers(0, 40_000))
        box = {
            f"{a}_{end}": float(lo[i] + (end == "max") * size)
            for i, a in enumerate("xyz")
            for end in ("min", "max")
        }
        q = rng.normal(size=DIM)
        inside = [
            i
            for i, s in enumerate(states)
            if all(lo[k] <= c <= lo[k] + size for k, c in enumerate((s.x, s.y, s.z)))
            and t0 <= s.timestamp_ms <= t0 + 20_000
        ]
        best = sorted(inside, key=lambda i: -float(unit[i] @ q))[:5]
        got = client.query(
            q.tolist(), spatial_bounds=box, time_window_ms=(t0, t0 + 20_000), limit=5
        )
        assert [s.id for s in got] == [ids[i] for i in best]


def test_summary_inside_the_box_is_found_behind_many_closer_ones_outside() -> None:
    client = LocalVestigeClient(vector_size=2, decay_lambda=0.0)
    client._ensure_data_collection()
    client._ensure_summary_collection()

    def point(x: float, vector: list[float]) -> dict:
        state = WorldState(x=x, y=0.5, z=0.5, timestamp_ms=1, vector=vector, scene_id="s")
        return {"id": str(uuid.uuid4()), "vector": vector, "payload": _state_to_payload(state, {})}

    outside = [point(0.9, [1.0, 0.0]) for _ in range(50)]
    client.store.upsert(client._summary_collection, [*outside, point(0.1, [0.6, 0.8])])
    got = client.query([1.0, 0.0], spatial_bounds={"x_min": 0.0, "x_max": 0.2}, limit=1)
    assert [s.x for s in got] == [0.1]


def test_collection_of_an_older_version_gets_the_missing_indexes() -> None:
    client = VestigeClient(qdrant_url="http://fake:6333", vector_size=DIM)
    qdrant = client._qdrant = MagicMock()  # get_collection succeeds: the collection exists
    client._ensure_data_collection()
    qdrant.create_collection.assert_not_called()
    fields = [c.kwargs["field_name"] for c in qdrant.create_payload_index.call_args_list]
    assert fields == ["x", "y", "z"]


def test_mode_is_checked() -> None:
    with pytest.raises(ValueError, match="spatial_index"):
        LocalVestigeClient(vector_size=DIM, spatial_index="octree")
    with pytest.raises(ValueError, match="adaptive"):
        LocalVestigeClient(vector_size=DIM, spatial_index="range", adaptive=True)
    assert LocalVestigeClient(vector_size=DIM, adaptive=True)._spatial_index == "hilbert"
