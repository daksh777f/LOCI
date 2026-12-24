# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The server clients against a real Qdrant server.

Skipped unless VESTIGE_LIVE_QDRANT_URL is set, for example to a container:

    docker run -p 6333:6333 qdrant/qdrant:v1.18.3
    VESTIGE_LIVE_QDRANT_URL=http://localhost:6333 pytest tests/test_live_server.py
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections.abc import Iterator
from unittest.mock import patch

import numpy as np
import pytest
from qdrant_client import QdrantClient

from vestige import AsyncVestigeClient, LocalVestigeClient, Presence, VestigeClient, WorldState
from vestige.temporal.decay import decay_score, lambda_from_half_life

URL = os.environ.get("VESTIGE_LIVE_QDRANT_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="needs a live Qdrant server")

DIM, N, HOUR = 16, 400, 3_600_000
BOX = {"x_min": 0.2, "x_max": 0.7, "y_min": 0.1, "y_max": 0.8}


@pytest.fixture
def prefix() -> Iterator[str]:
    name = f"t{uuid.uuid4().hex[:8]}_"
    yield name
    admin = QdrantClient(url=URL)
    for c in admin.get_collections().collections:
        if c.name.startswith(name):
            admin.delete_collection(c.name)
    admin.close()


def make_states(now: int) -> list[WorldState]:
    rng = np.random.default_rng(1)
    return [
        WorldState(
            x=float(p[0]),
            y=float(p[1]),
            z=float(p[2]),
            timestamp_ms=now - int(age),
            vector=v.tolist(),
            scene_id="s",
        )
        for p, age, v in zip(
            rng.random((N, 3)),
            rng.integers(0, 24 * HOUR, N),
            rng.normal(size=(N, DIM)),
            strict=True,
        )
    ]


def true_top(
    states: list[WorldState], ids: list[str], q: np.ndarray, now: int, lam: float, distance: str
) -> list[str]:
    score = {}
    for s, i in zip(states, ids, strict=True):
        if not (0.2 <= s.x <= 0.7 and 0.1 <= s.y <= 0.8):
            continue
        v = np.asarray(s.vector)
        if distance == "euclidean":
            sim = -float(np.linalg.norm(v - q))
        else:
            sim = float(v @ q / np.linalg.norm(v) / np.linalg.norm(q))
        score[i] = decay_score(sim, max(0, now - s.timestamp_ms), lam)
    return sorted(score, key=lambda i: -score[i])[:10]


@pytest.mark.parametrize("distance", ["cosine", "euclidean"])
@pytest.mark.parametrize("mode", ["range", "hilbert"])
@pytest.mark.parametrize("half_life", [0, HOUR])
def test_queries_match_brute_force(prefix: str, distance: str, mode: str, half_life: int) -> None:
    now = int(time.time() * 1000)
    lam = lambda_from_half_life(half_life) if half_life else 0.0
    states = make_states(now)
    client = VestigeClient(
        URL,
        vector_size=DIM,
        distance=distance,
        spatial_index=mode,
        decay_lambda=lam,
        collection_prefix=prefix,
    )
    ids = client.insert_batch(states)

    async def ask(q: list[float]) -> list[str]:
        other = AsyncVestigeClient(
            URL,
            vector_size=DIM,
            distance=distance,
            spatial_index=mode,
            decay_lambda=lam,
            collection_prefix=prefix,
        )
        try:
            return [s.id for s in await other.query(q, spatial_bounds=BOX, limit=10)]
        finally:
            await other.close()

    rng = np.random.default_rng(2)
    for _ in range(4):
        q = rng.normal(size=DIM)
        want = true_top(states, ids, q, now, lam, distance)
        got = [s.id for s in client.query(q.tolist(), spatial_bounds=BOX, limit=10)]
        assert got == want
        assert asyncio.run(ask(q.tolist())) == want
    client.close()


def test_insert_asks_the_server_for_one_point(prefix: str) -> None:
    """The ordered lookup must work on a real server, not fall back in silence."""
    now = int(time.time() * 1000)
    client = VestigeClient(URL, vector_size=DIM, collection_prefix=prefix)
    ids = client.insert_batch(make_states(now)[:50])
    newest = max(client.query([0.0] * (DIM - 1) + [1.0], limit=50), key=lambda s: s.timestamp_ms)
    with patch.object(client, "_scroll_all", side_effect=AssertionError("fell back")):
        assert client._find_latest_predecessor("s", now + 1) == newest.id
    assert newest.id in ids
    client.close()

    async def ask() -> str | None:
        other = AsyncVestigeClient(URL, vector_size=DIM, collection_prefix=prefix)
        try:
            with patch.object(other, "_scroll_all", side_effect=AssertionError("fell back")):
                return await other._find_latest_predecessor("s", now + 1)
        finally:
            await other.close()

    assert asyncio.run(ask()) == newest.id


def test_an_older_collection_gets_the_position_indexes(prefix: str) -> None:
    now = int(time.time() * 1000)
    first = VestigeClient(URL, vector_size=DIM, collection_prefix=prefix)
    first.insert_batch(make_states(now)[:20])
    admin = QdrantClient(url=URL)
    name = first._data_collection
    for axis in "xyz":
        admin.delete_payload_index(name, axis, wait=True)
    assert "x" not in admin.get_collection(name).payload_schema
    first.close()

    again = VestigeClient(URL, vector_size=DIM, collection_prefix=prefix)
    again.insert(make_states(now)[21])
    assert {"x", "y", "z"} <= set(admin.get_collection(name).payload_schema)
    again.close()
    admin.close()


@pytest.mark.parametrize("mode", ["range", "hilbert"])
def test_presence_believes_the_same_as_in_memory(prefix: str, mode: str) -> None:
    def server(name: str) -> VestigeClient:
        return VestigeClient(
            URL, vector_size=DIM, spatial_index=mode, collection_prefix=prefix + name
        )

    live = Presence(server("seen_"), server("looks_"))
    local = Presence(LocalVestigeClient(vector_size=DIM), LocalVestigeClient(vector_size=DIM))
    rng = np.random.default_rng(2)
    spots, things = rng.random((4, 3)), np.eye(DIM)[:3]
    t = int(time.time() * 1000) - 24 * HOUR
    for _ in range(60):
        t += int(rng.choice([5_000, HOUR]))
        x, y, z = (float(v) for v in spots[rng.integers(4)])
        thing = things[rng.integers(3)].tolist()
        event = rng.choice(["saw", "looked", "gone"], p=[0.4, 0.5, 0.1])
        for memory in (live, local):
            if event == "saw":
                memory.saw(WorldState(x=x, y=y, z=z, timestamp_ms=t, vector=thing))
            elif event == "looked":
                memory.looked(x, y, z, t, DIM)
            else:
                memory.gone(x, y, z, t, thing)
    seen = 0
    for thing in things:
        a, b = (m.where(thing.tolist()) for m in (live, local))
        assert [i.state.timestamp_ms for i in a] == [i.state.timestamp_ms for i in b]
        assert [i.belief for i in a] == pytest.approx([i.belief for i in b])
        seen += len(a)
    assert seen > 3
