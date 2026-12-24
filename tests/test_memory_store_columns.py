# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The array store must agree with a plain Python scan after any mix of operations."""

from __future__ import annotations

import random

import numpy as np
import pytest

from vestige.backends.memory import MemoryStore, _matches

DIM = 4
FILTERS = [
    None,
    {"t": {"gte": 200, "lte": 700}},
    {"t": {"lt": 500}, "scene": "b"},
    {"t": {"gt": 100, "lt": 900}, "tag": {"any": ["u", None]}},
    {"scene": {"any": []}},
    {"scene": None},
    {"big": {"gte": 2**60}},
    {"list": [1]},
    {"text": {"gte": "k"}},
    {"nothing": 3},
]


def _payload(rng: random.Random) -> dict:
    payload = {
        "t": rng.randrange(1000),
        "scene": rng.choice(["a", "b", "c"]),
        "big": rng.choice([2**60, 2**60 + 1, 5]),
        "list": [rng.randrange(3)],
        "text": rng.choice(["a", "z"]),
        "tag": rng.choice(["u", "v", None]),
    }
    for key in ("t", "scene", "tag"):
        if rng.random() < 0.1:
            del payload[key]
    return payload


def _score(distance: str, query: np.ndarray, vector: list[float]) -> float:
    v = np.asarray(vector)
    if distance == "euclidean":
        return -float(np.linalg.norm(v - query))
    dot = float(v @ query)
    return dot if distance == "dot" else dot / float(np.linalg.norm(v) * np.linalg.norm(query))


@pytest.mark.parametrize("distance", ["cosine", "dot", "euclidean"])
@pytest.mark.parametrize("seed", range(4))
def test_random_operations_match_a_plain_scan(distance: str, seed: int) -> None:
    rng, nprng = random.Random(seed), np.random.default_rng(seed)
    store, model = MemoryStore(), {}
    store.create_collection("c", DIM, distance)
    for step in range(150):
        action = rng.random()
        if action < 0.6 or not model:
            points = []
            for _ in range(rng.randrange(1, 9)):
                pid = f"p{rng.randrange(600)}"
                points.append(
                    {"id": pid, "vector": nprng.normal(size=DIM).tolist(), "payload": _payload(rng)}
                )
            store.upsert("c", points)
            model.update({p["id"]: (p["vector"], dict(p["payload"])) for p in points})
        elif action < 0.75:
            pid, patch = rng.choice(list(model)), {"t": rng.randrange(1000), "scene": "b"}
            store.set_payload("c", pid, patch)
            model[pid][1].update(patch)
        elif action < 0.9:
            gone = rng.sample(list(model), min(len(model), 12))
            assert store.delete_points("c", [*gone, gone[0], "unknown"]) == len(gone)
            for pid in gone:
                del model[pid]
        else:
            lo = rng.randrange(1000)
            gone = [p for p, (_, pay) in model.items() if lo <= pay.get("t", -1) < lo + 200]
            assert store.delete_points_in_time_range("c", lo, lo + 200, field="t") == len(gone)
            for pid in gone:
                del model[pid]
        if step % 10:
            continue
        assert store.collection_count("c") == len(model)
        for flt in FILTERS:
            want = [p for p, (_, pay) in model.items() if not flt or _matches(pay, flt)]
            assert [h["id"] for h in store.scroll("c", flt, limit=9999)] == want
            q = nprng.normal(size=DIM)
            scores = {p: _score(distance, q, model[p][0]) for p in want}
            hits = store.search("c", q.tolist(), 7, flt)
            assert [h["id"] for h in hits] == sorted(want, key=lambda p: -scores[p])[:7]
            for h in hits:
                assert h["score"] == pytest.approx(scores[h["id"]])
                assert (h["vector"], h["payload"]) == model[h["id"]]
            times = {p: model[p][1]["t"] for p in want if "t" in model[p][1]}
            latest = store.latest_id("c", flt or {}, "t")
            assert (latest is None) == (not times)
            assert latest is None or times[latest] == max(times.values())


def test_results_are_copies() -> None:
    store = MemoryStore()
    store.create_collection("c", 2)
    payload = {"m": {"k": [1]}}
    store.upsert("c", [{"id": "a", "vector": [1.0, 0.0], "payload": payload}])
    payload["m"]["k"].append(2)
    hit = store.search("c", [1.0, 0.0])[0]
    hit["payload"]["m"]["k"].append(3)
    hit["vector"][0] = 9.0
    again = store.retrieve("c", ["a"])[0]
    assert (again["vector"], again["payload"]) == ([1.0, 0.0], {"m": {"k": [1]}})
