# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The robot's memory kept in Vestige itself. It must give the same ledger as the plain one."""

from __future__ import annotations

import hashlib

import numpy as np

from benchmarks.kitchen.robot import Map, Memory
from vestige import LocalVestigeClient, WorldState

DIM = 64
EPOCH_MS = 1_700_000_000_000  # the engine wants clock times; the recording starts here


def class_vector(cls: str) -> list[float]:
    """A fixed random direction per class: a stand-in for an embedding, not a semantic one."""
    seed = int.from_bytes(hashlib.sha256(cls.encode()).digest()[:8], "big")
    v = np.random.default_rng(seed).normal(size=DIM)
    return (v / np.linalg.norm(v)).tolist()


class VestigeMemory(Memory):
    """Every event is a memory in the engine, and every recall is a vector search."""

    def __init__(self, world: Map) -> None:
        super().__init__(len(world.places))
        low, high = world.spots.min(0), world.spots.max(0)
        self._spots = (world.spots - low) / np.maximum(high - low, 1e-9)
        self.client = LocalVestigeClient(vector_size=DIM)
        self.events = 0

    def _write(self, cls: str, place: int, t: float, came: bool) -> None:
        x, y, z = (float(v) for v in self._spots[place])
        self.client.insert(
            WorldState(
                x=x,
                y=y,
                z=z,
                timestamp_ms=EPOCH_MS + round(t * 1000),
                vector=class_vector(cls),
                metadata={"place": place, "came": came, "order": self.events},
            )
        )
        self.events += 1

    def came(self, cls: str, place: int, t: float) -> None:
        self._write(cls, place, t, came=True)

    def left(self, cls: str, place: int, t: float) -> None:
        self._write(cls, place, t, came=False)

    def recall(self, cls: str) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.looked)
        there, stays, last = np.zeros(n), np.zeros(n), np.full(n, -1)
        limit = 64
        while True:
            hits = self.client.query_scored(class_vector(cls), limit=limit)
            same = [h.state for h in hits if h.score > 0.999]
            if len(same) < limit or len(hits) < limit:
                break
            limit *= 4
        for event in (s.metadata for s in same):
            place = event["place"]
            stays[place] += event["came"]
            if event["order"] > last[place]:
                last[place], there[place] = event["order"], float(event["came"])
        return there, stays
