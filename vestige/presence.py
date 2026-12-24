# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Remember looks as well as sightings, so that a thing can stop being believed.

A client stores what was seen. It has no record of "I looked there and it was not there", so an old
sighting stays the answer for ever. :class:`Presence` keeps the looks in a second client::

    memory = Presence(LocalVestigeClient(vector_size=512), LocalVestigeClient(vector_size=512))
    memory.saw(WorldState(x=0.2, y=0.4, z=0.5, timestamp_ms=t0, vector=cup))
    memory.looked(0.2, 0.4, 0.5, t1, vector_size=512)  # a look that did not show the cup
    memory.where(cup)                                  # still there, with less belief
    memory.gone(0.2, 0.4, 0.5, t2, cup)                # somebody was seen taking it
    memory.where(cup)                                  # []

A detector that misses a thing once tends to miss it again. Looks of one visit are therefore not
separate proofs (H2 in docs/ABSENCE_RESULTS.md). :func:`chance_of_misses` says how likely it is to
miss a thing that is there: in some visits it stays hidden from every look, in the others each look
misses it with a chance of its own. Many misses in one visit can never outweigh the first kind.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from vestige.client import VestigeClient
from vestige.local_client import LocalVestigeClient
from vestige.schema import WorldState

Client = LocalVestigeClient | VestigeClient

BLIND = 0.076
"""Share of visits in which a well-seen thing was never detected: D-FINE in absence.json."""
MISS = 0.42
"""Share of single frames without a detection, in the same cases: one minus 57.8 %."""
SURE = 0.95
"""Belief right after a sighting. A choice, not a measurement."""
_END_MS = 253_402_300_799_000  # the last second of the year 9999


def chance_of_misses(looks: int, seen_this_visit: bool, blind: float, miss: float) -> float:
    """Chance that *looks* looks in one visit all miss a thing that is there."""
    if looks == 0:
        return 1.0
    fresh = miss**looks
    return fresh if seen_this_visit else blind + (1 - blind) * fresh


def belief(visits: Sequence[int], blind: float = BLIND, miss: float = MISS) -> float:
    """Chance that a thing is still there.

    *visits* holds the looks without it: first those later in the visit in which it was last seen,
    then those of each visit after that.
    """
    there = SURE
    for i, looks in enumerate(visits):
        there *= chance_of_misses(looks, i == 0, blind, miss)
    return there / (there + 1 - SURE)


@dataclass(frozen=True)
class Believed:
    """The last sighting at a spot and the chance that the thing is still there."""

    state: WorldState
    belief: float


class Presence:
    """What is believed to be where, from sightings and looks.

    Args:
        sightings: Client for the things that were seen.
        looks: Another client, or another collection, with the same vector size.
        blind: Chance that a thing stays hidden from every look of a visit.
        miss: Chance that one look misses a thing that is not hidden in that visit.
        visit_gap_ms: A pause between looks at a spot that starts a new visit.
        same: Similarity from which two vectors are the same thing. Needs cosine distance.
        radius: Two positions closer than this on every axis are the same spot.
    """

    def __init__(
        self,
        sightings: Client,
        looks: Client,
        *,
        blind: float = BLIND,
        miss: float = MISS,
        visit_gap_ms: int = 30 * 60 * 1000,
        same: float = 0.9,
        radius: float = 0.02,
    ) -> None:
        if sightings is looks:
            raise ValueError("sightings and looks need two clients")
        if not (0 <= blind < 1 and 0 < miss < 1):
            raise ValueError("blind must be in [0, 1) and miss in (0, 1)")
        self.sightings, self.looks = sightings, looks
        self.blind, self.miss, self.visit_gap_ms = blind, miss, visit_gap_ms
        self.same, self.radius = same, radius

    def saw(self, state: WorldState) -> str:
        """A thing was seen at a position."""
        return self.sightings.insert(state)

    def looked(self, x: float, y: float, z: float, timestamp_ms: int, vector_size: int) -> None:
        """The robot looked at this spot. Report what it saw with :meth:`saw`, at the same time."""
        self._look(x, y, z, timestamp_ms, [1.0] * vector_size, gone=False)

    def gone(self, x: float, y: float, z: float, timestamp_ms: int, vector: list[float]) -> None:
        """This thing was seen leaving the spot. One such event ends the belief."""
        self._look(x, y, z, timestamp_ms, vector, gone=True)

    def _look(
        self, x: float, y: float, z: float, timestamp_ms: int, vector: list[float], gone: bool
    ) -> None:
        self.looks.insert(
            WorldState(
                x=x,
                y=y,
                z=z,
                timestamp_ms=timestamp_ms,
                vector=vector,
                metadata={"gone": gone},
            )
        )

    def where(self, vector: list[float]) -> list[Believed]:
        """Every spot where the thing may still be, the most believed first."""
        spots: list[WorldState] = []
        found = self._all(self.sightings, vector, self.same)
        for state in sorted(found, key=lambda s: -s.timestamp_ms):
            if not any(self._near(state, s) for s in spots):
                spots.append(state)
        out = [Believed(s, self._belief(s, vector)) for s in spots]
        return sorted((b for b in out if b.belief > 0), key=lambda b: -b.belief)

    def _near(self, a: WorldState, b: WorldState) -> bool:
        return max(abs(a.x - b.x), abs(a.y - b.y), abs(a.z - b.z)) <= self.radius

    @staticmethod
    def _all(
        client: Client,
        vector: list[float],
        score: float,
        box: dict | None = None,
        window: tuple[int, int] | None = None,
    ) -> list[WorldState]:
        """All matches, not only the best few: the newest one may not be among those."""
        limit = 64
        while True:
            hits = client.query_scored(vector, box, window, limit=limit)
            if len(hits) < limit or hits[-1].score < score:
                return [h.state for h in hits if h.score >= score]
            limit *= 4

    def _belief(self, seen: WorldState, vector: list[float]) -> float:
        box = {}
        for axis in "xyz":
            at = getattr(seen, axis)
            box[f"{axis}_min"] = max(0.0, at - self.radius)
            box[f"{axis}_max"] = min(1.0, at + self.radius)
        later = (seen.timestamp_ms + 1, _END_MS)
        if any(s.metadata["gone"] for s in self._all(self.looks, vector, self.same, box, later)):
            return 0.0
        looks = self._all(self.looks, [1.0] * len(vector), 0.999, box, later)
        visits, last = [0], seen.timestamp_ms
        for t in sorted(s.timestamp_ms for s in looks if not s.metadata["gone"]):
            if t - last > self.visit_gap_ms:
                visits.append(0)
            visits[-1] += 1
            last = t
        return belief(visits, self.blind, self.miss)
