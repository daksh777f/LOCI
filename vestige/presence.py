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

:func:`belief` weighs the reasons why a look may not show a thing: the look missed it, the thing
left unseen, or the sighting was false. :class:`Rates` holds how often each happens. Real detectors
tend to miss the same thing again and again (H2 in docs/ABSENCE_RESULTS.md), so there is one more
reason, ``blind``: hidden for a whole visit.

Known limits: :meth:`Presence.gone` ends the belief completely, which is wrong when two alike things
lie at one spot or when the thing was named wrongly. :meth:`Presence.where` reads all matching
sightings and looks, so it slows down as they grow.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from vestige.client import VestigeClient
from vestige.local_client import LocalVestigeClient
from vestige.schema import WorldState

Client = LocalVestigeClient | VestigeClient

_END_MS = 253_402_300_799_000  # the last second of the year 9999


@dataclass(frozen=True)
class Rates:
    """Why a look may not show a thing. Measure these for your own detector and place."""

    blind: float = 0.0
    """The thing is hidden from every look of a visit. Off. A simple model: it does not
    use that a thing that was just detected is not hidden. In my detector study
    D-FINE never detected 7.6 % of well-seen things in a visit (absence.json)."""
    miss: float = 0.42
    """One look misses a thing that is not hidden. D-FINE, per frame (absence_why_missed.json)."""
    wrong: float = 0.05
    """The sighting itself was false, for example a wrong name. A choice, not a measurement."""
    leave_visit: float = 0.06
    """It left unseen between two visits. Two kitchens: 3.4 % and 8.5 % (memory_test_leave.json)."""
    leave_look: float = 0.003
    """It left unseen between two looks of one visit. A choice, not a measurement."""

    def __post_init__(self) -> None:
        rates = (self.blind, self.miss, self.wrong, self.leave_visit, self.leave_look)
        if not all(0 <= r < 1 for r in rates):
            raise ValueError("every rate must be in [0, 1)")


def belief(visits: Sequence[int], rates: Rates = Rates()) -> float:  # noqa: B008
    """Chance that a thing is still there.

    *visits* holds the number of looks without it, for each visit since it was last seen. The first
    entry is the visit of the last sighting.
    """
    gone = rates.wrong
    visible, hidden = (1 - gone) * (1 - rates.blind), (1 - gone) * rates.blind
    for i, looks in enumerate(visits):
        if i:
            there = visible + hidden
            gone += there * rates.leave_visit
            there *= 1 - rates.leave_visit
            visible, hidden = there * (1 - rates.blind), there * rates.blind
        for _ in range(min(looks, 200)):
            gone += (visible + hidden) * rates.leave_look
            visible *= (1 - rates.leave_look) * rates.miss
            hidden *= 1 - rates.leave_look
        total = visible + hidden + gone
        if not total:
            return 0.0
        visible, hidden, gone = visible / total, hidden / total, gone / total
    return visible + hidden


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
        rates: How often the detector misses things and how often things leave.
        visit_gap_ms: A pause between looks at a spot that starts a new visit.
        same: Similarity from which two vectors are the same thing. Needs cosine distance.
        radius: Two positions closer than this on every axis are the same spot.
    """

    def __init__(
        self,
        sightings: Client,
        looks: Client,
        *,
        rates: Rates = Rates(),  # noqa: B008
        visit_gap_ms: int = 30 * 60 * 1000,
        same: float = 0.9,
        radius: float = 0.02,
    ) -> None:
        if sightings is looks:
            raise ValueError("sightings and looks need two clients")
        self.sightings, self.looks = sightings, looks
        self.rates, self.visit_gap_ms = rates, visit_gap_ms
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
        return belief(visits, self.rates)
