# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The memories under test. To enter another one, write the four methods of :class:`System`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from benchmarks.kitchen.engine import DIM, EPOCH_MS, class_vector
from vestige import LocalVestigeClient, Presence, WorldState
from vestige.presence import Rates, belief


class System(Protocol):
    """What a memory is told, and the one question it must answer. Times are in seconds."""

    def saw(self, cls: str, place: int, t: float) -> None:
        """Somebody put a thing down there."""

    def took(self, cls: str, place: int, t: float) -> None:
        """Somebody took a thing away from there."""

    def looked(self, place: int, t: float, found: set[str]) -> None:
        """The robot looked at a place and saw these things, and no others."""

    def where(self, cls: str, t: float) -> np.ndarray:
        """For each place, from 0 to 1: is it there?"""


class ForgetsAtOnce:
    """Believes the last look at each place."""

    def __init__(self, spots: np.ndarray) -> None:
        self.content: list[set[str]] = [set() for _ in spots]

    def saw(self, cls: str, place: int, t: float) -> None:
        self.content[place].add(cls)

    def took(self, cls: str, place: int, t: float) -> None:
        self.content[place].discard(cls)

    def looked(self, place: int, t: float, found: set[str]) -> None:
        self.content[place] = set(found)

    def where(self, cls: str, t: float) -> np.ndarray:
        return np.array([float(cls in c) for c in self.content])


class Newest:
    """Believes the newest sighting. A look that finds nothing changes nothing."""

    def __init__(self, spots: np.ndarray) -> None:
        self.n = len(spots)
        self.seen: dict[str, dict[int, float]] = {}

    def saw(self, cls: str, place: int, t: float) -> None:
        self.seen.setdefault(cls, {})[place] = t

    def took(self, cls: str, place: int, t: float) -> None:
        self.seen.get(cls, {}).pop(place, None)

    def looked(self, place: int, t: float, found: set[str]) -> None:
        for cls in found:
            self.saw(cls, place, t)

    def where(self, cls: str, t: float) -> np.ndarray:
        out = np.zeros(self.n)
        if seen := self.seen.get(cls):
            out[max(seen, key=lambda p: (seen[p], -p))] = 1.0
        return out


class Strikes:
    """Forgets a place after *k* looks in a row without the thing."""

    def __init__(self, spots: np.ndarray, k: int = 3) -> None:
        self.n, self.k = len(spots), k
        self.missed: list[dict[str, int]] = [{} for _ in spots]

    def saw(self, cls: str, place: int, t: float) -> None:
        self.missed[place][cls] = 0

    def took(self, cls: str, place: int, t: float) -> None:
        self.missed[place].pop(cls, None)

    def looked(self, place: int, t: float, found: set[str]) -> None:
        old = self.missed[place]
        kept = {c: k + 1 for c, k in old.items() if c not in found and k + 1 < self.k}
        self.missed[place] = kept | dict.fromkeys(found, 0)

    def where(self, cls: str, t: float) -> np.ndarray:
        return np.array([float(cls in m) for m in self.missed])


class Doubt:
    """Bayes' rule with known error rates. It takes every look as fresh evidence."""

    def __init__(self, spots: np.ndarray, miss: float, confuse: float) -> None:
        self.n = len(spots)
        self.miss, self.confuse = max(miss, 0.02), confuse
        self.belief: dict[str, np.ndarray] = {}

    def _of(self, cls: str) -> np.ndarray:
        return self.belief.setdefault(cls, np.zeros(self.n))

    def saw(self, cls: str, place: int, t: float) -> None:
        b = self._of(cls)
        b[place] = max(b[place], 1 - self.confuse)

    def took(self, cls: str, place: int, t: float) -> None:
        self._of(cls)[place] *= 0.3

    def looked(self, place: int, t: float, found: set[str]) -> None:
        for cls, b in self.belief.items():
            if cls not in found:
                b[place] = b[place] * self.miss / (b[place] * self.miss + 1 - b[place])
        for cls in found:
            b = self._of(cls)
            before = max(b[place], 0.3)
            right = before * (1 - self.miss) * (1 - self.confuse)
            b[place] = right / (right + (1 - before) * self.confuse * 0.05 + 1e-9)

    def where(self, cls: str, t: float) -> np.ndarray:
        return self._of(cls).copy()


class VestigeToday:
    """Vestige as it is: it stores sightings, and has no call for "I looked and it was not there".

    *newest* takes the newest of the best matches. Without it, all of them count the same, as in
    a vector store that ignores time.
    """

    def __init__(self, spots: np.ndarray, newest: bool = True) -> None:
        low, high = spots.min(0), spots.max(0)
        self.spots = (spots - low) / np.maximum(high - low, 1e-9)
        self.newest = newest
        self.client = LocalVestigeClient(vector_size=DIM)
        self.last: dict[tuple[str, int], float] = {}
        self.order = 0

    def saw(self, cls: str, place: int, t: float) -> None:
        x, y, z = (float(v) for v in self.spots[place])
        self.client.insert(
            WorldState(
                x=x,
                y=y,
                z=z,
                timestamp_ms=EPOCH_MS + round(t * 1000),
                vector=class_vector(cls),
                metadata={"place": place, "order": self.order},
            )
        )
        self.order += 1

    def took(self, cls: str, place: int, t: float) -> None:
        pass

    def looked(self, place: int, t: float, found: set[str]) -> None:
        for cls in sorted(found):
            if (
                t - self.last.get((cls, place), -1e9) > LONG_LOOK_S
            ):  # not every frame of one long look
                self.saw(cls, place, t)
                self.last[cls, place] = t

    def where(self, cls: str, t: float) -> np.ndarray:
        out = np.zeros(len(self.spots))
        same = Presence._all(self.client, class_vector(cls), 0.999)
        if self.newest:
            same = sorted(same, key=lambda s: (s.timestamp_ms, s.metadata["order"]))[-1:]
        for s in same:
            out[s.metadata["place"]] = 1.0
        return out


class SightingsOnly:
    """The rule of :class:`VestigeToday` in a plain dictionary, to try it fast."""

    def __init__(self, spots: np.ndarray) -> None:
        self.n = len(spots)
        self.newest: dict[str, tuple[float, int, int]] = {}
        self.last: dict[tuple[str, int], float] = {}
        self.order = 0

    def saw(self, cls: str, place: int, t: float) -> None:
        self.newest[cls] = max(self.newest.get(cls, (-1.0, 0, 0)), (t, self.order, place))
        self.order += 1

    def took(self, cls: str, place: int, t: float) -> None:
        pass

    def looked(self, place: int, t: float, found: set[str]) -> None:
        for cls in sorted(found):
            if t - self.last.get((cls, place), -1e9) > LONG_LOOK_S:
                self.saw(cls, place, t)
                self.last[cls, place] = t

    def where(self, cls: str, t: float) -> np.ndarray:
        out = np.zeros(self.n)
        if cls in self.newest:
            out[self.newest[cls][2]] = 1.0
        return out


class Visits:
    """The rule of :class:`vestige.Presence` in plain dictionaries, to try it fast."""

    def __init__(self, spots: np.ndarray, rates: Rates = Rates()) -> None:  # noqa: B008
        self.n, self.rates = len(spots), rates
        self.misses: list[dict[str, list[int]]] = [{} for _ in spots]
        self.time: dict[tuple[int, str], float] = {}
        self.last: dict[int, tuple[float, set[str]]] = {}

    def saw(self, cls: str, place: int, t: float) -> None:
        self.misses[place][cls] = [0]
        self.time[place, cls] = t

    def took(self, cls: str, place: int, t: float) -> None:
        self.misses[place].pop(cls, None)

    def looked(self, place: int, t: float, found: set[str]) -> None:
        if not new_look(self.last, place, t, found):
            return
        for cls, visits in self.misses[place].items():
            if cls in found:
                continue
            if t - self.time[place, cls] > VISIT_GAP_S:
                visits.append(0)
            visits[-1] += 1
            self.time[place, cls] = t
        for cls in found:
            self.saw(cls, place, t)

    def where(self, cls: str, t: float) -> np.ndarray:
        rows = (m.get(cls) for m in self.misses)
        return np.array([0.0 if v is None else belief(v, self.rates) for v in rows])


VISIT_GAP_S = 30 * 60.0
LONG_LOOK_S = 10.0


def new_look(
    last: dict[int, tuple[float, set[str]]], place: int, t: float, found: set[str]
) -> bool:
    """One long look that shows the same things is one look, not one per frame."""
    before = last.get(place)
    if before is not None and t - before[0] <= LONG_LOOK_S and before[1] == found:
        return False
    last[place] = (t, set(found))
    return True


class VestigeWithLooks:
    """Vestige with :class:`vestige.Presence`: sightings, looks, and what was seen leaving."""

    def __init__(self, spots: np.ndarray, rates: Rates = Rates()) -> None:  # noqa: B008
        low, high = spots.min(0), spots.max(0)
        self.spots = (spots - low) / np.maximum(high - low, 1e-9)
        self.memory = Presence(
            LocalVestigeClient(vector_size=DIM),
            LocalVestigeClient(vector_size=DIM),
            rates=rates,
            same=0.999,
            radius=1e-6,
        )
        self.last: dict[int, tuple[float, set[str]]] = {}

    def _at(self, place: int, t: float) -> tuple[float, float, float, int]:
        x, y, z = (float(v) for v in self.spots[place])
        return x, y, z, EPOCH_MS + round(t * 1000)

    def saw(self, cls: str, place: int, t: float) -> None:
        self.memory.saw(
            WorldState(*self._at(place, t), class_vector(cls), metadata={"place": place})
        )

    def took(self, cls: str, place: int, t: float) -> None:
        self.memory.gone(*self._at(place, t), class_vector(cls))

    def looked(self, place: int, t: float, found: set[str]) -> None:
        if new_look(self.last, place, t, found):
            self.memory.looked(*self._at(place, t), DIM)
            for cls in sorted(found):
                self.saw(cls, place, t)

    def where(self, cls: str, t: float) -> np.ndarray:
        out = np.zeros(len(self.spots))
        for b in self.memory.where(class_vector(cls)):
            out[b.state.metadata["place"]] = b.belief
        return out


FRESH, DEPENDS = "Vestige, looks fresh", "Vestige, looks depend"


def fresh(miss: float, confuse: float) -> Rates:
    return Rates(blind=0.0, miss=max(miss, 0.02), wrong=confuse)


def depends(miss: float, confuse: float) -> Rates:
    """The overall rate is known. Whether misses repeat is not, so half of each is assumed."""
    return Rates(blind=miss / 2, miss=max(miss / 2, 0.02), wrong=confuse)


def engine(miss: float, confuse: float) -> dict[str, Callable[[np.ndarray], System]]:
    """The two Vestige rules in the engine itself. Slow, so ``study.py engine`` checks them once."""
    return {
        "Vestige before": VestigeToday,
        FRESH: lambda s: VestigeWithLooks(s, fresh(miss, confuse)),
        DEPENDS: lambda s: VestigeWithLooks(s, depends(miss, confuse)),
    }


def entrants(miss: float, confuse: float) -> dict[str, Callable[[np.ndarray], System]]:
    """The last two and the doubt rule are told the rates of the eyes, and not if misses repeat."""
    return {
        "believes the last look": ForgetsAtOnce,
        "newest sighting": Newest,
        "three missed looks": Strikes,
        "doubt, every look fresh": lambda s: Doubt(s, miss, confuse),
        "Vestige before": SightingsOnly,
        FRESH: lambda s: Visits(s, fresh(miss, confuse)),
        DEPENDS: lambda s: Visits(s, depends(miss, confuse)),
    }
