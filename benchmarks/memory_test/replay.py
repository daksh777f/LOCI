# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The same day, the same robot and the same eyes for every memory. Only the memory is swapped."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from benchmarks.kitchen.ahead import Use, Watcher, once
from benchmarks.kitchen.robot import Map, Memory, Prior, Recall, Request
from benchmarks.kitchen.world import Kitchen
from benchmarks.memory_test.systems import System


class Home(Map):
    """A kitchen in which untouched things stay visible.

    The recordings only label things that somebody moves in a session. Without this, a cup that
    stands untouched for a day vanishes for that day, and every memory gets false evidence that it
    is gone. Here a class without a label in a session stays where it was at the end of the last
    session that has one. It may truly have moved off camera; nobody can know.
    """

    def __init__(self, kitchen: Kitchen, prior: Prior) -> None:
        super().__init__(kitchen, prior)
        index = {f: i for i, f in enumerate(self.places)}
        rest: dict[str, set[int]] = {}
        for number, (session, times, frames) in enumerate(self.sessions):
            labelled = {x.cls for x in session.things}
            still: list[set[str]] = [set() for _ in self.places]
            for cls, places in rest.items():
                if cls not in labelled:
                    for place in places:
                        still[place].add(cls)
            full = [[a | b for a, b in zip(f, still, strict=True)] for f in frames]
            self.sessions[number] = (session, times, full)
            for cls in labelled:
                rest[cls] = set()
            for x in session.things:
                where = x.place(session.length + 1.0)
                if where is not None:
                    rest[x.cls].add(index[where])


NO_MEMORY = Recall(last_place=False, habits=False)


@dataclass(frozen=True)
class Eyes:
    """How the robot's eyes fail.

    ``repeat`` is the share of things for which one draw holds for a whole session: a thing that
    is missed at a place is then missed there again and again. The rest is drawn anew every look.
    """

    miss: float = 0.0
    confuse: float = 0.0
    repeat: float = 0.0
    seed: int = 0

    def name(self, cls: str, names: list[str], place: int, session: int, t: float) -> str | None:
        """What the eyes call this thing: its name, another name, or None when they miss it.

        The draw depends on the moment and the place, not on the memory under test.
        """
        if not self.miss and not self.confuse:
            return cls
        lasting = _of_the_session(self.seed, session, place, cls)
        same = lasting[0] < self.repeat
        draw = lasting if same else _draws(self.seed, session, place, cls, round(t, 1))
        if draw[1] < self.miss:
            return None
        if draw[2] < self.confuse and len(names) > 1:
            step = 1 + int(draw[3] * (len(names) - 1))
            return names[(names.index(cls) + step) % len(names)]
        return cls


def _draws(*key: object) -> tuple[float, ...]:
    """Four numbers from 0 to 1, always the same for the same key."""
    raw = hashlib.blake2b(repr(key).encode(), digest_size=32).digest()
    return tuple(int.from_bytes(raw[i : i + 8], "little") / 2**64 for i in range(0, 32, 8))


_of_the_session = lru_cache(maxsize=None)(_draws)


class Told(Memory):
    """Passes what the robot sees to the memory under test. The robot itself counts the habits."""

    def __init__(self, places: int, system: System) -> None:
        super().__init__(places)
        self.system = system
        self.time = 0.0

    def note(self, place: int, t: float, found: set[str]) -> None:
        super().note(place, t, found)
        self.system.looked(place, t, found)
        self.time = t

    def recall(self, cls: str) -> tuple[np.ndarray, np.ndarray]:
        return self.system.where(cls, self.time), super().recall(cls)[1]


class Replay(Watcher):
    """The robot of docs/AHEAD_RESULTS.md with imperfect eyes.

    A request counts as answered only when the thing is truly there and called by its right name.
    """

    def __init__(
        self,
        world: Map,
        eyes: Eyes,
        system: Callable[[np.ndarray], System],
        recall: Recall = Recall(),  # noqa: B008
    ) -> None:
        self.eyes = eyes
        self.names = sorted({x.cls for s in world.sessions for x in s[0].things})
        self.said: list[tuple[float, bool]] = []  # belief and truth, see _ask
        self._asked: set[tuple[int, Request]] = set()
        super().__init__(world, once(), recall=recall)
        self.memory: Told = Told(len(world.places), system(world.spots))

    def _start(self, number: int) -> None:
        super()._start(number)
        seen = []
        for u in self._coming:  # what the person does is seen with the same eyes
            name = self.eyes.name(u.cls, self.names, u.place, number, u.t + (0.05 if u.put else 0))
            if name is not None:
                seen.append(Use(u.t, u.place, u.put, name))
        self._coming = seen

    def _see(self, opened: bool) -> None:
        frame = self.frame()
        for place in self.world.seen_from[self.at]:
            if self.world.closed[place] and not opened:
                continue
            called = {
                c: self.eyes.name(c, self.names, place, self.number, self.t)
                for c in sorted(frame[place])
            }
            self.memory.note(place, self.now, {v for v in called.values() if v is not None})
            for r in [r for r in self.open if called.get(r.cls) == r.cls]:
                self.open.remove(r)
                self.ledger.append((self.number, r, self.t))
                self.taken[place] += 1

    def _watch_person(self) -> None:
        before = len(self.uses)
        super()._watch_person()
        if isinstance(self.memory, Told):
            for u in self.uses[before:]:
                (self.memory.system.saw if u.put else self.memory.system.took)(u.cls, u.place, u.t)

    def believe(self, r: Request) -> np.ndarray:
        """For every memory alike: a place searched in vain for this request is tried last."""
        self._ask(r)
        belief = super().believe(r)
        vain = self.memory.looked >= self.session.begins + r.asked
        return np.where(vain, 0.1 * belief, belief)

    def _ask(self, r: Request) -> None:
        """Once per request: for each place where the robot has seen such a thing, is it there?"""
        if (self.number, r) in self._asked:
            return
        self._asked.add((self.number, r))
        belief, seen = self.memory.recall(r.cls)
        for place in np.flatnonzero(seen):
            self.said.append((float(belief[place]), r.cls in self.frame()[place]))


class KnowsPlaces(Replay):
    """Not a memory: it knows every true place. Its eyes are the same, so it shows their limit."""

    def believe(self, r: Request) -> np.ndarray:
        there = np.array([float(r.cls in c) for c in self.frame()])
        return np.where(self.memory.looked >= self.session.begins + r.asked, 0.1 * there, there)


def honesty(said: list[tuple[float, bool]], sure: float = 0.05) -> dict[str, float | None]:
    """How well belief fits the truth. A memory that says little cannot win by saying little."""
    belief = np.array([b for b, _ in said])
    there = np.array([t for _, t in said], dtype=float)
    no = belief < sure
    return {
        "asked": len(said),
        "squared error": float(((belief - there) ** 2).mean()) if said else None,
        "says gone": int(no.sum()),
        "says gone but there": int((no * there).sum()),
        "truly gone": int((1 - there).sum()),
    }
