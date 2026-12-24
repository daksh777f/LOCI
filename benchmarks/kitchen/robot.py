# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The simulated robot: its memory, how it searches, and how it uses idle time."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from benchmarks.kitchen.world import Kitchen, Request, Session, is_closed

# Chosen on the design kitchens P01 and P08, then frozen (docs/KITCHEN_PLAN.md).
LEAD_S = 12.0  # notice before the person needs the thing
SPEED = 0.5  # metres per second
LOOK_S = 2.0  # to look over a place
OPEN_S = 3.0  # more, if it must be opened
SEE_M = 1.0  # open places this near are seen as well
WAIT_S = 5.0
SAME_STAY_S = 1800.0  # a thing still there after a longer gap counts as a new stay
HALF_OPEN_S, HALF_CLOSED_S = 6000.0, 7200.0  # trust in an old look halves after this long
PRIOR_WEIGHT = 2.0
REOPEN_S = 1200.0  # the clock rule: when idle, reopen what was not looked into for this long

KINDS = (
    *("counter", "hob", "sink", "table", "shelf", "rack", "cupboard", "drawer"),
    *("fridge", "freezer", "dishwasher", "oven", "microwave", "bin"),
)
Prior = dict[str, dict[str, float]]


def kind(fixture: str) -> str:
    return next((k for k in KINDS if k in fixture), "other")


def fit_prior(kitchens: list[Kitchen]) -> Prior:
    """How often a class was fetched from each kind of place in other people's kitchens."""
    count: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for k in kitchens:
        for s in k.sessions:
            for r in s.requests:
                where = kind(s.things[r.thing].place(r.asked) or "other")
                count[r.cls][where] += 1
                count["*"][where] += 1
    return {c: {w: v / sum(d.values()) for w, v in d.items()} for c, d in count.items()}


class Map:
    """A kitchen with every state of the recording looked up in advance."""

    def __init__(self, kitchen: Kitchen, prior: Prior) -> None:
        self.name = kitchen.name
        self.places = sorted(kitchen.fixtures)
        self.spots = np.array([kitchen.fixtures[f] for f in self.places])
        self.closed = np.array([is_closed(f) for f in self.places])
        flat = self.spots[:, :2]
        self.metres = np.linalg.norm(flat[:, None] - flat[None], axis=2)
        self.seconds = self.metres / SPEED + LOOK_S + OPEN_S * self.closed[None, :]
        n = len(self.places)
        self.seen_from = [
            [j for j in range(n) if j == i or (not self.closed[j] and self.metres[i, j] <= SEE_M)]
            for i in range(n)
        ]
        middle = flat.mean(0)
        self.home = min(range(n), key=lambda i: (self.closed[i], np.linalg.norm(flat[i] - middle)))
        self.sessions = [self._film(s) for s in kitchen.sessions]
        self._kinds = [kind(f) for f in self.places]
        self._per_kind = {k: self._kinds.count(k) for k in self._kinds}
        self._prior = prior
        self._cache: dict[str, np.ndarray] = {}

    def _film(self, s: Session) -> tuple[Session, list[float], list[list[set[str]]]]:
        index = {f: i for i, f in enumerate(self.places)}
        times = sorted({x for t in s.things for m in t.moves for x in (m.start, m.end)})
        frames = []
        for t in [0.0, *times]:
            frame: list[set[str]] = [set() for _ in self.places]
            for thing in s.things:
                where = thing.place(t)
                if where is not None:
                    frame[index[where]].add(thing.cls)
            frames.append(frame)
        return s, times, frames

    def prior(self, cls: str) -> np.ndarray:
        if cls not in self._cache:
            known = self._prior.get(cls) or self._prior["*"]
            self._cache[cls] = PRIOR_WEIGHT * np.array(
                [known.get(k, 0.01) / self._per_kind[k] for k in self._kinds]
            )
        return self._cache[cls]


class Memory:
    """What the robot saw, as events: a class came to a place, or was gone from it."""

    def __init__(self, places: int) -> None:
        self.looked = np.full(places, -1e7)  # when the robot last looked at each place
        self.content: list[set[str]] = [set() for _ in range(places)]  # what it saw then
        self.stays: dict[str, np.ndarray] = {}

    def note(self, place: int, t: float, found: set[str]) -> None:
        before = self.content[place]
        fresh = found if t - self.looked[place] > SAME_STAY_S else found - before
        for cls in fresh:
            self.came(cls, place, t)
        for cls in before - found:
            self.left(cls, place, t)
        self.content[place] = found
        self.looked[place] = t

    def came(self, cls: str, place: int, t: float) -> None:
        self.stays.setdefault(cls, np.zeros(len(self.looked)))[place] += 1

    def left(self, cls: str, place: int, t: float) -> None:
        pass

    def recall(self, cls: str) -> tuple[np.ndarray, np.ndarray]:
        """For each place: was it there at the last look, and how many stays were seen."""
        there = np.array([cls in c for c in self.content], dtype=float)
        stays = self.stays.get(cls)
        return there, np.zeros(len(there)) if stays is None else stays


@dataclass(frozen=True)
class Recall:
    """Which memories from before a request may answer it. Looks made for the request always do."""

    last_place: bool = True
    habits: bool = True
    truth: bool = False  # not a memory: the real present place


class Robot:
    """One replay of one kitchen.

    ``ledger`` is what changed for the person: each thing was found in time or not.
    """

    def __init__(
        self,
        world: Map,
        idle: Callable[[Robot], int],
        recall: Recall = Recall(),  # noqa: B008  (frozen)
        memory: Callable[[Map], Memory] | None = None,
        before_answer: Callable[[Robot], None] | None = None,
    ) -> None:
        self.world, self.idle, self.recall = world, idle, recall
        self.memory = memory(world) if memory else Memory(len(world.places))
        self.before_answer = before_answer
        self.ledger: list[tuple[int, Request, float | None]] = []
        self.causes: dict[tuple[int, Request], str] = {}
        self.metres = 0.0
        self.taken = np.zeros(len(world.places))  # how often something was found there

    def run(self) -> Robot:
        for number in range(len(self.world.sessions)):
            self._start(number)
            while self.t < self.session.length:
                self._go(self._answer() if self.open else self.idle(self))
            rest = self.open + self.session.requests[self.next :]
            self.ledger += [(number, r, None) for r in rest]
        return self

    def _start(self, number: int) -> None:
        self.number = number
        self.session, self._times, self._frames = self.world.sessions[number]
        self.t, self.at, self.next = 0.0, self.world.home, 0
        self.open: list[Request] = []
        self._see(opened=False)

    @property
    def now(self) -> float:
        return self.session.begins + self.t

    def frame(self) -> list[set[str]]:
        return self._frames[bisect_right(self._times, self.t)]

    def _see(self, opened: bool) -> None:
        frame = self.frame()
        for place in self.world.seen_from[self.at]:
            if self.world.closed[place] and not opened:
                continue
            self.memory.note(place, self.now, frame[place])
            for r in [r for r in self.open if r.cls in frame[place]]:
                self.open.remove(r)
                self.ledger.append((self.number, r, self.t))
                self.taken[place] += 1

    def _go(self, place: int) -> None:
        """Go to a place and look, or wait when *place* is -1 or an open place it stands at."""
        requests = self.session.requests
        stay = place < 0 or (place == self.at and not self.world.closed[place])
        if stay:
            coming = requests[self.next].asked if self.next < len(requests) else self.session.length
            self.t = min(self.t + WAIT_S, coming) if coming > self.t else self.t + 0.5
        else:
            self.metres += self.world.metres[self.at, place]
            self.t += self.world.seconds[self.at, place]
            self.at = place
        while self.next < len(requests) and requests[self.next].asked <= self.t:
            self.open.append(requests[self.next])
            self.next += 1
        for r in [r for r in self.open if self.t > r.due]:
            self.open.remove(r)
            self.ledger.append((self.number, r, None))
        self._see(opened=not stay)
        for r in self.open:
            self.causes.setdefault((self.number, r), self._what_memory_says(r))

    def believe(self, r: Request) -> np.ndarray:
        """Probability-like score that a thing of the class lies at each place now."""
        w = self.world
        if self.recall.truth:
            return np.array([float(r.cls in c) for c in self.frame()])
        there, stays = self.memory.recall(r.cls)
        looked = self.memory.looked
        if not self.recall.last_place:  # keep only what was seen since the request
            since = looked >= self.session.begins + r.asked
            there, looked = there * since, np.where(since, looked, -1e7)
        habit = w.prior(r.cls) + (stays if self.recall.habits else 0.0)
        half = np.where(w.closed, HALF_CLOSED_S, HALF_OPEN_S)
        trust = 0.5 ** ((self.now - looked) / half)
        return trust * there + (1 - trust) * habit / habit.sum()

    def _answer(self) -> int:
        """Go where the chance per second is highest, among places reachable in time."""
        if self.before_answer:
            self.before_answer(self)
        seconds = self.world.seconds[self.at].copy()
        if not self.world.closed[self.at]:
            seconds[self.at] = 1.0
        chance = np.zeros(len(seconds))
        for r in self.open:
            chance += self.believe(r) * (seconds <= r.due - self.t)
        value = chance / seconds
        if not self.world.closed[self.at]:
            value[self.at] = 0.0
        best = int(value.argmax())
        return best if value[best] > 0 else -1

    def _what_memory_says(self, r: Request) -> str:
        """The state of memory when the robot was asked, against the truth."""
        true = {i for i, c in enumerate(self.frame()) if r.cls in c}
        there, stays = self.memory.recall(r.cls)
        named = set(np.flatnonzero(there))
        if not true:
            return "in a hand"
        if named & true:
            return "knows a right place"
        if named:
            return "names a wrong place"
        return "saw it before, knows no place" if stays.any() else "never saw one"


def clock_rule(robot: Robot) -> int:
    """When idle, open the nearest closed place not looked into for REOPEN_S."""
    w = robot.world
    due = w.closed & (robot.now - robot.memory.looked > REOPEN_S)
    due[robot.at] = False
    return int(np.where(due, w.seconds[robot.at], math.inf).argmin()) if due.any() else -1


def stay(robot: Robot) -> int:
    return -1


def rate(robot: Robot) -> float:
    return sum(t is not None for _, _, t in robot.ledger) / len(robot.ledger)
