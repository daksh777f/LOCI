# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""A better robot, and a learned policy for where to wait. See docs/AHEAD_PLAN.md.

The robot of the first study lost time in two ways. It could not break off an idle
walk, and it did not see the person put things away. This one does both. With short
notice it must also be near the next thing before anybody asks, which can be learned:
every pick-up shows where the next need was.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from benchmarks.kitchen.robot import LOOK_S, OPEN_S, PRIOR_WEIGHT, SPEED, WAIT_S, Map, Recall, Robot
from benchmarks.kitchen.world import Kitchen

NEVER = -1e7
Rule = Callable[["Watcher"], int]
Chance = Callable[["Watcher"], np.ndarray]


@dataclass(frozen=True)
class Use:
    """The person put a thing down at a place, or took it from there."""

    t: float
    place: int
    put: bool
    cls: str


class Watcher(Robot):
    """Breaks off an idle walk when asked, and can watch where the person puts things."""

    def __init__(
        self,
        world: Map,
        idle: Rule,
        watch: bool = True,
        recall: Recall = Recall(),  # noqa: B008
    ) -> None:
        super().__init__(world, idle, recall)  # type: ignore[arg-type]
        self.watch = watch
        self.uses: list[Use] = []  # what the robot watched, over all sessions
        self.requested: Counter[str] = Counter()
        self.placed: dict[str, np.ndarray] = {}  # when each class was last put at each place
        self.count = [Counter[str]() for _ in world.places]
        self.idle_doors, self.idle_metres = 0, 0.0

    def _start(self, number: int) -> None:
        index = {f: i for i, f in enumerate(self.world.places)}
        session = self.world.sessions[number][0]
        self._coming = sorted(
            (
                Use(t, index[place], put, thing.cls)
                for thing in session.things
                for m in thing.moves
                for t, place, put in ((m.end, m.target, True), (m.start, m.source, False))
                if place in index
            ),
            key=lambda u: (u.t, u.put, u.place, u.cls),
        )
        self._watched = 0
        self.xy = self.world.spots[self.world.home, :2].copy()
        self.between = False  # stopped on the way, not at a place
        super()._start(number)

    def seconds(self) -> np.ndarray:
        """To go to each place from here and look at it."""
        w = self.world
        if not self.between:
            return w.seconds[self.at].copy()
        way = np.linalg.norm(w.spots[:, :2] - self.xy, axis=1)
        return way / SPEED + LOOK_S + OPEN_S * w.closed

    def _see(self, opened: bool) -> None:
        super()._see(opened)
        seen = {
            self.world.places[p]: p
            for p in self.world.seen_from[self.at]
            if opened or not self.world.closed[p]
        }
        for p in seen.values():
            self.count[p] = Counter()
        for thing in self.session.things:
            where = thing.place(self.t)
            if where in seen:
                self.count[seen[where]][thing.cls] += 1

    def _watch_person(self) -> None:
        while self._watched < len(self._coming) and self._coming[self._watched].t <= self.t:
            u = self._coming[self._watched]
            self._watched += 1
            if not self.watch:
                continue
            now = self.session.begins + u.t
            self.uses.append(Use(now, u.place, u.put, u.cls))
            never = np.full(len(self.world.places), NEVER)
            self.placed.setdefault(u.cls, never)[u.place] = now
            content = self.memory.content[u.place]
            if u.put:
                self.count[u.place][u.cls] += 1
                if u.cls not in content:
                    self.memory.content[u.place] = content | {u.cls}
                    self.memory.came(u.cls, u.place, now)
            else:
                left = max(0, self.count[u.place][u.cls] - 1)
                self.count[u.place][u.cls] = left
                if not left:
                    self.memory.content[u.place] = content - {u.cls}

    def _go(self, place: int) -> None:
        w, requests, idle = self.world, self.session.requests, not self.open
        coming = requests[self.next].asked if self.next < len(requests) else self.session.length
        stay = place < 0 or (place == self.at and not w.closed[place] and not self.between)
        arrived = not self.between
        if stay:
            self.t = min(self.t + WAIT_S, coming) if coming > self.t else self.t + 0.5
        else:
            goal = w.spots[place, :2]
            way = float(np.linalg.norm(goal - self.xy))
            needs = float(self.seconds()[place])
            if idle and self.t < coming < self.t + needs:  # asked on the way: stop here
                share = min(1.0, (coming - self.t) * SPEED / way) if way else 1.0
                self.xy = self.xy + (goal - self.xy) * share
                self.t, self.between, arrived = coming, True, False
            else:
                share = 1.0
                self.xy, self.at = goal.copy(), place
                self.t, self.between, arrived = self.t + needs, False, True
                self.idle_doors += int(idle and w.closed[place])
            self.metres += way * share
            self.idle_metres += way * share * idle
        self._watch_person()
        while self.next < len(requests) and requests[self.next].asked <= self.t:
            self.open.append(requests[self.next])
            self.requested[requests[self.next].cls] += 1
            self.next += 1
        for r in [r for r in self.open if self.t > r.due]:
            self.open.remove(r)
            self.ledger.append((self.number, r, None))
        if arrived:
            self._see(opened=not stay)
        for r in self.open:
            self.causes.setdefault((self.number, r), self._what_memory_says(r))

    def believe(self, r):  # type: ignore[no-untyped-def]
        if self.recall.truth or not self.recall.last_place or r.cls not in self.placed:
            return super().believe(r)
        looked = self.memory.looked
        self.memory.looked = np.maximum(looked, self.placed[r.cls])
        belief = super().believe(r)
        self.memory.looked = looked
        return belief

    def _answer(self) -> int:
        if not self.between:
            return super()._answer()
        seconds = self.seconds()
        chance = np.zeros(len(seconds))
        for r in self.open:
            chance += self.believe(r) * (seconds <= r.due - self.t)
        value = chance / seconds
        best = int(value.argmax())
        return best if value[best] > 0 else -1


# ---------------------------------------------------------------- where to look when idle


def _nearest(robot: Watcher, due: np.ndarray) -> int:
    if not robot.between:
        due = due.copy()
        due[robot.at] = False
    return int(np.where(due, robot.seconds(), math.inf).argmin()) if due.any() else -1


def middle(robot: Watcher) -> int:
    """Go to the open place in the middle of the kitchen and wait there."""
    home = robot.world.home
    return -1 if home == robot.at and not robot.between else home


def timer(after: float) -> Rule:
    """Open the nearest closed place not looked into for *after* seconds."""

    def rule(robot: Watcher) -> int:
        due = robot.world.closed & (robot.now - robot.memory.looked > after)
        place = _nearest(robot, due)
        return place if place >= 0 else middle(robot)

    return rule


def once(then: Rule = middle) -> Rule:
    """Open every closed place once in a session, then do *then*."""

    def rule(robot: Watcher) -> int:
        due = robot.world.closed & (robot.memory.looked < robot.session.begins)
        place = _nearest(robot, due)
        return place if place >= 0 else then(robot)

    return rule


# ---------------------------------------------------------------- where to wait


def _beside(robot: Watcher, place: int) -> int:
    open_places = np.flatnonzero(~robot.world.closed)
    best = int(open_places[robot.world.metres[open_places, place].argmin()])
    return -1 if best == robot.at and not robot.between else best


def follow(robot: Watcher) -> int:
    """Wait beside the place the person used last."""
    if not robot.uses or robot.uses[-1].t < robot.session.begins:
        return middle(robot)
    return _beside(robot, robot.uses[-1].place)


def true_next(robot: Watcher) -> int | None:
    """Where the next request will be. Only for training labels and the reference robot."""
    if robot.next >= len(robot.session.requests):
        return None
    r = robot.session.requests[robot.next]
    where = robot.session.things[r.thing].place(r.asked)
    return None if where is None else robot.world.places.index(where)


def knows_next(robot: Watcher) -> int:
    """Not a policy: waits beside the place of the next request, taken from the future."""
    place = true_next(robot)
    return middle(robot) if place is None else _beside(robot, place)


def cover(chance: Chance, lead: float) -> Rule:
    """Wait at the open place from which most of the *chance* is within reach in *lead* seconds."""
    kept: dict[int, tuple[tuple[int, int, int], np.ndarray]] = {}
    reach: dict[int, np.ndarray] = {}

    def rule(robot: Watcher) -> int:
        w = robot.world
        if id(w) not in reach:
            near = w.seconds <= lead
            for g, seen in enumerate(w.seen_from):
                near[g, seen] = True
            reach[id(w)] = near
        key = (robot.number, len(robot.uses), robot.next)
        if id(robot) not in kept or kept[id(robot)][0] != key:
            value = np.where(w.closed, -1.0, reach[id(w)] @ chance(robot))
            kept[id(robot)] = (key, value)
        best = int((kept[id(robot)][1] - 1e-3 * robot.seconds()).argmax())
        return -1 if best == robot.at and not robot.between else best

    return rule


def recent(fade: float) -> Chance:
    """Hand-made: the person comes back to places used recently."""

    def chance(robot: Watcher) -> np.ndarray:
        x = np.full(len(robot.world.places), 1e-3)
        for u in robot.uses[-300:]:
            x[u.place] += math.exp(-(robot.now - u.t) / fade)
        return x / x.sum()

    return chance


@dataclass(frozen=True)
class Custom:
    """What other people's kitchens teach: what is asked for, and what follows what."""

    asked: dict[str, float]
    after: dict[str, dict[str, float]]

    @classmethod
    def of(cls, kitchens: list[Kitchen]) -> Custom:
        asked: Counter[str] = Counter()
        after: dict[str, Counter[str]] = {}
        for k in kitchens:
            for s in k.sessions:
                order = sorted(s.requests, key=lambda r: r.asked)
                asked.update(r.cls for r in order)
                for a, b in zip(order, order[1:], strict=False):
                    after.setdefault(a.cls, Counter())[b.cls] += 1
        total = sum(asked.values())
        share = {c: n / total for c, n in asked.items()}
        smooth = {
            a: {b: n / (sum(row.values()) + 10) for b, n in row.items()} for a, row in after.items()
        }
        return cls(share, smooth)


def features(robot: Watcher, custom: Custom) -> np.ndarray:
    """One row for each place. Only what the robot saw and was told up to now."""
    w, now = robot.world, robot.now
    n = len(w.places)
    here = np.arange(n)
    uses = [u for u in robot.uses[-60:] if u.t >= robot.session.begins]
    columns = []
    for fade in (10.0, 60.0, 400.0):
        x = np.zeros(n)
        for u in uses:
            x[u.place] += math.exp(-(now - u.t) / fade)
        columns.append(np.log(x + 0.03))
    last = uses[-1].place if uses else robot.at
    before = uses[-2].place if len(uses) > 1 else last
    put = bool(uses and uses[-1].put)
    follows = custom.after.get(uses[-1].cls, {}) if uses else {}
    wanted, next_wanted, just_put, total = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for p, content in enumerate(robot.memory.content):
        for c in content:
            wanted[p] += custom.asked.get(c, 0.0) * 20 + robot.requested[c]
            next_wanted[p] += follows.get(c, 0.0)
    for u in uses[-12:]:
        just_put[u.place] += u.put and u.cls in robot.memory.content[u.place]
    for u in robot.uses[-2000:]:
        total[u.place] += 1
    columns += [
        here == last,
        here == before,
        w.metres[last],
        np.log(w.metres[last] + 0.3),
        np.log(wanted + 0.5),
        np.log(next_wanted + 0.02),
        np.log(just_put + 0.3),
        np.log(total + 1),
        np.log(w.prior("*") / PRIOR_WEIGHT + 0.003),
        w.closed,
        put * (here == last),
        put * w.metres[last],
    ]
    return np.stack([np.asarray(c, dtype=float) for c in columns], axis=1)


@dataclass(frozen=True)
class Policy:
    """A conditional logit over places: where will the next need be?"""

    weights: np.ndarray
    middle: np.ndarray
    spread: np.ndarray
    custom: Custom

    def chance(self, robot: Watcher) -> np.ndarray:
        x = (features(robot, self.custom) - self.middle) / self.spread @ self.weights
        p = np.exp(x - x.max())
        return p / p.sum()


def lessons(world: Map, custom: Custom) -> tuple[list[np.ndarray], list[int]]:
    """Replay a training kitchen. Each new state is an example; the future gives its label."""
    rows: list[np.ndarray] = []
    labels: list[int] = []
    seen = set()

    def record(robot: Watcher) -> int:
        place, key = true_next(robot), (robot.number, len(robot.uses), robot.next)
        if place is not None and key not in seen:
            seen.add(key)
            rows.append(features(robot, custom))
            labels.append(place)
        return follow(robot)

    Watcher(world, once(record)).run()
    return rows, labels


def learn_places(
    sets: list[tuple[list[np.ndarray], list[int]]], custom: Custom, steps: int = 400
) -> Policy:
    """Maximum likelihood with a small penalty. Every kitchen has the same weight."""
    together = np.concatenate([np.concatenate(x) for x, _ in sets])
    middle, spread = together.mean(0), together.std(0) + 1e-6
    data = [((np.stack(x) - middle) / spread, np.array(y)) for x, y in sets]
    w = np.zeros(together.shape[1])
    m, v = np.zeros_like(w), np.zeros_like(w)
    for i in range(1, steps + 1):
        slope = 1e-2 * w
        for x, y in data:
            z = x @ w
            p = np.exp(z - z.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            miss = np.einsum("ij,ijk->k", p, x) - x[np.arange(len(y)), y].sum(0)
            slope = slope + miss / len(y) / len(data)
        m, v = 0.9 * m + 0.1 * slope, 0.99 * v + 0.01 * slope**2
        w = w - 0.05 * (m / (1 - 0.9**i)) / (np.sqrt(v / (1 - 0.99**i)) + 1e-8)
    return Policy(w, middle, spread, custom)
