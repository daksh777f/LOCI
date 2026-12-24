# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The better robot and the learned waiting policy, on a tiny made-up kitchen."""

from __future__ import annotations

import numpy as np
import pytest
from test_kitchen_study import make_kitchen

from benchmarks.kitchen.ahead import (
    Custom,
    Watcher,
    cover,
    features,
    knows_next,
    learn_places,
    lessons,
    once,
    recent,
    timer,
)
from benchmarks.kitchen.robot import Map, Recall, fit_prior, rate


@pytest.fixture
def world() -> Map:
    kitchen = make_kitchen()
    return Map(kitchen, fit_prior([kitchen]))


def test_every_request_is_answered_once(world: Map) -> None:
    for rule in (once(), timer(150.0), once(cover(recent(20.0), 12.0)), once(knows_next)):
        robot = Watcher(world, rule).run()
        assert sorted((r.asked, r.cls) for _, r, _ in robot.ledger) == sorted(
            (r.asked, r.cls) for r in world.sessions[0][0].requests
        )
        assert all(t is None or r.asked <= t <= r.due for _, r, t in robot.ledger)


def test_an_idle_walk_stops_when_somebody_asks(world: Map) -> None:
    robot = Watcher(world, timer(1.0))  # always walking
    asked = []
    answer = robot._answer

    def spy() -> int:
        asked.append((robot.t, robot.between))
        return answer()

    robot._answer = spy  # type: ignore[method-assign]
    robot.run()
    starts = {r.asked for r in world.sessions[0][0].requests}
    assert starts <= {t for t, _ in asked}
    assert any(between for _, between in asked)


def test_the_robot_remembers_what_it_watched(world: Map) -> None:
    robot = Watcher(world, once()).run()
    moves = [m for t in world.sessions[0][0].things for m in t.moves]
    assert len(robot.uses) == 2 * len(moves)
    assert not Watcher(world, once(), watch=False).run().uses


def test_features_do_not_see_the_future() -> None:
    """Change everything after a moment: what the policy sees until then must stay the same."""
    cut = 1500.0
    seen: list[list[np.ndarray]] = []
    for change in (False, True):
        kitchen = make_kitchen()
        session = kitchen.sessions[0]
        if change:
            for thing in session.things:
                thing.moves = [m for m in thing.moves if m.start < cut]
            session.requests = [r for r in session.requests if r.due < cut]
        world = Map(kitchen, fit_prior([make_kitchen()]))
        custom, rows = Custom.of([make_kitchen()]), []

        def look(robot: Watcher, custom: Custom = custom, rows: list = rows) -> int:
            if robot.t < cut - 20:
                rows.append(features(robot, custom))
            return -1

        Watcher(world, look).run()
        seen.append(rows)
    assert len(seen[0]) == len(seen[1]) > 10
    assert all(np.array_equal(a, b) for a, b in zip(*seen, strict=True))


def test_learning_beats_a_uniform_guess(world: Map) -> None:
    custom = Custom.of([make_kitchen()])
    rows, labels = lessons(world, custom)
    policy = learn_places([(rows, labels)], custom)
    z = np.stack([(x - policy.middle) / policy.spread @ policy.weights for x in rows])
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(labels)), labels]).mean()
    assert loss < np.log(len(world.places))


def test_true_places_find_everything(world: Map) -> None:
    assert rate(Watcher(world, once(), recall=Recall(truth=True)).run()) > 0.9
