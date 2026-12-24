# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The kitchen study on a tiny made-up kitchen with a known answer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.kitchen.engine import VestigeMemory  # noqa: E402
from benchmarks.kitchen.robot import (  # noqa: E402
    Map,
    Recall,
    Robot,
    clock_rule,
    fit_prior,
    rate,
    stay,
)
from benchmarks.kitchen.search import START, Learned  # noqa: E402
from benchmarks.kitchen.study import rebuild, sign_flip  # noqa: E402
from benchmarks.kitchen.world import (  # noqa: E402
    Kitchen,
    Move,
    Request,
    Session,
    Thing,
    object_class,
)

LEAD = 12.0


def make_kitchen() -> Kitchen:
    """One counter in the middle; each of six cupboards hides one class. All are fetched twice."""
    places = {"counter": (0.0, 0.0, 0.0)}
    things = []
    for i in range(6):
        angle = 2 * np.pi * i / 6
        places[f"cupboard.{i}"] = (2.0 * float(np.cos(angle)), 2.0 * float(np.sin(angle)), 0.0)
        turn = (3, 0, 4, 1, 5, 2)[i]  # not the order in which the robot would search
        first, second = 600.0 + 60 * turn, 1600.0 + 60 * turn
        moves = [
            Move(first, first + 5, f"cupboard.{i}", "counter"),
            Move(first + 20, first + 25, "counter", f"cupboard.{i}"),
            Move(second, second + 5, f"cupboard.{i}", "counter"),
        ]
        things.append(Thing(f"thing {'abcdefgh'[i]}", f"cupboard.{i}", moves))
    session = Session("X-20240101-100000", 0.0, 2100.0, things)
    for number, thing in enumerate(things):
        for m in (thing.moves[0], thing.moves[2]):
            session.requests.append(Request(thing.cls, m.start - LEAD, m.start, number))
    session.requests.sort(key=lambda r: r.asked)
    return Kitchen("X", places, [session])


@pytest.fixture
def world() -> Map:
    kitchen = make_kitchen()
    return Map(kitchen, fit_prior([kitchen]))


def test_the_robot_never_learns_which_instance_it_is() -> None:
    assert object_class("Plate2") == "plate"
    assert object_class("bowl (small) 3") == "bowl"


def test_a_thing_in_a_hand_is_nowhere() -> None:
    thing = make_kitchen().sessions[0].things[0]
    assert thing.place(779.0) == "cupboard.0"
    assert thing.place(782.0) is None
    assert thing.place(790.0) == "counter"
    assert thing.place(1000.0) == "cupboard.0"


def test_memory_helps_and_looking_around_fills_it(world: Map) -> None:
    full = Robot(world, clock_rule).run()
    nothing = Robot(world, clock_rule, Recall(last_place=False, habits=False)).run()
    truth = Robot(world, clock_rule, Recall(truth=True)).run()
    assert rate(full) > rate(nothing)
    assert rate(full) > rate(Robot(world, stay).run())
    assert rate(truth) >= rate(full)


def test_every_request_is_answered_once(world: Map) -> None:
    robot = Robot(world, clock_rule).run()
    assert sorted((r.asked, r.cls) for _, r, _ in robot.ledger) == sorted(
        (r.asked, r.cls) for r in world.sessions[0][0].requests
    )
    assert all(t is None or r.asked <= t <= r.due for _, r, t in robot.ledger)


def test_taking_memory_away_and_putting_it_back_changes_nothing(world: Map) -> None:
    plain = Robot(world, clock_rule).run()
    assert Robot(world, clock_rule, before_answer=rebuild).run().ledger == plain.ledger


def test_the_engine_gives_the_same_ledger(world: Map) -> None:
    plain = Robot(world, clock_rule).run()
    engine = Robot(world, clock_rule, memory=VestigeMemory).run()
    assert engine.memory.events > 0
    assert engine.ledger == plain.ledger


def test_the_search_starts_close_to_the_clock_rule(world: Map) -> None:
    assert rate(Robot(world, Learned(START)).run()) == rate(Robot(world, clock_rule).run())


def test_sign_flip_is_exact() -> None:
    assert sign_flip([0.1] * 7) == 2 / 2**7
    assert sign_flip([0.1, -0.1]) == 1.0
