# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The open memory test: the memories under test, and eyes that fail in a fair way."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.kitchen.robot import fit_prior, rate
from benchmarks.kitchen.world import Kitchen, Move, Request, Session, Thing
from benchmarks.memory_test.replay import Eyes, Home, Replay, honesty
from benchmarks.memory_test.systems import (
    Doubt,
    ForgetsAtOnce,
    Newest,
    Strikes,
    VestigeToday,
    VestigeWithLooks,
    Visits,
)

SPOTS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 1.0]])


@pytest.mark.parametrize(
    "system",
    [
        ForgetsAtOnce,
        Newest,
        Strikes,
        lambda s: Doubt(s, 0.1, 0.05),
        VestigeToday,
        Visits,
        VestigeWithLooks,
    ],
)
def test_every_memory_finds_what_it_was_told(system):
    m = system(SPOTS)
    assert not m.where("cup", 0.0).any()
    m.saw("cup", 1, 1.0)
    assert m.where("cup", 2.0).argmax() == 1
    m.looked(2, 100.0, {"pan"})
    assert m.where("pan", 101.0).argmax() == 2
    assert m.where("cup", 101.0).argmax() == 1


def test_one_missed_look_splits_the_memories():
    kept = {}
    for system in (ForgetsAtOnce, Newest, Strikes, VestigeToday):
        m = system(SPOTS)
        m.saw("cup", 1, 1.0)
        m.looked(1, 50.0, set())
        kept[system.__name__] = bool(m.where("cup", 51.0)[1])
    assert kept == {"ForgetsAtOnce": False, "Newest": True, "Strikes": True, "VestigeToday": True}


def test_three_strikes_and_a_new_sighting_starts_again():
    m = Strikes(SPOTS)
    m.saw("cup", 1, 0.0)
    for t in (1.0, 2.0):
        m.looked(1, t, set())
    m.looked(1, 3.0, {"cup"})
    for t in (4.0, 5.0):
        m.looked(1, t, set())
    assert m.where("cup", 6.0)[1]
    m.looked(1, 7.0, set())
    assert not m.where("cup", 8.0).any()


def test_only_vestige_with_looks_learns_that_a_thing_is_gone():
    for system, stays in ((VestigeToday, True), (VestigeWithLooks, False)):
        m = system(SPOTS)
        m.saw("cup", 1, 0.0)
        for day in range(1, 5):
            m.looked(1, day * 86_400.0, set())
        assert (m.where("cup", 5 * 86_400.0)[1] > 0.5) == stays


def test_vestige_and_the_plain_rule_believe_the_same():
    rng = np.random.default_rng(0)
    plain, engine = Visits(SPOTS), VestigeWithLooks(SPOTS)
    t = 0.0
    for _ in range(150):
        t += float(rng.choice([3.0, 60.0, 4000.0]))
        place = int(rng.integers(3))
        kind = rng.random()
        for m in (plain, engine):
            if kind < 0.15:
                m.saw("cup", place, t)
            elif kind < 0.25:
                m.took("cup", place, t)
            else:
                m.looked(place, t, {"cup"} if kind < 0.4 else {"pan"} if kind < 0.7 else set())
        for cls in ("cup", "pan"):
            assert engine.where(cls, t) == pytest.approx(plain.where(cls, t), abs=1e-9)


def test_eyes_fail_at_the_asked_rate_and_the_same_for_everybody():
    names = ["cup", "pan", "lid"]
    eyes = Eyes(miss=0.2, seed=1)
    calls = [eyes.name("cup", names, p, 0, float(t)) for p in range(20) for t in range(200)]
    assert calls.count(None) / len(calls) == pytest.approx(0.2, abs=0.03)
    assert calls[:50] == [eyes.name("cup", names, 0, 0, float(t)) for t in range(50)]
    assert Eyes().name("cup", names, 0, 0, 0.0) == "cup"


def test_repeated_misses_last_a_session_and_keep_the_same_rate():
    names = ["cup"]
    eyes = Eyes(miss=0.3, repeat=1.0)
    rows = [
        {eyes.name("cup", names, p, s, float(t)) for t in range(10)}
        for p in range(30)
        for s in range(30)
    ]
    assert all(len(r) == 1 for r in rows)
    assert sum(r == {None} for r in rows) / len(rows) == pytest.approx(0.3, abs=0.05)


def test_silence_does_not_win_the_honesty_measure():
    truth = [True, False, False, False]
    silent = honesty([(0.5, t) for t in truth])
    right = honesty([(0.9 if t else 0.02, t) for t in truth])
    assert silent["says gone"] == 0 and silent["says gone but there"] == 0
    assert right["squared error"] < silent["squared error"]
    assert right["truly gone"] == right["says gone"] == 3


def two_days() -> Home:
    """A cup is put on the table on day one and nobody touches it on day two."""
    places = {
        "X_counter.001": (0.0, 0.0, 0.0),
        "X_table.001": (1.0, 0.0, 0.0),
        "X_shelf.001": (3.0, 0.0, 0.0),
    }
    cup = Thing("cup", "X_counter.001", [Move(10.0, 12.0, "X_counter.001", "X_table.001")])
    pan = Thing("pan", "X_shelf.001", [Move(30.0, 32.0, "X_shelf.001", "X_counter.001")])
    kitchen = Kitchen(
        "X",
        places,
        [
            Session("one", 0.0, 60.0, [cup], [Request("cup", 0.0, 10.0, 0)]),
            Session("two", 86_400.0, 60.0, [pan], [Request("pan", 18.0, 30.0, 0)]),
        ],
    )
    return Home(kitchen, fit_prior([kitchen]))


def test_an_untouched_thing_stays_visible_the_next_day():
    world = two_days()
    table = world.places.index("X_table.001")
    assert all("cup" in frame[table] for frame in world.sessions[1][2])
    assert all("pan" not in place for frame in world.sessions[0][2] for place in frame)


@pytest.mark.parametrize("system", [ForgetsAtOnce, Newest, Strikes, VestigeToday, Visits])
def test_a_find_needs_eyes_that_see_the_thing(system):
    world = two_days()
    assert rate(Replay(world, Eyes(), system).run()) > 0
    assert rate(Replay(world, Eyes(miss=1.0), system).run()) == 0
    assert rate(Replay(world, Eyes(confuse=1.0), system).run()) == 0


def test_model_of_repeats_equals_the_default_rule_when_nothing_repeats():
    from benchmarks.memory_test.repeats import state_belief
    from vestige.presence import Rates, belief

    rates = Rates(miss=0.3)
    for visits in ([0], [3], [0, 2], [1, 0, 4]):
        assert state_belief(visits, 0.3, 0.0, rates) == pytest.approx(belief(visits, rates))
    # Just detected, then missed: if misses last, the thing is gone. A visit later it may hide.
    assert state_belief([1], 0.3, 1.0, rates) < state_belief([0, 1], 0.3, 1.0, rates)
