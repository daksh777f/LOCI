# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Looks as well as sightings: a thing can stop being believed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vestige import LocalVestigeClient, Presence, WorldState
from vestige.presence import Rates, belief

CUP, PAN = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
A, B = (0.2, 0.4, 0.5), (0.8, 0.4, 0.5)
MINUTE, DAY = 60_000, 86_400_000
T0 = 1_700_000_000_000


@pytest.fixture
def memory():
    return Presence(LocalVestigeClient(vector_size=4), LocalVestigeClient(vector_size=4))


def see(memory, at, t, vector=CUP):
    memory.saw(WorldState(*at, timestamp_ms=T0 + t, vector=vector))


def look(memory, at, t):
    memory.looked(*at, T0 + t, vector_size=4)


def test_a_sighting_is_believed_and_looks_elsewhere_do_not_matter(memory):
    see(memory, A, 0)
    for i in range(5):
        look(memory, B, DAY * i + MINUTE)
    (found,) = memory.where(CUP)
    assert found.state.x == pytest.approx(0.2)
    assert found.belief == pytest.approx(0.95)
    assert memory.where(PAN) == []


def test_a_miss_lowers_the_belief_and_a_new_sighting_restores_it(memory):
    see(memory, A, 0)
    look(memory, A, DAY)
    lower = memory.where(CUP)[0].belief
    assert 0.5 < lower < 0.95
    see(memory, A, DAY + MINUTE)
    assert memory.where(CUP)[0].belief == pytest.approx(0.95)


def test_the_look_that_shows_the_thing_is_not_a_miss(memory):
    look(memory, A, 0)
    see(memory, A, 0)
    assert memory.where(CUP)[0].belief == pytest.approx(0.95)


def test_a_thing_seen_leaving_is_gone_and_others_stay(memory):
    see(memory, A, 0)
    see(memory, A, 0, PAN)
    memory.gone(*A, T0 + MINUTE, CUP)
    assert memory.where(CUP) == []
    assert memory.where(PAN)[0].belief == pytest.approx(0.95)
    see(memory, A, 2 * MINUTE)
    assert len(memory.where(CUP)) == 1


def test_a_moved_thing_is_believed_at_the_new_spot_first(memory):
    see(memory, A, 0)
    look(memory, A, DAY)
    see(memory, B, DAY)
    assert [round(b.state.x, 1) for b in memory.where(CUP)] == [0.8, 0.2]


def test_many_looks_in_one_visit_are_weaker_when_things_may_stay_hidden():
    hides = Rates(blind=0.076)
    assert belief([0, 9], hides) > 2 * belief([0] + [1] * 9, hides)
    assert belief([0, 9], hides) > 2 * belief([0, 9])  # every look a fresh proof


def test_with_no_reason_to_doubt_the_belief_is_full_or_empty():
    sure = Rates(blind=0.0, miss=0.0, wrong=0.0, leave_visit=0.0, leave_look=0.0)
    assert belief([0], sure) == 1.0
    assert belief([0, 3], sure) == 0.0
    assert belief([0, 1], Rates(miss=0.0, wrong=0.0, leave_visit=0.1)) == 0.0


def test_one_miss_follows_bayes_rule():
    rates = Rates(blind=0.1, miss=0.4, wrong=0.0, leave_visit=0.2, leave_look=0.0)
    missed = 0.8 * (0.1 + 0.9 * 0.4)
    assert belief([0, 1], rates) == pytest.approx(missed / (missed + 0.2))


def test_looks_correct_a_false_sighting_even_when_things_may_stay_hidden():
    never_there = belief([20], Rates(blind=0.06, miss=0.06))
    assert never_there < 0.6
    assert never_there < belief([20], Rates(blind=0.06, miss=0.06, wrong=0.0)) - 0.3


def test_visits_are_split_by_the_gap(memory):
    see(memory, A, 0)
    for i in range(3):
        look(memory, A, DAY + i * MINUTE)
    one_visit = memory.where(CUP)[0].belief
    assert one_visit == pytest.approx(belief([0, 3]))
    look(memory, A, 2 * DAY)
    assert memory.where(CUP)[0].belief == pytest.approx(belief([0, 3, 1]))


def test_the_newest_of_many_sightings_counts(memory):
    for i in range(300):
        see(memory, A, i * MINUTE)
    look(memory, A, 100 * MINUTE)
    assert memory.where(CUP)[0].belief == pytest.approx(0.95)


def test_the_defaults_are_the_measured_ones():
    results = Path(__file__).parents[1] / "benchmarks" / "results"
    misses = json.loads((results / "absence.json").read_text(encoding="utf-8"))["misses"]
    never = misses["dfine"]["2.0 Hz"]["independent"]["at_most_5_percent"]["observed"]
    why = json.loads((results / "absence_why_missed.json").read_text(encoding="utf-8"))
    assert never == pytest.approx(0.076, abs=5e-4)  # quoted at Rates.blind
    assert pytest.approx(1 - why["dfine"]["per_frame"]["observed"], abs=5e-3) == Rates().miss


def test_wrong_use_is_refused():
    client = LocalVestigeClient(vector_size=4)
    with pytest.raises(ValueError, match="two clients"):
        Presence(client, client)
    with pytest.raises(ValueError, match="rate"):
        Rates(blind=1.0)
