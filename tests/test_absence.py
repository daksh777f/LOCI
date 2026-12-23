"""A memory may say No only where it looked, and only as often wrongly as it was allowed to."""

from __future__ import annotations

import numpy as np
import pytest

from vestige.spatial.absence import AbsenceRule, Answer, LowScoreEvidence, choose_threshold

DENSITY = {"cup": 0.05, "sofa": 0.3}  # per square metre


def world(rng: np.random.Generator, rooms: int, per_room: int = 60):
    """Synthetic queries: class, detector score, share seen, the truth, area of the place, room."""
    n = rooms * per_room
    room = np.repeat(np.arange(rooms), per_room)
    label = rng.choice(["cup", "sofa"], n)
    area = rng.choice([1.0, 4.0], n)
    present = rng.random(n) < 1 - np.exp(
        -np.where(label == "sofa", DENSITY["sofa"], DENSITY["cup"]) * area
    )
    seen = rng.uniform(0, 1, n)
    # Rooms differ in how well the detector works, as real rooms do.
    skill = rng.uniform(0.3, 0.9, rooms)[room]
    score = np.where(present & (rng.random(n) < seen), rng.beta(6 * skill, 3, n), 0.0)
    score = np.maximum(score, np.where(rng.random(n) < 0.3, rng.beta(1, 9, n), 0.0))
    return label, score, seen, present, area, room


def fit(rng: np.random.Generator) -> LowScoreEvidence:
    return LowScoreEvidence.fit(*world(rng, 60)[:5])


def test_low_scores_count_against_absence_and_unseen_places_change_nothing():
    e = fit(np.random.default_rng(0))
    s = e(["cup"] * 3, [0.0, 0.2, 0.6], [1.0, 1.0, 1.0], [1, 1, 1])
    assert s[0] > s[1] >= s[2]
    unseen = e(["cup", "cup"], [0.0, 0.6], [0.0, 0.0], [1, 1])
    assert unseen[0] == pytest.approx(unseen[1])  # only the class is left to go by
    looked = e(["cup", "cup"], [0.0, 0.0], [0.2, 0.9], [1, 1])
    assert looked[1] > looked[0]


def test_common_classes_and_large_places_need_more_evidence():
    e = fit(np.random.default_rng(1))
    cup, sofa, large = e(["cup", "sofa", "sofa"], [0.0] * 3, [0.5] * 3, [1.0, 1.0, 4.0])
    assert cup > sofa > large


def test_density_is_recovered_from_places_of_two_sizes():
    e = LowScoreEvidence.fit(*world(np.random.default_rng(5), 400)[:5])
    for label, d in DENSITY.items():
        assert e.density[label] == pytest.approx(d, rel=0.1)


def test_wrong_no_stays_below_the_target_on_average_in_new_rooms():
    rng = np.random.default_rng(2)
    e = fit(rng)
    wrong = []
    for _ in range(150):
        label, score, seen, present, area, room = world(rng, 50)
        s = e(label, score, seen, area)
        cal = room < 30
        t = choose_threshold(s[cal], present[cal], room[cal], target=0.1)
        new = ~cal & present
        wrong.append(np.mean([(s[new & (room == k)] >= t).mean() for k in np.unique(room[new])]))
    assert 0.05 < np.mean(wrong) <= 0.1 + 2 * np.std(wrong) / np.sqrt(len(wrong))


def test_too_few_rooms_means_never_no():
    # With 5 rooms even zero observed errors cannot support a 10 % promise: (0 + 1) / 6 > 0.1.
    s = np.arange(10.0)
    t = choose_threshold(s, np.ones(10, bool), np.repeat(np.arange(5), 2), target=0.1)
    assert t == np.inf


def test_ties_are_not_split():
    # Every query has the same evidence, so a finite threshold would call all of them No.
    room = np.repeat(np.arange(40), 5)
    assert choose_threshold(np.zeros(200), np.ones(200, bool), room, target=0.1) == np.inf


def test_answers():
    e = fit(np.random.default_rng(3))
    rule = AbsenceRule(
        evidence=e, threshold=float(e(["cup"], [0.0], [0.6], [1.0])[0]), detection=0.5
    )
    assert rule.answer("cup", top_score=0.7, seen_fraction=0.1, area_m2=1.0) is Answer.YES
    assert rule.answer("cup", top_score=0.0, seen_fraction=0.9, area_m2=1.0) is Answer.NO
    assert rule.answer("cup", top_score=0.0, seen_fraction=0.2, area_m2=1.0) is Answer.CANNOT_SAY
    assert rule.answer("cup", top_score=0.0, seen_fraction=0.0, area_m2=1.0) is Answer.CANNOT_SAY
    assert rule.answer("piano", top_score=0.0, seen_fraction=0.9, area_m2=1.0) is Answer.CANNOT_SAY


def test_never_looked_is_never_no_even_for_a_rare_class():
    e = fit(np.random.default_rng(4))
    rule = AbsenceRule(evidence=e, threshold=-np.inf, detection=0.5)
    assert rule.answer("cup", top_score=0.0, seen_fraction=0.01, area_m2=1.0) is Answer.CANNOT_SAY


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="target"):
        choose_threshold(np.zeros(3), np.ones(3, bool), np.arange(3), target=0.0)
    with pytest.raises(ValueError, match="present and absent"):
        LowScoreEvidence.fit(["cup"], [0.1], [1.0], [True], [1.0])
    with pytest.raises(ValueError, match="area_m2"):
        fit(np.random.default_rng(6))(["cup"], [0.0], [1.0], [0.0])
