# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The plug-in benchmark: what a rule receives, and what it can do wrong."""

from __future__ import annotations

from types import ModuleType

import numpy as np
import pytest

from benchmarks.absence import bench


def _room(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    present = rng.random(200) < 0.3
    out: dict = {"present": present}
    for det in bench.DETECTORS:
        seen = np.where(present, rng.uniform(0, 0.6, 200), rng.uniform(0.2, 1, 200))
        out |= {f"{det}/q/seen": seen, f"{det}/q/reported": np.arange(200) % 10 == 0}
        out |= {f"{det}/s/{k}": rng.random(200) for k in bench.AGAINST.values()}
    return out


def _rule(**functions) -> ModuleType:
    m = ModuleType("rule")
    vars(m).update(functions)
    return m


def test_a_rule_never_receives_the_answers():
    asked: list[set] = []

    def evidence(q, fitted):
        asked.append(set(q))
        return q["seen"]

    rooms = [_room(i) for i in range(3)]
    out = bench.run(_rule(fit=lambda q: q["present"].mean(), evidence=evidence), rooms, rooms)
    assert asked and all(k == {"seen", "reported"} for k in asked)
    assert (out["dfine"][0][::10] == bench.NEVER).all()  # a reported object never gets a No


def test_a_better_rule_scores_higher(monkeypatch):
    monkeypatch.setattr(bench, "BOOT", 50)
    rooms = [_room(i) for i in range(8)]
    res = bench.compare(bench.run(_rule(evidence=lambda q: q["seen"]), [], rooms), rooms)
    known = res["Share of the place seen"]  # random numbers in this test
    assert known["yours_minus_this"][0] > 0 and known["interval"][0][0] > 0
    assert "**yours**" in bench.table(res)


def test_a_rule_must_answer_every_question():
    with pytest.raises(ValueError, match="finite numbers"):
        bench.run(_rule(evidence=lambda q: q["seen"][:5]), [], [_room(0)])
