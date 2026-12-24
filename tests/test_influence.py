# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import itertools

import pytest

from vestige.influence import influence


def newest_place(memories: list[tuple[str, int]]) -> str:
    return max(memories, key=lambda m: m[1])[0] if memories else "search"


def test_only_the_deciding_memory_is_a_cause() -> None:
    report = influence(newest_place, [("table", 1), ("shelf", 3), ("sink", 2)])
    assert report.action == "shelf"
    assert report.causes == (1,)
    assert report.without == ("shelf", "sink", "shelf")
    assert report.used_memory


def test_two_equal_memories_hide_each_other_but_memory_was_used() -> None:
    report = influence(newest_place, [("shelf", 3), ("shelf", 3)])
    assert report.causes == ()
    assert report.used_memory


def test_a_policy_that_ignores_memory_has_no_cause() -> None:
    report = influence(lambda memories: "search", [("shelf", 3)])
    assert report.causes == ()
    assert not report.used_memory


def test_a_policy_that_is_not_repeatable_is_refused() -> None:
    step = itertools.count()
    with pytest.raises(ValueError, match="not repeatable"):
        influence(lambda memories: next(step), [("shelf", 3)])
