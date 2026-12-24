"""The robot test (docs/ROBOT_PLAN.md) on a small invented room."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.robot import evaluate as ev
from benchmarks.robot.align import SIZE, compare, heights

K = np.array([[100.0, 0, 32], [0, 100.0, 24], [0, 0, 1]])
TABLE = np.array([[0, 0, 1.0], [2, 0, 1.0], [2, 2, 1.0], [0, 2, 1.0]])


def down(x: float, y: float, z: float = 2.0) -> np.ndarray:
    """A camera at (x, y, z) that looks straight down."""
    m = np.diag([1.0, -1.0, -1.0, 1.0])
    m[:3, 3] = x, y, z
    return m


def visit(objects: list, found: list, cameras: list[np.ndarray], reading: float = 1.0) -> ev.Visit:
    rows = np.array(found, float).reshape(-1, 5)
    return ev.Visit(
        pose=np.array(cameras),
        depth=np.full((len(cameras), 48, 64), reading),
        K=K,
        found={"dfine": rows, "owlvit": rows},
        objects=np.array(objects, float).reshape(-1, 4),
        surfaces=[TABLE],
    )


def test_a_place_is_seen_only_in_view_and_not_behind_something() -> None:
    p = np.array([1.0, 1.0, 1.0])
    first = np.arange(1)
    assert ev.seen(visit([], [], [down(1, 1)]), p, first) == 1.0
    assert ev.seen(visit([], [], [down(5, 5)]), p, first) == 0.0
    assert ev.seen(visit([], [], [down(1, 1)], reading=0.5), p, first) == 0.0  # blocked
    assert ev.seen(visit([], [], [down(1, 1)], reading=0.0), p, first) == 0.0  # no reading


def test_a_box_is_placed_on_the_map() -> None:
    box = np.array([[25, 0.9, 27, 19, 37, 29]])
    got = ev.on_map(box, np.full((48, 64), 1.0), K, down(1, 1))
    assert got[0] == pytest.approx([25, 0.9, 1.0, 1.0])


def test_truth_needs_a_labelled_surface_and_a_clear_distance() -> None:
    v = visit([(25, 1.0, 1.0, 1.0), (6, 0.5, 0.5, 1.0)], [], [down(1, 1)])
    say = lambda n, x, y, z=1.0: ev.truth(v, "dfine", n, np.array([x, y, z]))  # noqa: E731
    assert say(25, 1.1, 1.0) == "there"
    assert say(25, 1.2, 1.0) == "moved a little"
    assert say(25, 1.8, 1.0) == "gone"
    assert say(25, 3.0, 1.0) == "surface not labelled"
    assert say(25, 1.8, 1.0, 0.7) == "surface not labelled"
    assert say(21, 0.5, 0.5) == "another object of that name"  # both are "Bottle"


def test_questions_and_counts() -> None:
    """The mug stays and is missed once, the bottle leaves, the far place is never in view."""
    old = visit(
        [(25, 1.0, 1.0, 1.0), (6, 1.1, 0.8, 1.0), (11, 0.1, 1.9, 1.0)],
        [(25, 0.9, 1.0, 1.0, 0), (6, 0.9, 1.1, 0.8, 0)],
        [down(1, 1)],
    )
    new = visit([(25, 1.0, 1.0, 1.0)], [(25, 0.9, 1.0, 1.0, 0)], [down(1, 1)] * 5)
    rows = [r for r in ev.ask({1: old, 2: new}, (2,)) if r["detector"] == "dfine"]
    parts = [r for r in rows if r["time"] == "part"]
    assert len(parts) == 15
    c = ev.count(parts)
    assert (c["well_seen_there"], c["wrong_gone"]) == (5, 4)
    assert (c["well_seen_gone"], c["right_gone"]) == (5, 5)
    assert c["hardly_seen"] == 5
    assert {r["object"] for r in parts if r["stored"]} == {25, 6}
    whole = ev.count([r for r in rows if r["time"] == "visit"])
    assert (whole["well_seen_there"], whole["wrong_gone"]) == (1, 0)


@pytest.mark.parametrize(
    ("there", "wrong", "gone", "right", "answer"),
    [
        (20, 2, 20, 10, "holds"),
        (20, 3, 20, 20, "does not hold"),
        (20, 0, 20, 9, "does not hold"),
        (9, 0, 20, 20, "too few cases"),
        (20, 0, 9, 9, "too few cases"),
    ],
)
def test_the_verdict_can_fail(there: int, wrong: int, gone: int, right: int, answer: str) -> None:
    c = {"well_seen_there": there, "wrong_gone": wrong}
    assert ev.verdict(c | {"well_seen_gone": gone, "right_gone": right}) == answer


def test_height_map_of_a_flat_counter() -> None:
    a = heights(np.array([down(0, 0)]), np.full((1, 48, 64), 1.0), K)
    assert np.nanmax(a) == np.nanmin(a) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("cells", "up", "same"), [((0, 0), 0.0, True), ((4, 0), 0.0, False), ((0, 0), 0.05, False)]
)
def test_a_shifted_map_is_noticed(cells: tuple[int, int], up: float, same: bool) -> None:
    room = np.full((SIZE, SIZE), np.nan)
    room[200:280, 200:280] = 0.9
    room[230:250, 210:240] = 1.1
    got = compare(room, np.roll(room, cells, axis=(0, 1)) + up)
    assert got["shift_m"] == pytest.approx(cells[0] * 0.025)
    assert got["height_m"] == pytest.approx(-up)
    assert got["same_map"] is same
