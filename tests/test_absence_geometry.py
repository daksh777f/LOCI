"""The visibility function against scenes whose answer is known."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.absence.geometry import Views, quarter_turns, unturn, visible
from benchmarks.absence.queries import hull, in_hull, overlap_area, voxels_seen


def _room(depth_m: np.ndarray) -> dict:
    """One camera at the origin looking along world +y, z up."""
    r = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # x right, y down, z forward
    return {
        "t": np.array([0.0]),
        "R": r[None],
        "p": np.zeros((1, 3)),
        "K": np.array([[256, 192, 210.0, 210.0, 128.0, 96.0]]),
        "depth_mm": (depth_m * 1000).astype(np.uint16)[None],
    }


@pytest.mark.parametrize(
    ("wall_m", "expect"), [(1.0, "blocked"), (2.0, "on"), (4.0, "past"), (0.0, "unknown")]
)
def test_what_depth_says_about_a_box(wall_m, expect):
    v = visible(Views(_room(np.full((192, 256), wall_m))), [0, 2.0, 0], [0.5, 0.5, 0.5])
    assert v["hit"][0] > 50
    assert (v["clear"][0] > 0) == (expect in ("on", "past"))
    assert (v["on"][0] > 0.8 * v["hit"][0]) == (expect == "on")
    assert (v["past"][0] > 0.8 * v["hit"][0]) == (expect == "past")


def test_box_behind_the_camera_is_not_hit():
    v = visible(Views(_room(np.full((192, 256), 4.0))), [0, -2.0, 0], [0.5, 0.5, 0.5])
    assert v["hit"][0] == 0


def test_points_in_front_of_a_wall_are_seen_and_behind_are_not():
    views = Views(_room(np.full((192, 256), 2.0)))
    seen = voxels_seen(views, np.array([[0, 1.0, 0], [0, 3.0, 0], [0, -1.0, 0]]))
    assert seen[0].tolist() == [True, False, False]


@pytest.mark.parametrize("k", range(4))
def test_boxes_return_to_the_unturned_image(k):
    a = np.zeros((480, 640), np.uint8)
    a[100:120, 300:350] = 1
    y, x = np.nonzero(np.rot90(a, k))
    box = np.array([[x.min(), y.min(), x.max() + 1, y.max() + 1]], float)
    assert unturn(box, k, 640, 480)[0].tolist() == [300, 100, 350, 120]


def test_upright_camera_needs_no_turn():
    assert quarter_turns(_room(np.zeros((192, 256)))["R"][0]) == 0


def test_footprint_overlap():
    square = np.array([[0, 0], [2, 0], [2, 2], [0, 2.0], [1, 1]])
    assert overlap_area(square, np.array([1.0, 1.0]), 1.0) == pytest.approx(1.0)
    assert overlap_area(square, np.array([1.5, 1.5]), 1.0) == pytest.approx(0.25)
    assert overlap_area(square, np.array([5.0, 5.0]), 1.0) == 0
    assert in_hull(hull(square), np.array([[1.0, 1.0], [3.0, 1.0]])).tolist() == [True, False]
