# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Sightline memory: seen, occluded and never-looked must stay distinguishable."""

from __future__ import annotations

import numpy as np
import pytest

from vestige.spatial.sightline import Camera, SightlineIndex, coarse_depth, rotation_matrix

CAM = Camera(fx=500, fy=500, cx=320, cy=240, width=640, height=480)
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])  # camera looks along world +z
TURNED = np.array([0.0, 1.0, 0.0, 0.0])  # 180 degrees about y: looks along world -z


def _wall(distance: float) -> np.ndarray:
    return np.full((120, 160), distance, dtype=np.float32)


def test_box_in_front_of_the_wall_is_seen():
    ix = SightlineIndex(CAM)
    ix.add(1000, np.zeros(3), IDENTITY, _wall(4.0))
    cov = ix.coverage(np.array([0, 0, 2.0]), 0.2)
    assert cov.observations == [0]
    assert cov.seen_fraction == 1.0
    assert cov.last_seen_ms == 1000


def test_box_behind_the_wall_is_not_seen():
    ix = SightlineIndex(CAM)
    ix.add(1000, np.zeros(3), IDENTITY, _wall(1.5))
    cov = ix.coverage(np.array([0, 0, 3.0]), 0.2)
    assert cov.observations == []
    assert cov.seen_fraction == 0.0
    assert cov.last_seen_ms is None


def test_standing_next_to_a_box_is_not_looking_at_it():
    ix = SightlineIndex(CAM)
    ix.add(1000, np.zeros(3), TURNED, _wall(4.0))
    assert ix.coverage(np.array([0, 0, 1.0]), 0.2).observations == []


def test_missing_depth_is_not_evidence():
    ix = SightlineIndex(CAM)
    ix.add(1000, np.zeros(3), IDENTITY, _wall(0.0))
    assert ix.coverage(np.array([0, 0, 2.0]), 0.2).seen_fraction == 0.0


def test_window_selects_observations_and_last_seen():
    ix = SightlineIndex(CAM)
    for t in (1000, 2000, 3000):
        ix.add(t, np.zeros(3), IDENTITY, _wall(4.0))
    cov = ix.coverage(np.array([0, 0, 2.0]), 0.2, (1500, 2500))
    assert cov.observations == [1]
    assert cov.last_seen_ms == 2000
    assert ix.coverage(np.array([0, 0, 2.0]), 0.2, (4000, 5000)).last_seen_ms is None


def test_empty_index_never_looked():
    cov = SightlineIndex(CAM).coverage(np.zeros(3), 0.5)
    assert cov.observations == [] and cov.seen_fraction == 0.0


def test_default_grid_is_48_bytes():
    assert coarse_depth(_wall(2.0), (8, 6), 50).nbytes == 48


def test_rotation_is_camera_to_world():
    half = np.sqrt(0.5)
    r = rotation_matrix(np.array([0, half, 0, half]))  # +90 degrees about y
    np.testing.assert_allclose(r @ np.array([0, 0, 1.0]), [1, 0, 0], atol=1e-12)


def test_zero_quaternion_is_rejected():
    with pytest.raises(ValueError, match="quaternion"):
        rotation_matrix(np.zeros(4))
