# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Sightline memory: index what each observation looked at, not where the robot stood.

Every observation stores its camera pose and a coarse depth grid (48 bytes at the
default 8 x 6). That is enough to answer, for a 3D box and a time window:

* which observations saw the box, taking occlusion into account;
* how much of the box was seen, and when it was last seen.

So "I looked and nothing matched" can be told apart from "I never looked".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_STEP_M = 0.04  # one depth unit; uint8 covers 0.04 to 10.2 m, and 0 means "no reading"


@dataclass(frozen=True)
class Camera:
    """Pinhole intrinsics in pixels."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass(frozen=True)
class Coverage:
    """Evidence that a box was looked at during a time window."""

    seen_fraction: float
    """Share of the box's sample points seen by at least one observation."""
    observations: list[int]
    """Indices of the observations that looked at the box."""
    last_seen_ms: int | None
    """Time of the latest such observation, or None if nothing looked at the box."""


def rotation_matrix(quat_xyzw: np.ndarray) -> np.ndarray:
    """Camera-to-world rotation from a quaternion in (x, y, z, w) order."""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("quaternion must be finite and non-zero")
    x, y, z, w = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def coarse_depth(depth_m: np.ndarray, grid: tuple[int, int], percentile: float) -> np.ndarray:
    """Reduce a depth image (metres, 0 = no reading) to a (rows, cols) uint8 grid.

    A cell with readings in fewer than half of its pixels is stored as 0: unknown.
    """
    cols, rows = grid
    out = np.zeros((rows, cols), dtype=np.uint8)
    for r, band in enumerate(np.array_split(depth_m, rows, axis=0)):
        for c, cell in enumerate(np.array_split(band, cols, axis=1)):
            valid = cell[cell > 0]
            if valid.size * 2 >= cell.size:
                units = np.floor(np.percentile(valid, percentile) / _STEP_M)
                out[r, c] = np.uint8(np.clip(units, 1, 255))
    return out


def box_points(center: np.ndarray, half: float, n: int = 5) -> np.ndarray:
    """n**3 sample points on a regular grid strictly inside a cube."""
    offsets = (np.arange(n) + 0.5) / n * 2 - 1
    g = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), axis=-1).reshape(-1, 3)
    points: np.ndarray = np.asarray(center, dtype=np.float64) + half * g
    return points


class SightlineIndex:
    """Append-only log of sightlines with retrospective visibility queries."""

    def __init__(
        self,
        camera: Camera,
        *,
        grid: tuple[int, int] = (8, 6),
        percentile: float = 50,
        tolerance_m: float = 0.1,
        min_range_m: float = 0.3,
        max_range_m: float = 5.0,
    ) -> None:
        self.camera = camera
        self.grid = grid
        self.percentile = percentile
        self.tolerance_m = tolerance_m
        self.min_range_m = min_range_m
        self.max_range_m = max_range_m
        self._ts: list[int] = []
        self._pos: list[np.ndarray] = []
        self._rot: list[np.ndarray] = []
        self._depth: list[np.ndarray] = []
        self._stacked: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self._ts)

    def add(
        self,
        timestamp_ms: int,
        position: np.ndarray,
        quat_xyzw: np.ndarray,
        depth_m: np.ndarray,
    ) -> int:
        """Store one observation and return its index."""
        self._ts.append(int(timestamp_ms))
        self._pos.append(np.asarray(position, dtype=np.float64))
        self._rot.append(rotation_matrix(quat_xyzw))
        self._depth.append(coarse_depth(np.asarray(depth_m), self.grid, self.percentile))
        self._stacked = None
        return len(self._ts) - 1

    def _arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Times, rotations, positions and depth grids as arrays, rebuilt after inserts."""
        if self._stacked is None:
            self._stacked = (
                np.asarray(self._ts, dtype=np.int64),
                np.stack(self._rot),
                np.stack(self._pos),
                np.stack(self._depth),
            )
        return self._stacked

    def _in_window(self, window_ms: tuple[int, int] | None) -> np.ndarray:
        ts = np.asarray(self._ts, dtype=np.int64)
        if window_ms is None:
            return np.arange(len(ts))
        return np.flatnonzero((ts >= window_ms[0]) & (ts <= window_ms[1]))

    def visible(self, points: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Boolean matrix (observations, points): which observation saw which point."""
        if len(idx) == 0:
            return np.zeros((0, len(points)), dtype=bool)
        _, rot, pos, _ = self._arrays()
        return self.unoccluded(idx, *project(self.camera, rot[idx], pos[idx], points))

    def unoccluded(
        self, idx: np.ndarray, u: np.ndarray, v: np.ndarray, z: np.ndarray
    ) -> np.ndarray:
        """As ``visible``, for points already projected into the observations ``idx``."""
        depth = self._arrays()[3]
        inside = in_view(self.camera, u, v, z, self.min_range_m, self.max_range_m)
        cols, rows = self.grid
        c = np.clip(np.nan_to_num(u) / self.camera.width * cols, 0, cols - 1).astype(np.int64)
        r = np.clip(np.nan_to_num(v) / self.camera.height * rows, 0, rows - 1).astype(np.int64)
        stored = depth[np.asarray(idx)[:, None], r, c] * _STEP_M
        seen: np.ndarray = inside & (stored > 0) & (z <= stored + self.tolerance_m)
        return seen

    def coverage(
        self,
        center: np.ndarray,
        half: float,
        window_ms: tuple[int, int] | None = None,
        *,
        min_fraction: float = 0.25,
    ) -> Coverage:
        """What the memory can say about a cube during a time window.

        ``observations`` lists those that saw at least ``min_fraction`` of the cube.
        An empty list means the robot never looked, so a failed search proves nothing.
        """
        idx = self._in_window(window_ms)
        vis = self.visible(box_points(center, half), idx)
        looked = idx[vis.mean(axis=1) >= min_fraction]
        return Coverage(
            seen_fraction=float(vis.any(axis=0).mean()) if len(idx) else 0.0,
            observations=[int(i) for i in looked],
            last_seen_ms=max(self._ts[i] for i in looked) if len(looked) else None,
        )


def project(
    camera: Camera, rot: np.ndarray, pos: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points into every camera. Returns u, v (pixels) and depth z."""
    rel = np.asarray(points)[None, :, :] - pos[:, None, :]
    cam = np.einsum("nij,nki->nkj", rot, rel)  # world to camera: R transposed
    z = cam[..., 2]
    safe = np.where(z > 1e-6, z, np.nan)
    u = camera.fx * cam[..., 0] / safe + camera.cx
    v = camera.fy * cam[..., 1] / safe + camera.cy
    return u, v, z


def in_view(
    camera: Camera, u: np.ndarray, v: np.ndarray, z: np.ndarray, near: float, far: float
) -> np.ndarray:
    """True where a projected point lies in the image and in the depth range."""
    return (z >= near) & (z <= far) & (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
