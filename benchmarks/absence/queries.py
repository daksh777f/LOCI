"""Rooms, regions, windows, and which queries truly have the object.

A query is (class, region B, window W): "was there a <class> in B during W?"
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from benchmarks.absence.classes import CLASSES, MAX_S
from benchmarks.absence.geometry import Views, corners
from benchmarks.absence.remote import DATA

SIDES_M = (1.0, 2.0)
WINDOWS_S = (5.0, 15.0, None)  # None: the whole recording
VOXEL_M = 0.25
HEIGHT_M = 2.0  # a region is a column from the floor to this height
RGB_TO_DEPTH = 256 / 640


def load(video: str) -> dict:
    with np.load(DATA / "rooms" / f"{video}.npz", allow_pickle=False) as z:
        room = {k: z[k] for k in z.files}
    keep = room["t"] - room["t"][0] <= MAX_S  # three development rooms were stored whole
    for k in ("t", "R", "p", "K", "depth_mm"):
        room[k] = room[k][keep]
    for k in ("det_dfine", "det_owlvit"):
        room[k] = room[k][room[k][:, 0] < keep.sum()]
    return room


def hull(points: np.ndarray) -> np.ndarray:
    """Convex hull, counter-clockwise (monotone chain)."""
    pts = np.unique(np.round(points, 4), axis=0)

    def half(seq):
        out: list = []
        for p in seq:
            while len(out) > 1:
                (ax, ay), (bx, by) = out[-2], out[-1]
                if (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax) > 0:
                    break
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(pts) + half(pts[::-1]))


def in_hull(h: np.ndarray, p: np.ndarray) -> np.ndarray:
    e, d = np.roll(h, -1, 0) - h, p[:, None] - h[None]
    return (e[None, :, 0] * d[..., 1] - e[None, :, 1] * d[..., 0] >= -1e-9).all(1)


@dataclass
class Room:
    video: str
    raw: dict
    views: Views
    floor: float
    voxels: np.ndarray  # n x 3 centres
    seen: np.ndarray  # frames x voxels
    det: dict = field(default_factory=dict)  # detector -> located detections

    @property
    def footprints(self) -> list[np.ndarray]:
        r = self.raw
        return [
            corners(c, s, a)[:, :2]
            for c, s, a in zip(r["box_center"], r["box_size"], r["box_axes"], strict=True)
        ]


def voxels_seen(views: Views, pts: np.ndarray, tol: float = 0.05) -> np.ndarray:
    """frames x points: the camera saw this point (empty space or surface), not blocked."""
    uvz = views.project(pts)
    w, h = views.w, views.h
    cols = len(np.unique(views.u))
    grid = views.depth.reshape(len(views.t), -1, cols)
    u = np.floor(uvz[..., 0] / (w / cols)).astype(int)
    v = np.floor(uvz[..., 1] / (h / grid.shape[1])).astype(int)
    ok = (uvz[..., 2] > 0.05) & (u >= 0) & (u < cols) & (v >= 0) & (v < grid.shape[1])
    f = np.arange(len(views.t))[:, None]
    d = grid[f, np.where(ok, v, 0), np.where(ok, u, 0)]
    with np.errstate(invalid="ignore"):
        return ok & (d >= uvz[..., 2] - tol - 0.02 * np.nan_to_num(d))


def locate(room: dict, views: Views, rows: np.ndarray, depth_half: np.ndarray) -> np.ndarray:
    """Detections as (frame, class, score, x, y, z): the estimated object centre.

    Median depth over the middle half of the box, then pushed back horizontally by half the
    typical depth of the class, because the camera sees the front surface.
    """
    out = np.full((len(rows), 6), np.nan)
    out[:, :3] = rows[:, :3]
    f = rows[:, 0].astype(int)
    x0, y0, x1, y1 = (rows[:, 3:7] * RGB_TO_DEPTH).T
    w, h = room["depth_mm"].shape[2], room["depth_mm"].shape[1]
    for i in range(len(rows)):
        a, b = x0[i] * 0.75 + x1[i] * 0.25, x0[i] * 0.25 + x1[i] * 0.75
        c, d = y0[i] * 0.75 + y1[i] * 0.25, y0[i] * 0.25 + y1[i] * 0.75
        a, b = int(np.clip(a, 0, w - 1)), int(np.clip(b, 1, w))
        c, d = int(np.clip(c, 0, h - 1)), int(np.clip(d, 1, h))
        z = room["depth_mm"][f[i], c : max(d, c + 1) : 2, a : max(b, a + 1) : 2]
        z = z[z > 50]
        if not len(z):
            continue
        depth = float(np.median(z)) / 1000
        k = views.K[f[i]]
        u, v = np.clip((x0[i] + x1[i]) / 2, 0, w), np.clip((y0[i] + y1[i]) / 2, 0, h)
        cam = np.array([(u - k[4]) / k[2], (v - k[5]) / k[3], 1.0])
        ray = views.R[f[i]].T @ cam
        p = views.org[f[i]] + ray * depth
        flat = ray[:2] / max(np.linalg.norm(ray[:2]), 1e-6)
        p[:2] += flat * depth_half[int(rows[i, 1])]
        out[i, 3:] = p
    return out[np.isfinite(out[:, 3])]


def open_room(video: str, depth_half: np.ndarray, min_score: dict[str, float]) -> Room:
    raw = load(video)
    views = Views(raw)
    pts = views.points()
    z = pts[..., 2][np.isfinite(pts[..., 2])]
    floor = float(np.percentile(z, 1))
    room = Room(video, raw, views, floor, np.empty((0, 3)), np.empty((0, 0)))
    ground = np.concatenate([*room.footprints, views.org[:, :2]])
    lo, hi = ground.min(0) - 0.01, ground.max(0)
    side = max(SIDES_M)
    n = np.ceil((hi - lo) / side).astype(int) * int(side / VOXEL_M)
    ax = [lo[i] + (np.arange(n[i]) + 0.5) * VOXEL_M for i in (0, 1)]
    az = floor + (np.arange(int(HEIGHT_M / VOXEL_M)) + 0.5) * VOXEL_M
    room.voxels = np.stack(np.meshgrid(*ax, az, indexing="ij"), -1).reshape(-1, 3)
    room.seen = voxels_seen(views, room.voxels)
    for name, floor_score in min_score.items():
        rows = raw[f"det_{name}"]
        room.det[name] = locate(raw, views, rows[rows[:, 2] >= floor_score], depth_half)
    return room


def cells(room: Room, side: float) -> np.ndarray:
    """Lower corners of the ``side`` m cells whose centre is inside the annotated room."""
    ground = np.concatenate([*room.footprints, room.views.org[:, :2]])
    lo = room.voxels[:, :2].min(0) - VOXEL_M / 2
    span = room.voxels[:, :2].max(0) + VOXEL_M / 2 - lo
    n = np.round(span / side).astype(int)
    c = np.stack(np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing="ij"), -1).reshape(-1, 2)
    c = lo + c * side
    return c[in_hull(hull(ground), c + side / 2)]


def windows(room: Room, length: float | None) -> list[np.ndarray]:
    t = room.views.t - room.views.t[0]
    if length is None:
        return [np.arange(len(t))]
    k = (t // length).astype(int)
    out = [np.nonzero(k == i)[0] for i in range(k.max() + 1)]
    return [w for w in out if len(w) >= 0.6 * length * 2]  # drop a short tail


def overlap_area(poly: np.ndarray, lo: np.ndarray, side: float) -> float:
    """Area of a convex footprint inside an axis-aligned square (clipping)."""
    pts = list(hull(poly))
    for axis, bound, sign in ((0, lo[0], 1), (0, lo[0] + side, -1), (1, lo[1], 1),
                              (1, lo[1] + side, -1)):  # fmt: skip
        out = []
        for a, b in zip(pts, pts[1:] + pts[:1], strict=True):
            da, db = sign * (a[axis] - bound), sign * (b[axis] - bound)
            if da >= 0:
                out.append(a)
            if da * db < 0:
                out.append(a + (b - a) * da / (da - db))
        pts = out
        if len(pts) < 3:
            return 0.0
    x, y = np.array(pts).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def truth(room: Room, lo: np.ndarray, side: float) -> dict[int, tuple[str, np.ndarray]]:
    """Per class annotated in this room: 'present' with its instances, 'empty' or 'unclear'."""
    r, out = room.raw, {}
    cen = r["box_center"][:, :2]
    inside = ((cen >= lo) & (cen < lo + side)).all(1)
    touch = np.array([overlap_area(f, lo, side) > 0.01 for f in room.footprints], bool)
    for c in np.unique(r["box_class"]):
        m = r["box_class"] == c
        if (m & inside).any():
            out[int(c)] = ("present", np.nonzero(m & inside)[0])
        elif (m & touch).any():
            out[int(c)] = ("unclear", np.empty(0, int))
        else:
            out[int(c)] = ("empty", np.empty(0, int))
    return out


def gap(det: np.ndarray, lo: np.ndarray, side: float) -> np.ndarray:
    """Distance from the estimated object centres to the region (0 inside), metres."""
    return np.linalg.norm(
        np.maximum(np.maximum(lo - det[:, 3:5], det[:, 3:5] - lo - side), 0), axis=1
    )


__all__ = ["CLASSES", "Room", "cells", "gap", "load", "open_room", "truth", "windows"]
