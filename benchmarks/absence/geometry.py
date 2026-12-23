"""What a depth camera could see of a box: the one visibility function used everywhere.

It serves two purposes: fitting the detector's miss rate on real annotated objects, and scoring an
imaginary object placed where the memory is asked about. Using the same code for both keeps the
two comparable.
"""

from __future__ import annotations

import numpy as np

STEP = 4  # depth is read at every 4th pixel: 64 x 48 rays per frame
TOL_M, TOL_REL = 0.05, 0.02  # depth noise allowance: 5 cm + 2 %


class Views:
    """Rays and depths of the frames of one room."""

    def __init__(self, room: dict, frames: np.ndarray | None = None) -> None:
        idx = np.arange(len(room["t"])) if frames is None else frames
        self.t = room["t"][idx]
        self.R, self.p, self.K = room["R"][idx], room["p"][idx], room["K"][idx]
        h, w = room["depth_mm"].shape[1:]
        self.w, self.h = w, h
        v, u = np.mgrid[STEP // 2 : h : STEP, STEP // 2 : w : STEP]
        self.u, self.v = u.ravel().astype(float), v.ravel().astype(float)
        d = room["depth_mm"][idx][:, v.ravel(), u.ravel()].astype(np.float32) / 1000
        self.depth = np.where((d > 0.05) & (d < 5.0), d, np.nan)  # beyond 5 m: unknown
        fx, fy, cx, cy = self.K[:, 2], self.K[:, 3], self.K[:, 4], self.K[:, 5]
        cam = np.stack(
            [
                (self.u[None] - cx[:, None]) / fx[:, None],
                (self.v[None] - cy[:, None]) / fy[:, None],
                np.ones((len(idx), len(self.u))),
            ],
            2,
        )
        # camera = R world + p, so world = R^T (camera - p); depth is along the optical axis
        self.dir = np.einsum("fji,fnj->fni", self.R, cam).astype(np.float32)
        self.org = -np.einsum("fji,fj->fi", self.R, self.p).astype(np.float32)

    def points(self) -> np.ndarray:
        """World point of every ray (NaN where depth is unknown): frames x rays x 3."""
        return self.org[:, None] + self.dir * self.depth[..., None]

    def project(self, pts: np.ndarray) -> np.ndarray:
        """World points (n x 3) to (frames x n x 3): u, v in depth pixels, and depth."""
        q = np.einsum("fij,nj->fni", self.R, pts) + self.p[:, None]
        z = np.maximum(q[..., 2], 1e-6)
        k = self.K
        return np.stack(
            [
                q[..., 0] / z * k[:, 2, None] + k[:, 4, None],
                q[..., 1] / z * k[:, 3, None] + k[:, 5, None],
                q[..., 2],
            ],
            -1,
        )


def corners(center: np.ndarray, size: np.ndarray, axes: np.ndarray) -> np.ndarray:
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    return s * (np.asarray(size) / 2) @ axes + center


def visible(views: Views, center, size, axes=None) -> dict[str, np.ndarray]:
    """Per frame, how many rays meet the box and what the depth says about them.

    ``hit``   rays that enter the box, whatever stands in front
    ``clear`` rays with nothing in front of the box (depth reaches it)
    ``on``    rays that end inside the box
    ``past``  rays that end behind the box: they went straight through it
    ``area``  rays the whole box would cover if the image had no border (from its projected
              bounding rectangle, so it is an upper bound)
    ``dist``  distance from the camera to the box centre, metres
    """
    axes = np.eye(3) if axes is None else axes
    center, half = np.asarray(center, float), np.asarray(size, float) / 2
    n = len(views.t)
    out = {k: np.zeros(n) for k in ("hit", "clear", "on", "past", "area")}
    out["dist"] = np.linalg.norm(views.org - center, axis=1)
    uvz = views.project(corners(center, 2 * half, axes))
    front = uvz[..., 2].min(1) > 0.05
    partly = (uvz[..., 2].max(1) > 0.05) & ~front  # camera beside or inside the box
    lo, hi = uvz[..., :2].min(1), uvz[..., :2].max(1)
    inside = (hi > 0).all(1) & (lo[:, 0] < views.w) & (lo[:, 1] < views.h)
    todo = np.nonzero((front & inside) | partly)[0]
    if not len(todo):
        return out
    out["area"][todo] = np.where(front[todo], np.prod(hi - lo, 1)[todo] / STEP**2, np.nan)
    org = (views.org[todo] - center) @ axes.T
    d = views.dir[todo] @ axes.T
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (-half - org[:, None]) / d
        b = (half - org[:, None]) / d
    near = np.minimum(a, b).max(2)
    far = np.maximum(a, b).min(2)
    hit = (far > np.maximum(near, 0.05)) & (far > 0.05)
    depth = views.depth[todo]
    known = hit & np.isfinite(depth)
    with np.errstate(invalid="ignore"):
        tol = TOL_M + TOL_REL * np.nan_to_num(depth)
        clear = known & (depth >= near - tol)
        past = clear & (depth > far + tol)
    out["hit"][todo] = hit.sum(1)
    out["clear"][todo] = clear.sum(1)
    out["past"][todo] = past.sum(1)
    out["on"][todo] = (clear & ~past).sum(1)
    return out


def quarter_turns(world_to_cam: np.ndarray) -> int:
    """Counter-clockwise quarter turns that bring the image upright (world z is up)."""
    up = world_to_cam[:, 2]  # world up in camera axes: x right, y down
    return int(np.round(np.arctan2(up[0], -up[1]) / (np.pi / 2))) % 4


def unturn(xyxy: np.ndarray, k: int, w: int, h: int) -> np.ndarray:
    """Boxes in the turned image back to the original ``w`` x ``h`` image."""
    for _ in range(k % 4):
        # one counter-clockwise turn maps (x, y) to (y, W-1-x), with W the width before the turn
        w_before = w if (k % 2 == 0) == (_ % 2 == 1) else h
        x0, y0, x1, y1 = xyxy.T
        xyxy = np.stack([w_before - y1, x0, w_before - y0, x1], 1)
    return xyxy
