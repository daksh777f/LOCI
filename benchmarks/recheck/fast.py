# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""``geometry.visible`` for many upright boxes at once, compiled.

The same definitions and the same numbers as the version of the absence study, which stays the
reference: ``tests/test_recheck.py`` compares the two.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from benchmarks.absence.geometry import STEP, TOL_M, TOL_REL, Views


@njit(cache=True, parallel=True)
def _cube(centers, size, R, p, K, org, dirs, depth, w, h, cols, rows):  # noqa: N803
    n, frames = len(centers), len(R)
    out = np.zeros((n, frames, 6), np.float32)  # hit, clear, on, past, area, dist
    half = size / 2
    for i in prange(n):
        for f in range(frames):
            o = np.empty(3)
            for a in range(3):
                o[a] = org[f, a] - centers[i, a]
            out[i, f, 5] = np.sqrt(o[0] ** 2 + o[1] ** 2 + o[2] ** 2)
            u0, v0, u1, v1, z0, z1 = np.inf, np.inf, -np.inf, -np.inf, np.inf, -np.inf
            for corner in range(8):
                x = centers[i, 0] + half[0] * (1 if corner & 4 else -1)
                y = centers[i, 1] + half[1] * (1 if corner & 2 else -1)
                z = centers[i, 2] + half[2] * (1 if corner & 1 else -1)
                q0 = R[f, 0, 0] * x + R[f, 0, 1] * y + R[f, 0, 2] * z + p[f, 0]
                q1 = R[f, 1, 0] * x + R[f, 1, 1] * y + R[f, 1, 2] * z + p[f, 1]
                q2 = R[f, 2, 0] * x + R[f, 2, 1] * y + R[f, 2, 2] * z + p[f, 2]
                far_enough = max(q2, 1e-6)
                u = q0 / far_enough * K[f, 2] + K[f, 4]
                v = q1 / far_enough * K[f, 3] + K[f, 5]
                u0, u1, v0, v1 = min(u0, u), max(u1, u), min(v0, v), max(v1, v)
                z0, z1 = min(z0, q2), max(z1, q2)
            if z1 <= 0.05:
                continue
            if z0 > 0.05:
                if not (u1 > 0 and v1 > 0 and u0 < w and v0 < h):
                    continue
                out[i, f, 4] = (u1 - u0) * (v1 - v0) / STEP**2
                # rays stand at STEP/2 + STEP * k; one ray to spare on each side
                c0 = int(max(0, np.floor((max(u0, 0) - STEP / 2) / STEP)))
                c1 = int(min(cols - 1, np.ceil((min(u1, w) - STEP / 2) / STEP)))
                r0 = int(max(0, np.floor((max(v0, 0) - STEP / 2) / STEP)))
                r1 = int(min(rows - 1, np.ceil((min(v1, h) - STEP / 2) / STEP)))
            else:  # the camera is beside or inside the box
                out[i, f, 4] = np.nan
                c0, c1, r0, r1 = 0, cols - 1, 0, rows - 1
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    k = r * cols + c
                    near, far, bad = -np.inf, np.inf, False
                    for a in range(3):
                        d = float(dirs[f, k, a])
                        if d == 0.0:
                            bad |= abs(o[a]) >= half[a]
                            continue
                        s, t = (-half[a] - o[a]) / d, (half[a] - o[a]) / d
                        near, far = max(near, min(s, t)), min(far, max(s, t))
                    if bad or not (far > max(near, 0.05)):
                        continue
                    out[i, f, 0] += 1
                    e = float(depth[f, k])
                    if np.isnan(e):
                        continue
                    tol = TOL_M + TOL_REL * e
                    if e >= near - tol:
                        out[i, f, 1] += 1
                        out[i, f, 3 if e > far + tol else 2] += 1
    return out


def visible_boxes(views: Views, centers: np.ndarray, size) -> np.ndarray:
    """boxes x frames x (hit, clear, on, past, area, dist), as ``features.KEYS``."""
    cols = len(np.unique(views.u))
    return _cube(
        np.asarray(centers, np.float64), np.asarray(size, np.float64),
        views.R.astype(np.float64), views.p.astype(np.float64), views.K.astype(np.float64),
        views.org.astype(np.float64), views.dir, views.depth, views.w, views.h, cols,
        len(views.u) // cols,
    )  # fmt: skip
