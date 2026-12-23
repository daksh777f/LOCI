"""Is a place in one visit the same place in another? Compares counters and cupboards. No labels.

    python -m benchmarks.robot.align 2

Both visits become a height map (highest point below 1.3 m per 2.5 cm cell). The map of the visit is
moved in steps of one cell until it fits best on the map of scene 3.
"""

from __future__ import annotations

import sys

import numpy as np

from benchmarks.robot.extract import DATA

CELL_M, REACH = 0.025, 8
MAX_SHIFT_M, MAX_HEIGHT_M = 0.05, 0.03
LOW_M, HIGH_M = 0.3, 1.3
ORIGIN, SIZE = np.array([-6.0, -6.0]), 480


def heights(pose: np.ndarray, depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    out = np.full((SIZE, SIZE), np.nan)
    y, x = np.mgrid[0 : depth.shape[1] : 4, 0 : depth.shape[2] : 4]
    for t, d in zip(pose, depth, strict=True):
        z = d[y, x]
        ok = (z > 0.4) & (z < 3.0)  # farther readings of this camera are too rough
        p = np.stack([(x - K[0, 2]) / K[0, 0] * z, (y - K[1, 2]) / K[1, 1] * z, z], -1)[ok]
        p = p @ t[:3, :3].T + t[:3, 3]
        p = p[(p[:, 2] > LOW_M) & (p[:, 2] < HIGH_M)]
        c = ((p[:, :2] - ORIGIN) / CELL_M).astype(int)
        ok = ((c >= 0) & (c < SIZE)).all(1)
        np.fmax.at(out, (c[ok, 0], c[ok, 1]), p[ok, 2])
    return out


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """How far map b must move to fit on map a, and the height difference that is left."""
    best = (np.inf, 0, 0.0, 0)  # of equally good fits, the smallest move
    core = a[REACH:-REACH, REACH:-REACH]
    for i in range(-REACH, REACH + 1):
        for j in range(-REACH, REACH + 1):
            d = core - b[REACH - i : SIZE - REACH - i, REACH - j : SIZE - REACH - j]
            d = d[~np.isnan(d)]
            if len(d) >= 1000:
                cost = float(np.minimum(np.abs(d), 0.1).mean())
                best = min(best, (cost, i * i + j * j, float(np.median(d)), len(d)))
    _, square, height, cells = best
    shift = float(np.sqrt(square) * CELL_M)
    return {
        "shift_m": round(shift, 3),
        "height_m": round(height, 3),
        "cells": cells,
        "same_map": bool(cells and shift <= MAX_SHIFT_M and abs(height) <= MAX_HEIGHT_M),
    }


def height_map(scene: int) -> np.ndarray:
    with np.load(DATA / f"scene{scene}" / "frames.npz") as z:
        return heights(z["pose"], z["depth"], z["K"])


if __name__ == "__main__":
    print(f"scene {sys.argv[1]} on scene 3:", compare(height_map(3), height_map(int(sys.argv[1]))))
