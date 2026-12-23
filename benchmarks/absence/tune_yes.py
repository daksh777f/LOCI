"""Development rooms only: the score above which a detection counts.

The score is the lowest one whose F1 for "Yes" (a detection within 0.25 m of the region) is within
0.01 of the best, over all development queries that saw at least 5 % of the region. Lowest, because
a missed object costs more here than a doubtful detection.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks.absence.class_sizes import OUT as CLASS_SIZES
from benchmarks.absence.classes import CLASSES
from benchmarks.absence.features import SIZES, YES_M
from benchmarks.absence.freeze_rooms import OUT as ROOMS
from benchmarks.absence.queries import (
    SIDES_M,
    WINDOWS_S,
    cells,
    gap,
    load,
    open_room,
    truth,
    windows,
)

GRID = {"dfine": [0.25, 0.3, 0.35, 0.4, 0.5, 0.6], "owlvit": [0.1, 0.15, 0.2, 0.25, 0.3, 0.4]}


def typical_sizes() -> np.ndarray:
    """(long side, short side, height, centre height above the floor) per class."""
    found = json.loads(CLASS_SIZES.read_text())["classes"]
    return np.array([found[c]["size"] for c in CLASSES])


def tally(args: tuple[str, np.ndarray]) -> np.ndarray:
    """detector x score x (true Yes, false Yes, missed)"""
    video, size = args
    room = open_room(video, size[:, 1] / 2, {k: min(v) for k, v in GRID.items()})
    out = np.zeros((2, 6, 3))
    for side in SIDES_M:
        for lo in cells(room, side):
            vox = ((room.voxels[:, :2] >= lo) & (room.voxels[:, :2] < lo + side)).all(1)
            state = truth(room, lo, side)
            for length in WINDOWS_S:
                for w in windows(room, length):
                    if room.seen[np.ix_(w, vox)].any(0).mean() < 0.05:
                        continue
                    for i, (k, scores) in enumerate(GRID.items()):
                        d = room.det[k]
                        d = d[np.isin(d[:, 0], w)]
                        d = d[gap(d, lo, side) <= YES_M]
                        for c, (s, _) in state.items():
                            if s == "unclear":
                                continue
                            top = d[d[:, 1] == c, 2].max(initial=0)
                            for j, t in enumerate(scores):
                                yes = top >= t
                                out[i, j] += [
                                    yes and s == "present",
                                    yes and s == "empty",
                                    not yes and s == "present",
                                ]
    return out


def main() -> None:
    videos = [r["video"] for r in json.loads(ROOMS.read_text())["development"]]
    size = typical_sizes()
    with ProcessPoolExecutor(3) as pool:
        total = sum(pool.map(tally, [(v, size) for v in videos]))
    f1 = 2 * total[..., 0] / (2 * total[..., 0] + total[..., 1] + total[..., 2])
    best = {k: GRID[k][int((f1[i] >= f1[i].max() - 0.01).argmax())] for i, k in enumerate(GRID)}
    counts = np.zeros(len(CLASSES), int)
    for v in videos:
        counts += np.bincount(load(v)["box_class"], minlength=len(CLASSES))
    for i, k in enumerate(GRID):
        print(k, dict(zip(GRID[k], f1[i].round(3).tolist(), strict=True)), "->", best[k])
    print(
        {
            c: (int(n), size[i].round(2).tolist())
            for i, (c, n) in enumerate(zip(CLASSES, counts, strict=True))
        }
    )
    SIZES.write_text(
        json.dumps({"size": size.round(4).tolist(), "yes_score": best, "objects": counts.tolist()})
    )


if __name__ == "__main__":
    main()
