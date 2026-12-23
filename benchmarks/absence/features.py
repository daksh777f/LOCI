"""Turn a room into two tables: real objects seen frame by frame, and queries with their evidence.

    python -m benchmarks.absence.features <part>

The object table is used only for development rooms, to fit how often a detector misses an object
it had in view. The query table is what every rule is scored on.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.absence.classes import KEEP_SCORE
from benchmarks.absence.freeze_rooms import OUT as ROOMS
from benchmarks.absence.geometry import visible
from benchmarks.absence.queries import (
    HEIGHT_M,
    SIDES_M,
    WINDOWS_S,
    Room,
    cells,
    gap,
    open_room,
    truth,
    windows,
)
from benchmarks.absence.remote import DATA

GRID_M = 0.5  # spacing of the imaginary objects
YES_M = 0.25  # a detection this close to the region counts as inside it
KEYS = ("hit", "clear", "on", "past", "area", "dist")
OUT = DATA / "features"
SIZES = Path(__file__).with_name("settings.json")  # written by tune_yes.py


def placements(room: Room, size: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, dict]:
    """Imaginary class-sized boxes on a grid, both ways round: per frame, what depth says.

    Returns grid positions (g x 2) and, per class, an array (g x 2 ways x frames x KEYS).
    """
    lo = room.voxels[:, :2].min(0) - 0.125
    hi = room.voxels[:, :2].max(0) + 0.125
    ax = [np.arange(lo[i] + GRID_M / 2, hi[i], GRID_M) for i in (0, 1)]
    pos = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 2)
    out = {}
    for c in classes:
        long, short, height, up = size[c]
        cube = np.zeros((len(pos), 2, len(room.views.t), len(KEYS)), np.float32)
        for g, p in enumerate(pos):
            for way, s in enumerate(((long, short, height), (short, long, height))):
                v = visible(room.views, [*p, room.floor + up], s)
                cube[g, way] = np.stack([v[k] for k in KEYS], 1)
        out[int(c)] = cube
    return pos, out


def occupied(room: Room) -> np.ndarray:
    """frames x voxels: a depth reading ended in this voxel."""
    pts = room.views.points()
    lo = room.voxels.min(0) - 0.125
    n = np.round((room.voxels.max(0) - room.voxels.min(0)) / 0.25).astype(int) + 1
    out = np.zeros((len(pts), len(room.voxels)), bool)
    for f, p in enumerate(pts):
        p = p[np.isfinite(p[:, 0])]
        i = np.floor((p - lo) / 0.25).astype(int)
        i = i[((i >= 0) & (i < n)).all(1)]
        out[f, np.unique(i[:, 0] * n[1] * n[2] + i[:, 1] * n[2] + i[:, 2])] = True
    return out


def build(video: str) -> str:
    out = OUT / f"{video}.npz"
    cfg = json.loads(SIZES.read_text())
    size = np.array(cfg["size"])
    reach = np.maximum(size[:, 0] / 2, YES_M)
    room = open_room(video, size[:, 1] / 2, KEEP_SCORE)  # the low scores are evidence too
    r = room.raw
    obj = np.zeros((len(r["box_class"]), len(room.views.t), len(KEYS)), np.float32)
    for i, (c, s, a) in enumerate(zip(r["box_center"], r["box_size"], r["box_axes"], strict=True)):
        v = visible(room.views, c, s, a)
        obj[i] = np.stack([v[k] for k in KEYS], 1)
    classes = np.unique(r["box_class"])
    pos, cubes = placements(room, size, classes)
    occ = occupied(room)
    high = room.voxels[:, 2] > room.floor + 0.25  # leave the floor itself out
    rows, members, frames, insts = [], [], [], []
    for side in SIDES_M:
        for lo in cells(room, side):
            vox = ((room.voxels[:, :2] >= lo) & (room.voxels[:, :2] < lo + side)).all(1)
            mem = np.nonzero(((pos >= lo) & (pos < lo + side)).all(1))[0]
            state = truth(room, lo, side)
            other = any(s != "empty" for s, _ in state.values())
            away = {k: gap(d, lo, side) for k, d in room.det.items()}
            for length in WINDOWS_S:
                for w in windows(room, length):
                    seen = room.seen[np.ix_(w, vox)]
                    any_seen = seen.any(0)
                    occ_w = occ[np.ix_(w, vox & high)].any(0)
                    free = seen[:, high[vox]].any(0) & ~occ_w
                    in_window = {k: np.isin(d[:, 0], w) for k, d in room.det.items()}
                    for c, (s, inst) in state.items():
                        if s == "unclear":
                            continue
                        said = []
                        for k, d in room.det.items():
                            mine, gap_m, score = d[:, 1] == c, away[k], d[:, 2]
                            odd = d[:, 0] % 2 == 1
                            for part in (in_window[k], in_window[k] & ~odd, in_window[k] & odd):
                                said += [
                                    score[part & mine & (gap_m <= YES_M)].max(initial=0),
                                    score[part & mine & (gap_m <= reach[c])].max(initial=0),
                                    len(np.unique(d[part & mine & (gap_m <= YES_M), 0])),
                                ]
                        rows.append(
                            [c, side, length or 0, s == "present", other, any_seen.mean(),
                             free.mean(), occ_w.mean(), (seen.mean(1) > 0.05).sum(),
                             seen.mean(1).max(), *said]
                        )  # fmt: skip
                        members.append(mem)
                        frames.append(w)
                        insts.append(inst)
    out.parent.mkdir(parents=True, exist_ok=True)

    def pack(parts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        ends = np.cumsum([0, *[len(p) for p in parts]])
        return np.concatenate([*parts, np.empty(0, int)]).astype(np.int32), ends

    m, me = pack(members)
    f, fe = pack(frames)
    n, ne = pack(insts)
    np.savez_compressed(
        out, visit=r["visit"], obj=obj, obj_class=r["box_class"], obj_center=r["box_center"],
        rows=np.array(rows, np.float32), mem=m, mem_end=me, frames=f, frames_end=fe, inst=n,
        inst_end=ne, pos=pos, axis=room.views.R[:, 2], org=room.views.org,
        detectors=np.array(list(room.det)),
        **{f"cube_{c}": v for c, v in cubes.items()},
        **{f"det_{k}": d for k, d in room.det.items()},
    )  # fmt: skip
    return f"{video}: {len(rows)} queries, {int(np.sum([x[3] for x in rows]))} present"


COLUMNS = [
    "cls", "side", "window", "present", "furnished", "seen", "free", "occupied", "looks",
    "best_look",
    # Highest score of the class inside the region (in) or within reach of it (by), and the number
    # of frames that gave it any score inside (times); from all frames, the even or the odd ones.
    *[f"{where}_{det}_{part}" for det in ("dfine", "owlvit") for part in ("all", "even", "odd")
      for where in ("in", "by", "times")],
]  # fmt: skip


def frames(video: str) -> int:
    path = DATA / "rooms" / f"{video}.npz"
    if not path.exists():
        return 0
    with np.load(path) as f:
        return len(f["t"])


def main() -> None:
    rooms = [r["video"] for r in json.loads(ROOMS.read_text())[sys.argv[1]]]
    todo = [v for v in rooms if frames(v)]
    todo = [v for v in todo if not (OUT / f"{v}.npz").exists()]
    with ProcessPoolExecutor(3) as pool:
        for line in pool.map(build, todo):
            print(line, flush=True)


if __name__ == "__main__":
    assert HEIGHT_M == 2.0
    main()
