# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Cut each recording in two: what the memory saw first, and what a second look finds.

The first half of a recording is the memory. For every 1 m place and every class it leaves the
evidence that the ranking rules use. The second half plays the part of the robot that comes back: an
object that the memory missed counts as recovered when its place is checked again and the detector
then reports it in the frames of the second half.

    python -m benchmarks.recheck.replay    # needs the rooms of the absence study and numba
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.absence.classes import CLASSES, KEEP_SCORE
from benchmarks.absence.features import GRID_M, SIZES, YES_M, occupied
from benchmarks.absence.features import frames as stored_frames
from benchmarks.absence.geometry import visible
from benchmarks.absence.miss_model import covariates, looks, miss
from benchmarks.absence.queries import Room, cells, gap, open_room
from benchmarks.absence.remote import DATA
from benchmarks.recheck.fast import visible_boxes

ABSENCE = Path(__file__).resolve().parents[1] / "absence"
PARTS = ("development", "development_extra", "calibration", "test")  # of the absence study
FITTED = ABSENCE / "fitted.json"  # the per-frame miss models of the absence study
OUT = DATA.parent / "recheck"
SIDE_M = 1.0
NEAR_M = 0.5  # a detection this close to an object's centre is a detection of that object
DETECTORS = tuple(KEEP_SCORE)
KINDS = ("independent", "dependent")


def rooms_of(*parts: str) -> list[str]:
    lists = json.loads((ABSENCE / "rooms.json").read_text())
    videos = [r["video"] for p in parts for r in lists[p]]
    return [v for v in videos if stored_frames(v)]


def miss_everywhere(room: Room, size: np.ndarray, spans: list, model: dict) -> dict:
    """Chance that a class-sized object at each grid position was missed in every frame."""
    look = looks(room.views.R[:, 2], room.views.org)
    lo, hi = room.voxels[:, :2].min(0) - 0.125, room.voxels[:, :2].max(0) + 0.125
    ax = [np.arange(lo[i] + GRID_M / 2, hi[i], GRID_M) for i in (0, 1)]
    pos = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 2)
    out = np.ones((len(spans), len(pos), len(size), len(DETECTORS), len(KINDS)))
    for c, (long, short, height, up) in enumerate(size):
        at = np.c_[pos, np.full(len(pos), room.floor + up)]
        cube = np.stack(
            [
                visible_boxes(room.views, at, s)
                for s in ((long, short, height), (short, long, height))
            ],
            1,
        )
        x, view = covariates(cube), cube[..., 1] >= 1
        for w, f in enumerate(spans):
            for j, det in enumerate(DETECTORS):
                for m, kind in enumerate(KINDS):
                    chance = miss(model[det][kind], x[:, :, f], c, view[:, :, f], look[f])
                    out[w, :, c, j, m] = chance.mean(1)
    return {"pos": pos, "chance": out}


def build(video: str) -> str:
    cfg = json.loads(SIZES.read_text())
    model = json.loads(FITTED.read_text())["placement"]
    size = np.array(cfg["size"])
    reach = np.maximum(size[:, 0] / 2, YES_M)
    room = open_room(video, size[:, 1] / 2, KEEP_SCORE)
    raw, t = room.raw, room.views.t - room.views.t[0]
    half = int((t < t[-1] / 2).sum())
    spans = [slice(0, half), slice(0, len(t))]  # the first half, the whole recording
    later = np.arange(half, len(t))
    high = room.voxels[:, 2] > room.floor + 0.25
    occ = occupied(room)
    missed = miss_everywhere(room, size, spans, model)
    corner = cells(room, SIDE_M)
    shape = (len(spans), len(corner), len(CLASSES), len(DETECTORS))
    place = np.zeros((*shape[:2], 5))  # seen, looks, best look, free, seen in the second half
    score = np.zeros((*shape, 2))  # inside the place, within reach of it
    chance = np.ones((*shape, len(KINDS)))
    for i, lo in enumerate(corner):
        vox = ((room.voxels[:, :2] >= lo) & (room.voxels[:, :2] < lo + SIDE_M)).all(1)
        mem = ((missed["pos"] >= lo) & (missed["pos"] < lo + SIDE_M)).all(1)
        back = room.seen[np.ix_(later, vox)].any(0).mean()
        for w, span in enumerate(spans):
            seen = room.seen[span][:, vox]
            free = seen[:, high[vox]].any(0) & ~occ[span][:, vox & high].any(0)
            share = seen.mean(1)
            place[w, i] = (
                seen.any(0).mean(), (share > 0.05).sum(), share.max(), free.mean(), back
            )  # fmt: skip
            chance[w, i] = missed["chance"][w][mem].mean(0)
            for j, det in enumerate(DETECTORS):
                d = room.det[det]
                d = d[d[:, 0] < span.stop]
                away, cls = gap(d, lo, SIDE_M), d[:, 1].astype(int)
                np.maximum.at(score[w, i, :, j, 0], cls[away <= YES_M], d[away <= YES_M, 2])
                near = away <= reach[cls]
                np.maximum.at(score[w, i, :, j, 1], cls[near], d[near, 2])
    centre, cls = raw["box_center"][:, :2], raw["box_class"].astype(int)
    found = np.zeros((len(cls), len(DETECTORS), 2), bool)  # in the memory, in the second look
    for j, det in enumerate(DETECTORS):
        d = room.det[det]
        d = d[d[:, 2] >= cfg["yes_score"][det]]
        for o in range(len(cls)):
            away = np.linalg.norm(d[:, 3:5] - centre[o], axis=1)
            mine = d[(d[:, 1] == cls[o]) & (away <= max(size[cls[o], 0] / 2, NEAR_M)), 0]
            found[o, j] = (mine < half).any(), (mine >= half).any()
    inside = ((centre[:, None] >= corner) & (centre[:, None] < corner + SIDE_M)).all(2)
    in_cell = np.where(inside.any(1), inside.argmax(1), -1)
    in_view = np.zeros((len(cls), 2), int)
    for o in range(len(cls)):
        v = visible(room.views, raw["box_center"][o], raw["box_size"][o], raw["box_axes"][o])
        in_view[o] = (v["clear"][:half] >= 1).sum(), (v["clear"][half:] >= 1).sum()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{video}.npz", corner=corner, place=place, score=score, chance=chance,
        obj_class=cls, obj_cell=in_cell, obj_found=found, obj_in_view=in_view,
        obj_center=centre, org=room.views.org[:, :2], half=half,
    )  # fmt: skip
    gone = (~found[:, 0].any(1)).sum()
    return f"{video}: {len(corner)} places, {len(cls)} objects, D-FINE missed {gone}"


def main() -> None:
    todo = [v for v in rooms_of(*PARTS) if not (OUT / f"{v}.npz").exists()]
    with ProcessPoolExecutor(3) as pool:
        for i, line in enumerate(pool.map(build, todo)):
            print(i, line, flush=True)


if __name__ == "__main__":
    main()
