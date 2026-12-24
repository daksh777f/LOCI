# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""A detector missed a thing. Does it help to look again from another angle? Exploratory.

    python -m benchmarks.recheck.new_view development   # 30 rooms, used to set the rules below
    python -m benchmarks.recheck.new_view others        # the other 70 rooms, once

Real detections of two detectors in real room scans (ARKitScenes, recorded by hand, not by a robot).
All 100 recordings were used before, in the absence study, but not for this question.

Rules, fixed on the development rooms before the other rooms were run:

* A frame counts when the thing is well in view: at least 8 depth rays on it, at least half of it
  inside the image, at least half of that not blocked.
* It is found when a confident detection of its class covers it in the image.
* I take pairs of such frames, 3 to 20 seconds apart. "Same view": the direction from the thing to
  the camera turned by less than 10 degrees. "New view": by at least 25 degrees.
* Main number: after a miss, how often is the thing found in the second frame, new minus same view.
  A second frame may also be easier to see. So I subtract what the miss model of the absence study
  expects for that frame from its class, size in the image, share in view and distance.
* Every thing counts the same, however many pairs it has. Intervals resample whole rooms.
* I say that a new view helps when the 95 % interval of the main number is above zero for both
  detectors. Only then do I put it into the simulated kitchens.

``lasting`` is the share of misses that hold, if a miss either lasts or is drawn anew for each look:
P(miss again) = lasting + (1 - lasting) * P(miss). It is the number that the open memory test had to
assume.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.absence.evaluate import DATA, FITTED, videos
from benchmarks.absence.geometry import Views
from benchmarks.absence.miss_model import covariates
from benchmarks.absence.rules import config
from benchmarks.absence.why_missed import covered

RESULTS = Path(__file__).resolve().parents[1] / "results"
PARTS = {"development": ("development", "development_extra"), "others": ("calibration", "test")}
DETECTORS = ("dfine", "owlvit")
RAYS, SHARE = 8, 0.5
GAP_S = (3.0, 20.0)
SAME_DEG, NEW_DEG = 10.0, 25.0
RUN = 3  # frames in a row, all missed, all from one view
BOOT, SEED = 5000, 20261224


def turned(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between two directions given in degrees, from 0 to 180."""
    return np.abs((a - b + 180) % 360 - 180)


def pairs(t: np.ndarray, angle: np.ndarray, found: np.ndarray, expected: np.ndarray) -> list[tuple]:
    """(new view, found first, found second, expected second, end of a run of misses), all pairs."""
    out = []
    for i in range(len(t)):
        start = i - RUN + 1
        run = (
            start >= 0
            and not found[start : i + 1].any()
            and (turned(angle[start : i + 1], angle[i]) < SAME_DEG).all()
        )
        for j in range(i + 1, len(t)):
            turn = turned(angle[i], angle[j])
            if not GAP_S[0] <= t[j] - t[i] <= GAP_S[1] or SAME_DEG <= turn < NEW_DEG:
                continue
            out.append((turn >= NEW_DEG, found[i], found[j], expected[j], run))
    return out


def room(video: str) -> dict[str, list[tuple]]:
    """All pairs of one room, with the number of the thing in front."""
    with np.load(DATA / "rooms" / f"{video}.npz") as z:
        raw = {k: z[k] for k in z.files}
    with np.load(DATA / "features" / f"{video}.npz") as z:
        view = z["obj"]
    fitted, sure = json.loads(FITTED.read_text())["placement"], config()["yes_score"]
    views, out = Views(raw), {d: [] for d in DETECTORS}
    for i, cls in enumerate(raw["box_class"]):
        hit, clear, _, _, area, _ = view[i].T
        f = np.flatnonzero((clear >= RAYS) & (clear >= SHARE * hit) & (hit >= SHARE * area))
        if len(f) < 2:
            continue
        way = views.org[f] - raw["box_center"][i]
        angle = np.degrees(np.arctan2(way[:, 1], way[:, 0]))
        for d in DETECTORS:
            boxes = raw[f"det_{d}"]
            boxes = boxes[(boxes[:, 1] == cls) & (boxes[:, 2] >= sure[d])]
            found = np.isin(f, boxes[covered(views, raw, i, boxes)[0], 0])
            score = covariates(view[i][f]) @ np.array(fitted[d]["independent"]["beta"])
            expected = 1 / (1 + np.exp(-(score + fitted[d]["independent"]["class_offset"][cls])))
            out[d] += [(i, *p) for p in pairs(raw["t"][f], angle, found, expected)]
    return out


def sums(rows: list[tuple]) -> np.ndarray:
    """Per room, for same and new view: the weighted sums that every number below is made of."""
    out = np.zeros((2, 7))
    for new in (0, 1):
        x = np.array([r for r in rows if r[1] == new], dtype=float).reshape(-1, 6)
        for thing in np.unique(x[:, 0]):
            _, _, first, second, expected, run = x[x[:, 0] == thing].T
            miss = 1 - first
            parts = (np.ones(len(miss)), 1 - second, miss, miss * second, miss * expected)
            out[new] += [p.mean() for p in (*parts, run, run * second)]
    return out


def numbers(s: np.ndarray) -> dict[str, np.ndarray]:
    """From sums (..., 2 views, 7) to the reported numbers. The last axis is the view."""
    with np.errstate(divide="ignore", invalid="ignore"):
        everything, misses, first, again, expected, run, run_found = np.moveaxis(s, -1, 0)
        rate = misses / everything
        found = again / first
        return {
            "found after a miss": found,
            "expected after a miss": expected / first,
            "found anyway": 1 - rate,
            "lasting": (1 - found - rate) / (1 - rate),
            "found after a run of misses": run_found / run,
        }


def summary(rows: list[list[tuple]]) -> dict:
    s = np.array([sums(r) for r in rows])
    rng = np.random.default_rng(SEED)
    drawn = s[rng.integers(0, len(s), (BOOT, len(s)))].sum(1)

    def ci(x: np.ndarray) -> list[float]:
        return [float(v) for v in np.nanpercentile(x, (2.5, 97.5))]

    now, boot = numbers(s.sum(0)), numbers(drawn)
    out: dict = {}
    for k, v in now.items():
        out[k] = {
            name: {"value": float(v[i]), "ci": ci(boot[k][:, i])}
            for i, name in enumerate(("same view", "new view"))
        }
        gap = float(v[1] - v[0])
        out[k]["new minus same"] = {"value": gap, "ci": ci(boot[k][:, 1] - boot[k][:, 0])}

    def main(n: dict) -> np.ndarray:
        over = n["found after a miss"] - n["expected after a miss"]
        return over[..., 1] - over[..., 0]

    out["main: new minus same, beyond expected"] = {"value": float(main(now)), "ci": ci(main(boot))}
    for i, name in enumerate(("same view", "new view")):
        x = [(n, r) for n, room_rows in enumerate(rows) for r in room_rows if r[1] == i]
        out[f"counts, {name}"] = {
            "pairs": len(x),
            "things": len({(n, r[0]) for n, r in x}),
            "things missed first": len({(n, r[0]) for n, r in x if not r[2]}),
            "rooms with a miss": len({n for n, r in x if not r[2]}),
            "things with a run of misses": len({(n, r[0]) for n, r in x if r[5]}),
        }
    return out


def main(part: str) -> None:
    names = [v for p in PARTS[part] for v in videos(p)]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(room, names))
    out = {"part": part, "rooms": len(names), "note": "exploratory; rooms used before"}
    out |= {d: summary([r[d] for r in rows]) for d in DETECTORS}
    path = RESULTS / f"new_view_{part}.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for d in DETECTORS:
        print(d)
        for k, v in out[d].items():
            if k.startswith("counts"):
                print(f"  {k}: {v}")
                continue
            cells = {"": v} if "value" in v else v
            print(f"  {k}: " + " | ".join(f"{n} {_show(c)}" for n, c in cells.items()))


def _show(c: dict) -> str:
    return f"{c['value']:.2f} [{c['ci'][0]:.2f}, {c['ci'][1]:.2f}]"


if __name__ == "__main__":
    main(sys.argv[1])
