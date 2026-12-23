# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Can the share of objects a memory never found be estimated from the found ones? The best case.

    python -m benchmarks.selfaudit.gate development|calibration [resamples]

Best case: annotated objects, perfect matching, no false detections. Every estimator sees only
objects that were found by something. The truth is the share of annotated objects in view that the
detector never reported.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from benchmarks.absence.classes import CLASSES
from benchmarks.absence.freeze_rooms import OUT as ROOMS
from benchmarks.absence.rules import DETECTORS, Feat, object_frames
from benchmarks.selfaudit.model import Data, fit, share_never

RESULTS = Path(__file__).parents[1] / "results"
PARTS = {"development": ("development", "development_extra"), "calibration": ("calibration",)}
SEED = 20261223
FINE, QUICK, ONE = (31, 13), (21, 9), (1, 1)  # QUICK: resamples only, within 0.1 point of FINE
KEYS = ("x", "cls", "obj", "look", "y")
SPREADS = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8)


def videos(part: str) -> list[str]:
    rooms = json.loads(ROOMS.read_text())
    return [r["video"] for p in PARTS[part] for r in rooms[p]]


@lru_cache(2)
def annotated(part: str) -> dict[str, dict]:
    """Every annotated object in view, frame by frame, and whether each detector reported it."""
    out = {}
    rooms = [Feat(v) for v in videos(part)]
    for det in DETECTORS:
        t: dict[str, list] = {k: [] for k in (*KEYS, "late", "visit")}
        n = 0
        for r in rooms:
            seen = r.z["obj"][:, :, 1] >= 1
            if not seen.any():
                continue
            rows = dict(zip(KEYS, object_frames([r], det).values(), strict=True))
            here = int(rows["obj"].max()) + 1
            rows["obj"] = rows["obj"] + n
            for k in KEYS:
                t[k].append(rows[k])
            t["late"].append(np.nonzero(seen)[1] >= len(r.look) / 2)
            t["visit"].append(np.full(here, str(r.z["visit"])))
            n += here
        out[det] = {k: np.concatenate(v) for k, v in t.items()}
    return out


def subset(t: dict, keep: np.ndarray, nodes: tuple[int, int] = FINE) -> Data:
    f = keep[t["obj"]]
    return Data(*[t[k][f] for k in KEYS], n_cls=len(CLASSES), nodes=nodes)


def found(t: dict, when: np.ndarray | None = None) -> np.ndarray:
    y = t["y"] if when is None else t["y"] & when
    return np.bincount(t["obj"], y, len(t["visit"])) > 0


def two_halves(t: dict, w: np.ndarray) -> float:
    """Share missed in one half of the recording, among objects that the other half found.

    Only objects in view in both halves count: one that never came into view was not missed.
    """
    missed = seen = 0.0
    for here, there in ((t["late"], ~t["late"]), (~t["late"], t["late"])):
        ask = found(t, there) & (np.bincount(t["obj"], here, len(w)) > 0)
        missed += w[ask & ~found(t, here)].sum()
        seen += w[ask].sum()
    return missed / seen


def resample(part: str, seed: int | None) -> dict[str, float]:
    """Weight of every visit: 1, or how often it was drawn with replacement."""
    names = np.unique(annotated(part)[DETECTORS[0]]["visit"])
    if seed is None:
        return dict.fromkeys(names, 1.0)
    rng = np.random.default_rng([SEED, seed])
    drawn = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
    return dict(zip(names, drawn.astype(float), strict=True))


def job(a: tuple) -> dict:
    part, det, seed, warm = a
    me, other = (annotated(part)[d] for d in (det, *(d for d in DETECTORS if d != det)))
    by_visit = resample(part, seed)
    w = np.array([by_visit[v] for v in me["visit"]])
    mine, theirs = found(me), found(other)
    out = {
        "objects": w.sum(),
        "truth": w[~mine].sum() / w.sum(),
        "second_detector": w[theirs & ~mine].sum() / w[theirs].sum(),
        "two_halves": two_halves(me, w),
    }
    fits = {}
    for tail, nodes in (("", FINE if seed is None else QUICK), ("_independent", ONE)):
        for name, only_found in (("ceiling", False), ("uncorrected", False), ("corrected", True)):
            keep = (w > 0) & (mine | (name == "ceiling"))
            d, wd = subset(me, keep, nodes), w[keep]
            tag = name + tail
            th, _ = fit(d, only_found, dependent=not tail, w=wd, start=warm.get(tag))
            fits[tag], p0 = th, d.never(th)
            out[tag] = wd @ p0 / wd.sum() if name == "ceiling" else share_never(p0, wd)
            if seed is None and tag == "corrected":
                out["spread_of_objects_and_looks"] = np.exp(th[-2:]).round(3).tolist()
                at, prof = th, []
                for s in SPREADS:
                    at, ll = fit(d, True, w=wd, start=at, spread=s)
                    prof.append([s, round(ll, 2), round(share_never(d.never(at), wd), 4)])
                out["profile"] = prof
    out = {k: v if isinstance(v, list) else float(v) for k, v in out.items()}
    return out | {"fits": fits}


def main() -> None:
    part = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    with ProcessPoolExecutor(3) as pool:
        point = list(pool.map(job, [(part, d, None, {}) for d in DETECTORS]))
        fits = {d: p.pop("fits") for d, p in zip(DETECTORS, point, strict=True)}
        jobs = [(part, d, i, fits[d]) for i in range(n) for d in DETECTORS]
        more = list(pool.map(job, jobs, chunksize=4))
    res = {"rooms": videos(part), "resamples": n}
    for d, p in zip(DETECTORS, point, strict=True):
        mine = [m for m, j in zip(more, jobs, strict=True) if j[1] == d]
        res[d] = {}
        for k, v in p.items():
            if isinstance(v, list) or k == "objects":
                res[d][k] = v
                continue
            low, high = np.percentile([m[k] for m in mine], [2.5, 97.5])
            res[d][k] = {"share": round(v, 4), "low": round(low, 4), "high": round(high, 4)}
            print(f"{d:7s} {k:24s}{100 * v:6.2f} %   {100 * low:.1f} to {100 * high:.1f}")
        print(d, "profile", res[d]["profile"])
    (RESULTS / f"selfaudit_{part}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
