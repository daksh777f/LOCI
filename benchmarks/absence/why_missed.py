"""Exploratory: what lies behind misses that the independent-frames model calls almost impossible?

    python -m benchmarks.absence.why_missed <part>

A case (an object in view during a time window) counts as missed when no confident detection of its
class lies near its position. That can happen in four ways:

* placed_elsewhere: a confident detection of the class does cover the object in the image, but the
  position worked out from it is too far away;
* confident_touching: no confident detection covers it, but one of the class at least touches its
  outline in the image: another object of the class next to it, or a badly drawn box;
* below_threshold: only detections with a score below the threshold touch it;
* never: the detector reported nothing of the class there, down to the lowest stored score.

"Covers" means that the object's centre projects into the detected box and that the two boxes
overlap by at least 0.2 (intersection over union) in the image. In the last two kinds no confident
box of the class touches the object. The detector may still have named it as a similar class.

A second question: is the fault in the chance per frame or in multiplying the frames? For the same
cases, "per_frame" compares the predicted share of frames with a detection with the observed one.

This analysis was written after the registration, before the test run, and extended after it. It
changes no registered result.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from benchmarks.absence.classes import CLASSES
from benchmarks.absence.evaluate import BOOT, DATA, FITTED, RESULT, SEED, videos
from benchmarks.absence.geometry import Views, corners
from benchmarks.absence.miss_model import covariates, miss
from benchmarks.absence.rules import Feat, config

RGB_TO_DEPTH = 192 / 480
OVERLAP = 0.2
LIMIT = 0.05
KINDS = ("found", "placed_elsewhere", "confident_touching", "below_threshold", "never")


def covered(views: Views, raw: dict, i: int, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which detections (frame, class, score, x0, y0, x1, y1) cover object ``i``, which touch it."""
    center = raw["box_center"][i]
    pts = np.vstack([corners(center, raw["box_size"][i], raw["box_axes"][i]), center])
    q = views.project(pts)[boxes[:, 0].astype(int)]
    ahead = q[:, 8, 2] > 0.1
    uv = q[..., :2]
    z_ok = q[:, :8, 2] > 0.1
    lo = np.where(z_ok[..., None], uv[:, :8], np.inf).min(1).clip(0, [views.w, views.h])
    hi = np.where(z_ok[..., None], uv[:, :8], -np.inf).max(1).clip(0, [views.w, views.h])
    b = boxes[:, 3:7] * RGB_TO_DEPTH
    mid = uv[:, 8].clip(0, [views.w, views.h])
    inside = ((mid >= b[:, :2]) & (mid <= b[:, 2:])).all(1)
    wh = np.maximum(np.minimum(hi, b[:, 2:]) - np.maximum(lo, b[:, :2]), 0)
    inter = wh.prod(1)
    union = (hi - lo).clip(0).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - inter
    return ahead & inside & (inter >= OVERLAP * np.maximum(union, 1e-9)), inter > 0


def room(video: str, model: dict, det: str) -> list[tuple[str, str, float, int, float, int]]:
    """Every case judged at most 5 % likely to be missed.

    Class, outcome, predicted chance of a miss, frames in view, predicted and observed frames with a
    detection.
    """
    r, cfg = Feat(video), config()
    with np.load(DATA / "rooms" / f"{video}.npz") as z:
        raw = {k: z[k] for k in z.files}
    views = Views(raw)
    thr, size = cfg["yes_score"][det], np.array(cfg["size"])
    d, boxes = r.z[f"det_{det}"], raw[f"det_{det}"]
    out = []
    for i, c in enumerate(r.z["obj_class"]):
        v = r.z["obj"][i]
        x = covariates(v)
        m = d[(d[:, 1] == c) & (d[:, 2] >= thr)]
        near = np.linalg.norm(m[:, 3:5] - r.z["obj_center"][i, :2], axis=1)
        found = m[near <= max(size[c, 0] / 2, 0.5), 0]
        b = boxes[boxes[:, 1] == c]
        covers, touches = covered(views, raw, i, b)
        sure = b[:, 2] >= thr
        on, beside, weak = b[covers & sure, 0], b[touches & sure, 0], b[touches, 0]
        for w in range(len(r.win)):
            f = np.arange(r.span(w).start, r.span(w).stop)
            view = v[f, 1] >= 1
            if not view.any() or (p := miss(model, x[f], c, view, r.look[f])) > LIMIT:
                continue
            g = f[view]
            rate = 1 / (1 + np.exp(-(x[g] @ np.array(model["beta"]) + model["class_offset"][c])))
            if np.isin(f, found).any():
                got = "found"
            elif np.isin(f, on).any():
                got = "placed_elsewhere"
            elif np.isin(f, beside).any():
                got = "confident_touching"
            elif np.isin(f, weak).any():
                got = "below_threshold"
            else:
                got = "never"
            hits = int(np.isin(g, found).sum())
            out.append((CLASSES[c], got, float(p), len(g), float(rate.sum()), hits))
    return out


def summary(rooms: list[list[tuple]]) -> dict:
    """Counts, and the misses of the last two kinds against the prediction (interval over rooms)."""
    rows = [x for r in rooms for x in r]
    n = {k: sum(x[1] == k for x in rows) for k in KINDS}
    sums = np.array([[sum(x[2] for x in r), sum(x[1] in KINDS[-2:] for x in r)] for r in rooms])
    draws = np.random.default_rng(SEED).integers(0, len(rooms), (BOOT, len(rooms)))
    b = sums[draws].sum(1)
    ratio = np.quantile(b[:, 1] / np.maximum(b[:, 0], 1e-9), [0.025, 0.975])
    frames, expected, hits = (sum(x[k] for x in rows) for k in (3, 4, 5))
    return {
        "cases": len(rows),
        **n,
        "predicted_missed": round(float(sums[:, 0].sum()) / len(rows), 4),
        "no_confident_box_touches": round(float(sums[:, 1].sum()) / len(rows), 4),
        "observed_over_predicted_ci": [round(float(v), 4) for v in ratio],
        "per_frame": {
            "frames": frames,
            "predicted": round(expected / frames, 4),
            "observed": round(hits / frames, 4),
        },
        "classes": {
            c: {k: sum(x[:2] == (c, k) for x in rows) for k in KINDS}
            for c in sorted({x[0] for x in rows})
        },
    }


def main() -> None:
    part = sys.argv[1]
    model = json.loads(FITTED.read_text())["placement"]
    res: dict = {"part": part, "limit": LIMIT, "overlap": OVERLAP}
    for det in ("dfine", "owlvit"):
        res[det] = summary([room(v, model[det]["independent"], det) for v in videos(part)])
        print(part, det, {k: v for k, v in res[det].items() if k != "classes"})
    name = "absence_why_missed.json" if part == "test" else f"absence_why_missed_{part}.json"
    path = RESULT.with_name(name) if part == "test" else DATA / name
    path.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
