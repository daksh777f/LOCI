# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Do two detectors miss the same objects, and does poor visibility explain it?

    python -m benchmarks.selfaudit.shared

Observed: objects in view that neither detector ever reported. Expected: the sum over objects of the
two miss chances, each from a labelled model that knows how the object was seen (size in the image,
blocking, distance, class, number of looks). If the two agree, poor views explain the overlap.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks.absence.classes import CLASSES
from benchmarks.absence.rules import DETECTORS, Feat, config
from benchmarks.selfaudit.gate import RESULTS, annotated, found, resample, subset, videos
from benchmarks.selfaudit.model import fit

RESAMPLES = 2000


def never(a: tuple[str, str]) -> np.ndarray:
    t = annotated(a[0])[a[1]]
    d = subset(t, np.ones(len(t["visit"]), bool))
    return d.never(fit(d)[0])


def objects(part: str) -> list[dict]:
    """How every object in view was seen, in the order of ``annotated``."""
    cfg, out = config(), []
    reach = np.maximum(np.array(cfg["size"])[:, 0] / 2, 0.5)
    for v in videos(part):
        r = Feat(v)
        for i, c in enumerate(r.z["obj_class"]):
            clear = r.z["obj"][i][:, 1]
            if not (clear >= 1).any():
                continue
            row = {"video": v, "class": CLASSES[c], "frames": int((clear >= 1).sum())}
            row["best_rays"] = int(clear.max())
            for k in DETECTORS:
                d = r.z[f"det_{k}"]
                near = np.linalg.norm(d[:, 3:5] - r.z["obj_center"][i, :2], axis=1) <= reach[c]
                sure = near & (d[:, 2] >= cfg["yes_score"][k]) & (d[:, 1] != c)
                row[f"{k}_low"] = round(float(d[near & (d[:, 1] == c), 2].max(initial=0)), 2)
                names, n = np.unique(d[sure, 1].astype(int), return_counts=True)
                row[f"{k}_other"] = CLASSES[names[n.argmax()]] if len(n) else ""
            out.append(row)
    return out


def main() -> None:
    parts = ("development", "calibration")
    with ProcessPoolExecutor(4) as pool:
        p = dict(
            zip([(q, d) for q in parts for d in DETECTORS],
                pool.map(never, [(q, d) for q in parts for d in DETECTORS]), strict=True)
        )  # fmt: skip
    res = {}
    for q in parts:
        t = annotated(q)
        a, b = (~found(t[d]) for d in DETECTORS)
        both, expect = a & b, p[q, DETECTORS[0]] * p[q, DETECTORS[1]]
        draws = [resample(q, s) for s in range(RESAMPLES)]
        w = np.array([[d[v] for v in t[DETECTORS[0]]["visit"]] for d in draws])
        gap = np.percentile(w @ (both - expect), [2.5, 97.5])
        rows = objects(q)
        assert len(rows) == len(both)
        for i, row in enumerate(rows):
            row["chance_dfine"], row["chance_owlvit"] = (
                round(float(p[q, d][i]), 3) for d in DETECTORS
            )
        missed = [row for row, yes in zip(rows, both, strict=True) if yes]
        res[q] = {
            "objects": len(both),
            "missed_by_dfine": int(a.sum()),
            "missed_by_owlvit": int(b.sum()),
            "missed_by_both": int(both.sum()),
            "expected_if_only_the_view_matters": round(float(expect.sum()), 2),
            "difference_95": gap.round(1).tolist(),
            "missed_by_both_list": missed,
        }
        print(q, {k: v for k, v in res[q].items() if k != "missed_by_both_list"})
        for m in sorted(missed, key=lambda m: -m["best_rays"]):
            print("  ", *(str(x)[:13].ljust(13) for x in list(m.values())[1:]))
    (RESULTS / "selfaudit_shared_misses.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
