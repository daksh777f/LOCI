"""Exploratory: "nothing was detected there, so No", by how much of the place was seen.

    python -m benchmarks.absence.plain_no <part>

No evidence rule: every query without a confident detection is answered No. Wrong No is the share of
the places with the object that get a No, not the share of the Nos that are wrong. Rooms weigh the
same, as in the registered analysis; a room without a query of a kind does not enter its average.
Written after the test run; it changes no registered result.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from benchmarks.absence.evaluate import BOOT, DATA, RESULT, SEED, videos
from benchmarks.absence.learned import noticed
from benchmarks.absence.rules import Feat

BANDS = ((0.05, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01), (0.5, 1.01))


def average(shares: np.ndarray, draws: np.ndarray) -> dict:
    """Mean over rooms and its interval from resampling rooms."""
    got = np.nanmean(shares[draws], 1)
    lo, hi = np.quantile(got, [0.025, 0.975])
    return {
        "value": round(float(np.nanmean(shares)), 4),
        "ci": [round(float(lo), 4), round(float(hi), 4)],
    }


def main() -> None:
    part = sys.argv[1]
    rooms = [Feat(v) for v in videos(part)]
    draws = np.random.default_rng(SEED).integers(0, len(rooms), (BOOT, len(rooms)))
    res: dict = {"part": part, "rooms": len(rooms)}
    for det in ("dfine", "owlvit"):
        res[det] = {}
        for lo, hi in BANDS:
            share, count = np.full((2, len(rooms)), np.nan), [0, 0]
            for i, r in enumerate(rooms):
                there, silent = r.col["present"] > 0, ~noticed(r, det)
                band = (r.col["seen"] >= lo) & (r.col["seen"] < hi)
                for k, m in enumerate((band & there, band & ~there)):
                    count[k] += int(m.sum())
                    if m.any():
                        share[k, i] = silent[m].mean()
            row = {"present": count[0], "empty": count[1]}
            row |= {k: average(share[i], draws) for i, k in enumerate(("wrong_no", "useful_no"))}
            res[det][f"{lo:.2f} to {min(hi, 1):.2f}"] = row
            print(det, lo, min(hi, 1), row)
    name = "absence_plain_no.json" if part == "test" else f"absence_plain_no_{part}.json"
    path = RESULT.with_name(name) if part == "test" else DATA / name
    path.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
