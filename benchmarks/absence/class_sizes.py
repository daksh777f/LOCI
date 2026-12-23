"""Typical size and height of each class, from the box annotations of 200 Training visits.

Annotations only: no image or depth is fetched. Development, calibration and test visits are not
used. The floor is taken as the lowest box bottom in the scan.
"""

from __future__ import annotations

import csv
import io
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.absence.classes import CLASSES, LABELS
from benchmarks.absence.freeze_rooms import OUT as ROOMS
from benchmarks.absence.freeze_rooms import SEED, SPLITS, urls
from benchmarks.absence.remote import RemoteZip, spend

OUT = Path(__file__).with_name("class_sizes.json")
N = 200


def boxes(video: str) -> tuple[list[list[float]], int]:
    z = RemoteZip(urls("Training", video)["boxes"])  # a failed download stops the script
    ann = json.loads(z.get(f"{video}/{video}_3dod_annotation.json"))["data"]
    rows = []
    for o in ann:
        b = o["segments"]["obbAligned"]
        s, c = b["axesLengths"], b["centroid"]
        rows.append([o["label"], max(s[:2]), min(s[:2]), s[2], c[2]])
    floor = min((r[4] - r[3] / 2 for r in rows), default=0)
    return [
        [CLASSES.index(LABELS[r[0]]), *r[1:4], r[4] - floor] for r in rows if r[0] in LABELS
    ], z.got


def main() -> None:
    frozen = json.loads(ROOMS.read_text())
    used = {r["visit"] for k, v in frozen.items() if k != "seed" for r in v}
    text = urllib.request.urlopen(SPLITS, timeout=60).read().decode()  # noqa: S310
    visits: dict[str, list[str]] = {}
    for row in csv.DictReader(io.StringIO(text)):
        if row["fold"] == "Training" and row["visit_id"] not in used | {"NA"}:
            visits.setdefault(row["visit_id"], []).append(row["video_id"])
    order = sorted(visits)
    random.Random(SEED).shuffle(order)
    with ThreadPoolExecutor(12) as pool:
        got = list(pool.map(boxes, [sorted(visits[v])[0] for v in order[:N]]))
    spend(sum(g for _, g in got))
    rows = np.array([r for part, _ in got for r in part])
    out = {}
    for i, c in enumerate(CLASSES):
        m = rows[rows[:, 0] == i, 1:]
        out[c] = {"objects": len(m), "size": np.median(m, 0).round(3).tolist()}
    OUT.write_text(json.dumps({"rooms": sum(bool(p) for p, _ in got), "classes": out}, indent=1))
    print(OUT.read_text().replace("\n", " "), sum(g for _, g in got) / 1e6, "MB")


if __name__ == "__main__":
    main()
