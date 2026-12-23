"""Choose the development, calibration and test rooms once, before any of their frames are fetched.

One video per visit. Development visits come from the Training fold; calibration and test visits
from one seeded order of the Validation fold. Visits that appear in both folds are left out.

    python -m benchmarks.absence.freeze_rooms         # the frozen list
    python -m benchmarks.absence.freeze_rooms extra   # later: 18 more development visits
"""

from __future__ import annotations

import csv
import io
import json
import random
import sys
import urllib.request
from pathlib import Path

from benchmarks.absence.remote import head

BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1"
SPLITS = (
    "https://raw.githubusercontent.com/apple/ARKitScenes/main/threedod/3dod_train_val_splits.csv"
)
OUT = Path(__file__).with_name("rooms.json")
SEED = 20261223
N_DEV, N_CAL, N_TEST, N_RESERVE = 12, 30, 40, 10
N_EXTRA = 18


def urls(fold: str, video: str) -> dict[str, str]:
    return {
        "boxes": f"{BASE}/threedod/{fold}/{video}.zip",
        "rgb": f"{BASE}/raw/{fold}/{video}/vga_wide.zip",
    }


def pick(fold: str, visits: dict[str, list[str]], n: int, rng: random.Random) -> list[dict]:
    order = sorted(visits)
    rng.shuffle(order)
    out = []
    for visit in order:
        video = rng.choice(sorted(visits[visit]))
        sizes = {k: head(u) for k, u in urls(fold, video).items()}
        if all(sizes.values()):
            out.append({"visit": visit, "video": video, "fold": fold})
        if len(out) == n:
            break
    return out


def all_visits() -> dict[str, dict[str, list[str]]]:
    text = urllib.request.urlopen(SPLITS, timeout=60).read().decode()  # noqa: S310
    visits: dict[str, dict[str, list[str]]] = {"Training": {}, "Validation": {}}
    for row in csv.DictReader(io.StringIO(text)):
        if row["visit_id"] != "NA":
            visits[row["fold"]].setdefault(row["visit_id"], []).append(row["video_id"])
    for visit in set(visits["Training"]) & set(visits["Validation"]):
        del visits["Training"][visit], visits["Validation"][visit]
    visits["Training"].pop("369709")  # looked at while building the pipeline
    return visits


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; the room list is frozen")
    visits = all_visits()
    rng = random.Random(SEED)
    dev = pick("Training", visits["Training"], N_DEV, rng)
    rest = pick("Validation", visits["Validation"], N_CAL + N_TEST + N_RESERVE, rng)
    rooms = {
        "seed": SEED,
        "development": dev,
        "calibration": rest[:N_CAL],
        "test": rest[N_CAL : N_CAL + N_TEST],
        "reserve": rest[N_CAL + N_TEST :],
    }
    OUT.write_text(json.dumps(rooms, indent=1) + "\n")
    print({k: len(v) for k, v in rooms.items() if k != "seed"})


def extra() -> None:
    """Add development visits only; every other list stays as it was frozen."""
    rooms = json.loads(OUT.read_text())
    if "development_extra" in rooms:
        raise SystemExit("already added")
    train = all_visits()["Training"]
    for r in rooms["development"]:
        train.pop(r["visit"])
    rooms["development_extra"] = pick("Training", train, N_EXTRA, random.Random(SEED + 1))
    OUT.write_text(json.dumps(rooms, indent=1) + "\n")
    print(len(rooms["development_extra"]), "added")


if __name__ == "__main__":
    extra() if sys.argv[1:] == ["extra"] else main()
