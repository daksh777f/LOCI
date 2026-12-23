"""Pictures for a check by eye: confident detections far from every annotated object of their class.

Is the object really there, so that the annotators skipped it and the region only looks empty?

The verdicts, fixed before any test picture was looked at:

* there: an object of the class is in the box, and it is not annotated;
* mirror: the box shows a reflection or a picture of such an object;
* other: the box shows something else;
* unclear: the picture does not settle it.

* annotated: the object in the box is one of the annotated ones (drawn in blue), so its estimated
  position is off and the annotations are complete.

So only "there" is a gap in the annotations. Only boxes of the detected class are drawn: the
object may still be annotated as another class.

    python -m benchmarks.absence.audit <part> <number of places>

Writes contact sheets to benchmarks/data/absence/audit/ (dataset images are not committed) and the
list of places to benchmarks/results/absence_audit.json. The verdicts were filled in
afterwards: running this again on the test rooms would erase them, so it stops if that file exists.
"""

from __future__ import annotations

import io
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from benchmarks.absence.classes import CLASSES
from benchmarks.absence.evaluate import RESULT, SEED, videos
from benchmarks.absence.features import SIZES
from benchmarks.absence.freeze_rooms import OUT as ROOMS
from benchmarks.absence.freeze_rooms import urls
from benchmarks.absence.geometry import Views, corners, quarter_turns
from benchmarks.absence.process_rooms import _stamp
from benchmarks.absence.remote import DATA, RemoteZip, spend

FAR_M = 0.5  # beyond the edge of the nearest annotated object of the class
APART_M = 1.0  # detections closer than this are one place
EDGES = [(i, i ^ b) for i in range(8) for b in (1, 2, 4) if i < i ^ b]  # of a box's eight corners
OUT = RESULT.with_name("absence_audit.json")


def gap(xy: np.ndarray, center: np.ndarray, size: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Distance on the floor from points to one annotated box."""
    local = (np.c_[xy - center[:2], np.zeros(len(xy))]) @ axes.T
    flat = np.argsort(np.abs(axes[:, 2]))[:2]  # the two box axes that lie in the floor plane
    away = np.maximum(np.abs(local[:, flat]) - size[flat] / 2, 0)
    return np.linalg.norm(away, axis=1)


def places(video: str, det: str, thr: float) -> tuple[list[dict], int]:
    """One entry per place with a confident detection far from the annotations, and all places."""
    with (
        np.load(DATA / "rooms" / f"{video}.npz") as a,
        np.load(DATA / "features" / f"{video}.npz") as f,
    ):
        box, pos = a[f"det_{det}"], f[f"det_{det}"]
        ann = [a[k] for k in ("box_class", "box_center", "box_size", "box_axes")]
        visit, times = str(a["visit"]), a["t"]
    found, total = [], 0
    for c in set(ann[0].tolist()):  # only classes that are annotated in the room are asked about
        m = np.flatnonzero((pos[:, 1] == c) & (pos[:, 2] >= thr) & np.isfinite(pos[:, 3]))
        m = m[np.argsort(-pos[m, 2])]
        kept: list[int] = []
        for i in m:
            if all(np.linalg.norm(pos[i, 3:5] - pos[j, 3:5]) > APART_M for j in kept):
                kept.append(int(i))
        total += len(kept)
        for i in kept:
            near = min(
                float(gap(pos[i : i + 1, 3:5], ann[1][k], ann[2][k], ann[3][k])[0])
                for k in np.flatnonzero(ann[0] == c)
            )
            if near > FAR_M:
                frame = int(pos[i, 0])
                found.append(
                    {
                        "video": video,
                        "visit": visit,
                        "class": CLASSES[c],
                        "score": round(float(pos[i, 2]), 3),
                        "frame": frame,
                        "time": float(times[frame]),
                        "metres_from_annotation": round(near, 2),
                        "box": box[i, 3:7].round(1).tolist(),
                    }
                )
    return found, total


def picture(p: dict, fold: str) -> Image.Image:
    rgb = RemoteZip(urls(fold, p["video"])["rgb"])
    names = [n for n in rgb.members if n.endswith(".png")]
    name = min(names, key=lambda n: abs(_stamp(n) - p["time"]))
    im = Image.open(io.BytesIO(rgb.get(name))).convert("RGB")
    spend(rgb.got)
    draw = ImageDraw.Draw(im)
    with np.load(DATA / "rooms" / f"{p['video']}.npz") as z:
        a = {k: z[k] for k in z.files}
    view = Views(a, np.array([p["frame"]]))
    scale = im.size[0] / view.w
    for k in np.flatnonzero(a["box_class"] == CLASSES.index(p["class"])):
        q = view.project(corners(a["box_center"][k], a["box_size"][k], a["box_axes"][k]))[0]
        for i, j in EDGES:
            if min(q[i, 2], q[j, 2]) > 0.1:
                draw.line([*(q[i, :2] * scale), *(q[j, :2] * scale)], fill=(40, 120, 255), width=3)
    draw.rectangle(p["box"], outline=(255, 60, 0), width=4)
    im = im.rotate(90 * quarter_turns(a["R"][p["frame"]]), expand=True)
    im.thumbnail((420, 420))
    tile = Image.new("RGB", (430, 450), "white")
    tile.paste(im, (5, 25))
    ImageDraw.Draw(tile).text((6, 6), f"{p['id']}: {p['class']} {p['score']}", fill="black")
    return tile


def main() -> None:
    part, n = sys.argv[1], int(sys.argv[2])
    if part == "test" and OUT.exists():
        raise SystemExit(f"{OUT.name} exists and holds the verdicts")
    thr = json.loads(SIZES.read_text())["yes_score"]["dfine"]
    fold = {r["video"]: r["fold"] for k, v in json.loads(ROOMS.read_text()).items() if k != "seed"
            for r in v}  # fmt: skip
    found, total = [], 0
    for v in videos(part):
        a, b = places(v, "dfine", thr)
        found, total = found + a, total + b
    pick = np.random.default_rng(SEED).permutation(len(found))[:n]
    chosen = [{"id": i + 1, **found[k], "verdict": None} for i, k in enumerate(pick)]
    out = DATA / "audit"
    out.mkdir(exist_ok=True)
    tiles = [picture(p, fold[p["video"]]) for p in chosen]
    for s in range(0, len(tiles), 6):
        sheet = Image.new("RGB", (1290, 900), "white")
        for j, t in enumerate(tiles[s : s + 6]):
            sheet.paste(t, (430 * (j % 3), 450 * (j // 3)))
        sheet.save(out / f"{part}_{s // 6 + 1}.jpg", quality=85)
    res = {
        "part": part,
        "detector": "dfine",
        "places_detected": total,
        "far_from_annotation": len(found),
        "sampled": chosen,
    }
    path = OUT if part == "test" else out / f"{part}.json"
    path.write_text(json.dumps(res, indent=1) + "\n")
    print(part, "places detected", total, "far from annotation", len(found), "sampled", len(chosen))


if __name__ == "__main__":
    main()
