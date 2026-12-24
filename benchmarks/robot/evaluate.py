"""Does the memory say "gone" only when an object is gone? The plan is docs/ROBOT_PLAN.md.

python -m benchmarks.robot.evaluate dev     scene 3 only: does the code run, how much is seen
python -m benchmarks.robot.evaluate test    scenes 2, 4, 5 and 6
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from benchmarks.robot.align import compare, height_map
from benchmarks.robot.extract import DATA
from benchmarks.robot.names import YCB, known

RESULT = Path("benchmarks/results/robot_visits.json")
SCENES, TEST = (2, 3, 4, 5, 6), (2, 4, 5, 6)
NEAR_M, MOVED_M = 0.15, 0.30  # the same place; a place too close to be sure that it is another one
HALF_M, HEIGHT_M = 0.10, 0.10  # the place: a box of 20 x 20 x 10 cm that stands on the label
SURFACE_M, EDGE_M = 0.12, 0.05
STACKED_M = 0.30  # an object can stand on another one
YES = {"dfine": 0.4, "owlvit": 0.2}  # confident scores of the absence study
MIN_SEEN, ENOUGH = 0.05, 0.5
PARTS = 5
MAX_WRONG, MIN_USEFUL, MIN_CASES = 0.10, 0.5, 10
BOOT, SEED = 2000, 0


@dataclass
class Visit:
    pose: np.ndarray  # camera to map, one per picture
    depth: np.ndarray
    K: np.ndarray
    found: dict[str, np.ndarray]  # detector -> rows (YCB number, score, x, y, picture)
    objects: np.ndarray = field(default_factory=lambda: np.empty((0, 4)))  # number, x, y, z
    surfaces: list[np.ndarray] = field(default_factory=list)  # outlines of the labelled surfaces


def on_map(boxes: np.ndarray, depth: np.ndarray, K: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """(number, score, x, y): middle of the box, median depth of the middle half of the box."""
    out = []
    for number, score, x0, y0, x1, y1 in boxes:
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        a, b, c, d = (round(float(v)) for v in (cx - w / 4, cx + w / 4, cy - h / 4, cy + h / 4))
        z = depth[max(c, 0) : max(d, 0) + 1, max(a, 0) : max(b, 0) + 1]
        z = z[z > 0.2]
        if len(z) >= 5:
            q = float(np.median(z))
            p = pose @ [(cx - K[0, 2]) / K[0, 0] * q, (cy - K[1, 2]) / K[1, 1] * q, q, 1]
            out.append((number, score, p[0], p[1]))
    return np.array(out).reshape(-1, 4)


def numbers(text: str) -> np.ndarray:
    return np.array([float(v) for v in re.findall(r"[xyz]: (-?[\d.]+(?:e-?\d+)?)", text)])


def load(scene: int) -> Visit:
    d = DATA / f"scene{scene}"
    with np.load(d / "frames.npz") as z:
        pose, depth, K = z["pose"], z["depth"], z["K"]
    found: dict[str, list[np.ndarray]] = {k: [] for k in YES}
    with np.load(d / "detections.npz") as z:
        for key in z.files:
            name, f = key.split("/")
            i = int(f)
            # Only confident boxes decide; the others are kept in the file but not placed.
            p = on_map(z[key][z[key][:, 1] >= YES[name]], depth[i], K, pose[i])
            found[name].append(np.column_stack([p, np.full(len(p), i)]))
    v = Visit(pose, depth, K, {k: np.concatenate(r) for k, r in found.items()})
    objects = []
    tables = (d / "labels" / "table.txt").read_text().split("center:")[1:]
    for k, table in enumerate(tables):
        labels = d / "labels" / f"{k}.anno"
        if not labels.exists() or not labels.read_text().strip():
            continue  # empty or missing: nobody says whether this surface was checked
        outline = numbers(table)[3:].reshape(-1, 3)
        height = float(re.search(r"height: ([\d.]+)", table)[1])  # type: ignore[index]
        rows = []
        for line in labels.read_text().splitlines():
            if m := re.match(r"(\d+)\S* \(\d+\): (.+)", line):
                t = [float(x) for x in m[2].split()]
                rows.append((int(m[1]), t[3], t[7], t[11]))
        if any(not -SURFACE_M <= r[3] - height <= STACKED_M for r in rows):
            raise ValueError(f"scene {scene}: the labels {k}.anno are not on surface {k}")
        objects += rows
        v.surfaces.append(np.column_stack([outline[:, :2], np.full(len(outline), height)]))
    v.objects = np.array(objects).reshape(-1, 4)
    return v


def inside(p: np.ndarray, outline: np.ndarray) -> bool:
    """Is the place p on this surface? Up to 5 cm outside of the edge still counts."""
    if abs(p[2] - outline[0, 2]) > SURFACE_M:
        return False
    a, b = outline[:, :2], np.roll(outline[:, :2], -1, axis=0)
    crosses = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        x = a[:, 0] + (p[1] - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
    if (crosses & (p[0] < x)).sum() % 2:
        return True
    ab = b - a
    t = np.clip(((p[:2] - a) * ab).sum(1) / np.maximum((ab**2).sum(1), 1e-12), 0, 1)
    return bool(np.hypot(*(a + t[:, None] * ab - p[:2]).T).min() <= EDGE_M)


def seen(v: Visit, p: np.ndarray, pictures: np.ndarray) -> float:
    """Share of the points in the box that at least one of these pictures saw."""
    o = (np.arange(6) + 0.5) / 6
    g = np.stack(np.meshgrid(2 * o - 1, 2 * o - 1, o, indexing="ij"), -1).reshape(-1, 3)
    points = p + g * [HALF_M, HALF_M, HEIGHT_M]
    got = np.zeros(len(points), bool)
    h, w = v.depth.shape[1:]
    for i in pictures:
        q = (points - v.pose[i, :3, 3]) @ v.pose[i, :3, :3]
        z = q[:, 2]
        ok = z > 0.3
        safe = np.where(ok, z, 1)
        x = np.round(v.K[0, 0] * q[:, 0] / safe + v.K[0, 2]).astype(int)
        y = np.round(v.K[1, 1] * q[:, 1] / safe + v.K[1, 2]).astype(int)
        ok &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
        d = np.zeros(len(z))
        d[ok] = v.depth[i][y[ok], x[ok]]
        got |= ok & (d > 0) & (z <= d + 0.05 + 0.02 * z)  # depth noise as in the absence study
    return float(got.mean())


def detected(v: Visit, det: str, number: int, p: np.ndarray, pictures: np.ndarray) -> bool:
    r = v.found[det]
    r = r[(r[:, 0] == number) & np.isin(r[:, 4], pictures)]
    return bool((np.hypot(r[:, 2] - p[0], r[:, 3] - p[1]) <= NEAR_M).any())


def places(visits: dict[int, Visit], but: int) -> list[tuple[int, np.ndarray, list[int]]]:
    """(YCB number, place, visits that label it there) over all visits except ``but``."""
    out: list[tuple[int, np.ndarray, list[int]]] = []
    for u, v in visits.items():
        for number, *p in v.objects if u != but else []:
            for old in out:
                if old[0] == number and np.hypot(*(old[1][:2] - p[:2])) <= NEAR_M:
                    old[2].append(u)
                    break
            else:
                out.append((int(number), np.array(p), [u]))
    return out


def truth(v: Visit, det: str, number: int, p: np.ndarray) -> str:
    """there, gone, or why this question has no clear answer."""
    if not any(inside(p, s) for s in v.surfaces):
        return "surface not labelled"
    far = np.hypot(v.objects[:, 1] - p[0], v.objects[:, 2] - p[1])
    same = v.objects[:, 0] == number
    alike = np.array([known(det, int(n)) == known(det, number) for n in v.objects[:, 0]], bool)
    if (alike & ~same & (far <= NEAR_M)).any():
        return "another object of that name"
    if (same & (far <= NEAR_M)).any():
        return "there"
    return "moved a little" if (same & (far <= MOVED_M)).any() else "gone"


def ask(visits: dict[int, Visit], test: tuple[int, ...]) -> Iterator[dict]:
    """Every question with its truth, what was seen and what was detected."""
    for v_id in test:
        v = visits[v_id]
        every = np.arange(len(v.pose))
        times = {"visit": [every], "part": np.array_split(every, PARTS)}
        for number, p, where in places(visits, but=v_id):
            for det in YES:
                q = {"visit": v_id, "object": number, "place": [*np.round(p, 2)], "detector": det}
                if not known(det, number):
                    yield q | {"truth": "no name for it"}
                    continue
                t = truth(v, det, number, p)
                stored = any(
                    detected(visits[u], det, number, p, np.arange(len(visits[u].pose)))
                    for u in where
                )
                if t not in ("there", "gone"):
                    yield q | {"truth": t}
                    continue
                for kind, spans in times.items():
                    for k, s in enumerate(spans):
                        yield q | {
                            "truth": t, "stored": stored, "time": kind, "part": k,
                            "seen": seen(v, p, s), "detected": detected(v, det, number, p, s),
                        }  # fmt: skip


def count(rows: list[dict]) -> dict:
    """The rule on these questions: "gone" if nothing was detected and enough was seen."""
    good = [r for r in rows if r["seen"] >= ENOUGH]
    there = [r for r in good if r["truth"] == "there"]
    gone = [r for r in good if r["truth"] == "gone"]
    partly = [r for r in rows if MIN_SEEN <= r["seen"] < ENOUGH]
    out = {
        "well_seen_there": len(there),
        "wrong_gone": sum(not r["detected"] for r in there),
        "well_seen_gone": len(gone),
        "right_gone": sum(not r["detected"] for r in gone),
        "cannot_say_partly_seen": len(partly),
        "of_these_there_without_detection": sum(
            r["truth"] == "there" and not r["detected"] for r in partly
        ),
        "hardly_seen": sum(r["seen"] < MIN_SEEN for r in rows),
        # For description: "gone" whenever nothing was detected, however little was seen.
        "all_there": sum(r["truth"] == "there" for r in rows),
        "all_there_without_detection": sum(
            r["truth"] == "there" and not r["detected"] for r in rows
        ),
    }
    out["interval_wrong_gone"] = interval(there)
    return out


def interval(there: list[dict]) -> list[float] | None:
    """95 % interval of the share of wrong "gone"; whole objects are drawn, not single questions."""
    by: dict[int, list[bool]] = {}
    for r in there:
        by.setdefault(r["object"], []).append(not r["detected"])
    if len(by) < 3:
        return None
    n = np.array([(sum(x), len(x)) for x in by.values()])
    pick = np.random.default_rng(SEED).integers(0, len(n), (BOOT, len(n)))
    s = n[pick].sum(1)
    return [round(float(x), 3) for x in np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])]


def verdict(c: dict) -> str:
    if min(c["well_seen_there"], c["well_seen_gone"]) < MIN_CASES:
        return "too few cases"
    ok = c["wrong_gone"] <= MAX_WRONG * c["well_seen_there"]
    useful = c["right_gone"] >= MIN_USEFUL * c["well_seen_gone"]
    return "holds" if ok and useful else "does not hold"


def analyse(rows: list[dict]) -> dict:
    out: dict = {}
    for det in YES:
        mine = [r for r in rows if r["detector"] == det]
        ok = [r for r in mine if "time" in r]
        left_out: dict[str, int] = {}
        for r in mine:
            if "time" not in r:
                left_out[r["truth"]] = left_out.get(r["truth"], 0) + 1
        out[det] = {"left_out": left_out}
        for kind in ("part", "visit"):
            for group, pick in (("stored", (True,)), ("all_places", (True, False))):
                out[det][f"{kind}_{group}"] = count(
                    [r for r in ok if r["time"] == kind and r["stored"] in pick]
                )
        out[det]["verdict"] = verdict(out[det]["part_stored"])
    return out


def main() -> None:
    if sys.argv[1:] == ["dev"]:
        v = load(3)
        for number, *p in v.objects:
            parts = np.array_split(np.arange(len(v.pose)), PARTS)
            line = f"{int(number):3d} {YCB[int(number)][0]:18s} "
            line += f"on a surface {any(inside(np.array(p), s) for s in v.surfaces)}; seen "
            line += " ".join(f"{seen(v, np.array(p), s):.2f}" for s in parts)
            for det in YES:
                got = [detected(v, det, int(number), np.array(p), s) for s in parts]
                line += f"; {det} " + "".join("x" if g else "-" for g in got)
            print(line)
        return
    first = height_map(3)
    maps = {s: compare(first, height_map(s)) for s in SCENES}
    visits = {s: load(s) for s in SCENES if maps[s]["same_map"]}
    rows = list(ask(visits, tuple(s for s in TEST if s in visits)))
    res = analyse(rows) | {
        "same_map": maps,
        "pictures": {s: len(v.pose) for s, v in visits.items()},
    }
    RESULT.write_text(json.dumps(res | {"questions": rows}, indent=1) + "\n", newline="\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
