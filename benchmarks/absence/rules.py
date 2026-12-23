"""The competing rules for "No, it was not there", and how they are scored.

Every rule gives each query one number: how strong the evidence for absence is. The memory answers
No at or above a threshold and "Cannot say" below it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from benchmarks.absence.classes import CLASSES
from benchmarks.absence.features import COLUMNS, SIZES
from benchmarks.absence.miss_model import covariates, fit, looks, miss
from benchmarks.absence.remote import DATA

DETECTORS = ("dfine", "owlvit")
BINS = np.array([0.02, 0.1, 0.25, 0.5, 0.75])  # share of rays that pass through the box
MIN_RAYS = 5
MIN_SEEN = 0.05


@dataclass
class Feat:
    """One room's features."""

    z: dict

    def __init__(self, video: str) -> None:
        with np.load(DATA / "features" / f"{video}.npz", allow_pickle=False) as f:
            self.z = {k: f[k] for k in f.files}
        self.video = video
        self.col = {c: self.z["rows"][:, i] for i, c in enumerate(COLUMNS)}
        self.look = looks(self.z["axis"], self.z["org"])
        self.cls = self.col["cls"].astype(int)
        start, end = self.z["frames_end"][:-1], self.z["frames_end"][1:]
        first = self.z["frames"][start]
        keys = np.stack([first, end - start], 1)
        self.win, self.win_of = np.unique(keys, axis=0, return_inverse=True)
        self.win_of = self.win_of.ravel()

    def span(self, w: int) -> slice:
        return slice(self.win[w][0], self.win[w][0] + self.win[w][1])

    def members(self, q: int) -> np.ndarray:
        return self.z["mem"][self.z["mem_end"][q] : self.z["mem_end"][q + 1]]


def config() -> dict:
    return json.loads(SIZES.read_text())


def object_frames(rooms: list[Feat], det: str) -> dict[str, np.ndarray]:
    """Every frame that had an annotated object in view, and whether the detector reported it."""
    cfg = config()
    size, thr = np.array(cfg["size"]), cfg["yes_score"][det]
    parts: list = []
    n = 0
    for r in rooms:
        d = r.z[f"det_{det}"]
        d = d[d[:, 2] >= thr]
        for i, c in enumerate(r.z["obj_class"]):
            view = np.nonzero(r.z["obj"][i][:, 1] >= 1)[0]
            if not len(view):
                continue
            m = d[d[:, 1] == c]
            near = np.linalg.norm(m[:, 3:5] - r.z["obj_center"][i, :2], axis=1)
            hit = np.isin(view, m[near <= max(size[c, 0] / 2, 0.5), 0])
            k = len(view)
            parts.append(
                (covariates(r.z["obj"][i][view]), np.full(k, c), np.full(k, n), r.look[view], hit)
            )
            n += 1
    return {k: np.concatenate(v) for k, v in zip("xcoly", zip(*parts, strict=True), strict=True)}


def passed(cube: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share of a box's rays that went straight through it, and how many rays reached it."""
    on, past = cube[..., 2].sum(-1), cube[..., 3].sum(-1)
    return past / np.maximum(on + past, 1), on + past


def fit_geometry(rooms: list[Feat]) -> np.ndarray:
    """classes x bins: how much likelier this pass-through share is when the object is there."""
    n = np.zeros((2, len(CLASSES), len(BINS) + 1))
    reach = np.array(config()["size"])[:, 0] / 2
    for r in rooms:
        for c in np.unique(r.z["obj_class"]):
            cen = r.z["obj_center"][r.z["obj_class"] == c, :2]
            away = np.linalg.norm(r.z["pos"][:, None] - cen[None], axis=2)
            there = np.unique(away.argmin(0))
            empty = np.nonzero(away.min(1) > reach[c] + 0.5)[0]
            for w in range(len(r.win)):
                q, rays = passed(r.z[f"cube_{c}"][:, :, r.span(w)])
                b = np.searchsorted(BINS, q.min(1), side="right")
                ok = rays.max(1) >= MIN_RAYS
                for s, idx in enumerate((empty, there)):
                    idx = idx[ok[idx]]
                    if len(idx):  # every room, class and window counts once
                        n[s, c] += np.bincount(b[idx], minlength=len(BINS) + 1) / len(idx)
    pooled = n.sum(1) + 1
    pooled /= pooled.sum(1, keepdims=True)
    share = (n + 20 * pooled[:, None]) / (n.sum(2, keepdims=True) + 20)
    return share[1] / share[0]


def fit_all(rooms: list[Feat], det: str) -> dict:
    t = object_frames(rooms, det)
    args = (t["x"], t["c"], t["o"], t["l"], t["y"], len(CLASSES))
    return {
        "independent": fit(*args, dependent=False),
        "dependent": fit(*args, dependent=True),
        "geometry": fit_geometry(rooms),
    }


def scores(r: Feat, model: dict) -> dict[str, np.ndarray]:
    """Rule -> evidence for absence, one value per query."""
    c = r.col
    out = {
        "seen": c["seen"].copy(),
        "looks": c["looks"].copy(),
        "best_look": c["best_look"].copy(),
        "free": c["free"].copy(),
    }
    n = len(r.cls)
    m = {k: np.ones(n) for k in ("ind", "dep", "geo", "ind_geo", "dep_geo", "open")}
    for cl in np.unique(r.cls):
        cube = r.z[f"cube_{cl}"]
        x, view = covariates(cube), cube[..., 1] >= 1
        unblocked = cube.copy()
        unblocked[..., 1] = cube[..., 0]
        x_open, view_open = covariates(unblocked), cube[..., 0] >= 1
        for w in range(len(r.win)):
            s = r.span(w)
            ind = miss(model["independent"], x[:, :, s], cl, view[:, :, s], r.look[s])
            dep = miss(model["dependent"], x[:, :, s], cl, view[:, :, s], r.look[s])
            opn = miss(model["independent"], x_open[:, :, s], cl, view_open[:, :, s], r.look[s])
            q, rays = passed(cube[:, :, s])
            way = q.argmin(1)
            b = np.searchsorted(BINS, q.min(1), side="right")
            geo = np.where(rays.max(1) >= MIN_RAYS, model["geometry"][cl][b], 1.0)
            g = np.arange(len(way))
            ind, dep, opn = ind[g, way], dep[g, way], opn[g, way]
            for i in np.nonzero((r.cls == cl) & (r.win_of == w))[0]:
                mem = r.members(i)
                m["ind"][i] = ind[mem].mean()
                m["dep"][i] = dep[mem].mean()
                m["geo"][i] = geo[mem].mean()
                m["ind_geo"][i] = (ind * geo)[mem].mean()
                m["dep_geo"][i] = (dep * geo)[mem].mean()
                m["open"][i] = opn[mem].mean()
    out["coverage_x_detector"] = c["seen"] * (1 - m["open"])
    for name, key in (
        ("independent_looks", "ind"),
        ("dependent_looks", "dep"),
        ("geometry_only", "geo"),
        ("independent_x_geometry", "ind_geo"),
        ("dependent_x_geometry", "dep_geo"),
    ):
        out[name] = -np.log(np.maximum(m[key], 1e-12))
    return out


@dataclass
class Curves:
    """Per room and threshold: share of present queries answered No, share of empty ones."""

    grid: np.ndarray
    wrong: np.ndarray  # rooms x thresholds, nan for a room without a present query
    useful: np.ndarray


def curves(s: list[np.ndarray], present: list[np.ndarray], points: int = 3000) -> Curves:
    every = np.unique(np.concatenate(s))
    if len(every) > points:
        every = every[np.linspace(0, len(every) - 1, points).round().astype(int)]
    grid = np.r_[every, np.inf]

    def share(v: np.ndarray) -> np.ndarray:
        if not len(v):
            return np.full(len(grid), np.nan)
        return 1 - np.searchsorted(np.sort(v), grid, side="left") / len(v)

    return Curves(
        grid,
        np.array([share(v[p]) for v, p in zip(s, present, strict=True)]),
        np.array([share(v[~p]) for v, p in zip(s, present, strict=True)]),
    )


MEASURES = ("useful@5", "useful@10", "auc")


def measure(c: Curves, pick: np.ndarray | slice = slice(None)) -> np.ndarray:
    """Useful No at 5 % and at 10 % wrong No, and the area under the curve; rooms weigh the same."""
    wrong, useful = np.nanmean(c.wrong[pick], 0), np.nanmean(c.useful[pick], 0)
    at = [useful[wrong <= x + 1e-9].max() for x in (0.05, 0.10)]
    return np.array([*at, np.trapezoid(useful[::-1], wrong[::-1])])
