# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501  (long lines are Markdown rows in the report renderer)
"""Sightline memory on real robot data (docs/SIGHTLINE_PREREGISTRATION.md).

Which stored frames looked at a given box in a given time window? Compares robot
position (V0, V1), the view frustum (V2) and a 48-byte depth grid (V3) against
dense depth images.

usage:
  python benchmarks/sightline_memory.py fetch pioneer_360   # stream depth, keep 160x120
  python benchmarks/sightline_memory.py dev                 # choose parameters
  python benchmarks/sightline_memory.py test                # run once, test seeds
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import math
import sys
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vestige.spatial.sightline import (  # noqa: E402
    Camera,
    SightlineIndex,
    box_points,
    in_view,
    project,
    rotation_matrix,
)

ROOT = Path(__file__).parent
TUM = ROOT / "data" / "tum"
RESULTS = ROOT / "results"
PARAMS = RESULTS / "sightline_params.json"
URL = "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_{}.tgz"
CAMERA = Camera(fx=520.9, fy=521.0, cx=325.1, cy=249.7, width=640, height=480)  # TUM fr2 RGB
DEPTH_UNITS_PER_M = 5000.0
STRIDE = 4
NEAR, FAR, GT_TOL, MIN_FRACTION = 0.3, 5.0, 0.05, 0.25
HALF_WIDTHS, WINDOWS_S, QUERIES = [0.25, 0.5, 1.0], [10.0, 60.0, None], 500
R_GRID = [0.5, 1, 1.5, 2, 3, 4, 6]
M_GRID = [2, 3, 4, 5]
P_GRID = [25, 50, 75]
TOL_GRID = [0.05, 0.1, 0.2, 0.4]
DEV, TEST = ("pioneer_360", [100, 101, 102]), ("pioneer_slam2", [0, 1, 2, 3, 4])


def fetch(seq: str) -> None:
    """Stream one archive and keep only subsampled depth. Nothing else touches the disk."""
    from PIL import Image

    sha, stamps, frames = hashlib.sha256(), [], []

    class Tee(io.RawIOBase):
        def __init__(self, raw):
            self.raw = raw

        def readable(self):
            return True

        def readinto(self, b):
            data = self.raw.read(len(b))
            b[: len(data)] = data
            sha.update(data)
            return len(data)

    with urllib.request.urlopen(URL.format(seq), timeout=120) as resp:  # noqa: S310  # nosec B310 - fixed https URL
        buf = io.BufferedReader(Tee(resp), buffer_size=1 << 20)
        with tarfile.open(fileobj=buf, mode="r|gz") as tar:
            for m in tar:
                parts = m.name.split("/")
                if (
                    m.isfile()
                    and len(parts) >= 2
                    and parts[-2] == "depth"
                    and m.name[-4:] == ".png"
                ):
                    img = np.asarray(Image.open(io.BytesIO(tar.extractfile(m).read())))
                    frames.append(
                        img[STRIDE // 2 :: STRIDE, STRIDE // 2 :: STRIDE].astype(np.uint16)
                    )
                    stamps.append(float(parts[-1][:-4]))
        while buf.read(1 << 20):
            pass
    want = json.loads((RESULTS / "tum_embed_manifest.json").read_text(encoding="utf-8"))
    if sha.hexdigest() != want["sequences"][seq]["archive_sha256"]:
        raise RuntimeError(f"{seq}: archive hash differs from the committed manifest")
    order = np.argsort(stamps)
    np.savez_compressed(
        TUM / f"{seq}_depth.npz",
        timestamp_s=np.asarray(stamps)[order],
        depth=np.stack(frames)[order],
    )
    print(f"{seq}: {len(frames)} depth images, archive hash matches the manifest")


def load(seq: str) -> dict:
    f, d = np.load(TUM / f"{seq}.npz"), np.load(TUM / f"{seq}_depth.npz")
    ts, dts = f["timestamp_s"], d["timestamp_s"]
    right = np.clip(np.searchsorted(dts, ts), 1, len(dts) - 1)
    near = np.where(ts - dts[right - 1] < dts[right] - ts, right - 1, right)
    ok = np.abs(dts[near] - ts) <= 0.02
    return {
        "ts": ts[ok] - ts[ok][0],
        "pos": f["xyz"][ok].astype(np.float64),
        "quat": f["quat_xyzw"][ok],
        "rot": np.stack([rotation_matrix(q) for q in f["quat_xyzw"][ok]]),
        "depth": d["depth"][near[ok]].astype(np.float32) / DEPTH_UNITS_PER_M,
        "dropped": int((~ok).sum()),
    }


def build_index(data: dict, percentile: float, tol: float) -> SightlineIndex:
    ix = SightlineIndex(
        CAMERA, percentile=percentile, tolerance_m=tol, min_range_m=NEAR, max_range_m=FAR
    )
    for t, p, q, d in zip(data["ts"], data["pos"], data["quat"], data["depth"], strict=True):
        ix.add(round(t * 1000), p, q, d)
    return ix


def make_queries(data: dict, seed: int) -> list[tuple[np.ndarray, float, np.ndarray]]:
    rng = np.random.default_rng(seed)
    lo, hi = data["pos"].min(0)[:2] - 3, data["pos"].max(0)[:2] + 3
    out = []
    for _ in range(QUERIES):
        c = np.array([*rng.uniform(lo, hi), rng.uniform(0, 2)])
        half = float(rng.choice(HALF_WIDTHS))
        w = WINDOWS_S[int(rng.integers(0, 3))]
        t = rng.uniform(0, data["ts"][-1])
        keep = np.ones(len(data["ts"]), bool) if w is None else np.abs(data["ts"] - t) <= w / 2
        out.append((c, half, np.flatnonzero(keep)))
    return out


def dense_visible(data: dict, idx: np.ndarray, uvz: tuple) -> np.ndarray:
    u, v, z = uvz
    ok = in_view(CAMERA, u, v, z, NEAR, FAR)
    c = np.clip(np.nan_to_num(u) // STRIDE, 0, 159).astype(int)
    r = np.clip(np.nan_to_num(v) // STRIDE, 0, 119).astype(int)
    d = data["depth"][idx[:, None], r, c]
    return ok & (d > 0) & (z <= d + GT_TOL)


def score(pred: np.ndarray, truth: np.ndarray) -> float:
    return 2 * float((pred & truth).sum()) / float(pred.sum() + truth.sum())


def run_seed(data: dict, seed: int, strategies: dict) -> dict:
    """strategies: name -> function(centre, half, idx, uvz) giving (looked, seen or None)."""
    f1 = {k: [] for k in strategies}
    false_look, miss = {k: [] for k in strategies}, {k: [] for k in strategies}
    cov_err = {k: [] for k in strategies}
    n_seen = 0
    for c, half, idx in make_queries(data, seed):
        pts = box_points(c, half)
        uvz = project(CAMERA, data["rot"][idx], data["pos"][idx], pts)  # shared by all
        gt = dense_visible(data, idx, uvz)
        truth = gt.mean(1) >= MIN_FRACTION if len(idx) else np.zeros(0, bool)
        n_seen += bool(truth.any())
        for k, fn in strategies.items():
            looked, seen = fn(c, half, idx, uvz)
            if truth.any():
                f1[k].append(score(looked, truth))
                miss[k].append(not looked.any())
            else:
                false_look[k].append(bool(looked.any()))
            if seen is not None:
                cov_err[k].append(abs(seen.any(0).mean() - gt.any(0).mean()) if len(idx) else 0.0)

    def m(x):
        return float(np.mean(x)) if x else None

    return {
        "seed": seed,
        "queries_looked_at": n_seen,
        **{
            k: {"f1": m(f1[k]), "false_look": m(false_look[k]), "miss": m(miss[k]),
                "coverage_mae": m(cov_err[k])}
            for k in strategies
        },
    }  # fmt: skip


def pose_box(data):
    return lambda c, h, idx, uvz: ((np.abs(data["pos"][idx] - c) <= h).all(1), None)


def pose_radius(data, r):
    return lambda c, h, idx, uvz: (np.linalg.norm(data["pos"][idx] - c, axis=1) <= r, None)


def from_visible(fn):
    def run(c, h, idx, uvz):
        vis = fn(idx, *uvz)
        return vis.mean(1) >= MIN_FRACTION if len(idx) else np.zeros(0, bool), vis

    return run


def frustum(far):
    return from_visible(lambda idx, u, v, z: in_view(CAMERA, u, v, z, NEAR, far))


def provenance() -> dict:
    spec = importlib.util.spec_from_file_location("fs", ROOT / "filter_strategies.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.provenance()


def ci(v: list[float]) -> tuple[float, float]:
    t = {1: 12.706, 2: 4.303, 4: 2.776}[len(v) - 1]
    return float(np.mean(v)), t * float(np.std(v, ddof=1)) / math.sqrt(len(v))


def dev_candidates(data: dict) -> dict:
    cands = {f"V1|{r}": pose_radius(data, r) for r in R_GRID}
    cands |= {f"V2|{m}": frustum(m) for m in M_GRID}
    for p in P_GRID:
        ix = build_index(data, p, 0.0)
        for tol in TOL_GRID:

            def vis(idx, u, v, z, ix=ix, tol=tol):
                ix.tolerance_m = tol
                return ix.unoccluded(idx, u, v, z)

            cands[f"V3|{p}|{tol}"] = from_visible(vis)
    return cands


def test_strategies(data: dict) -> dict:
    par = json.loads(PARAMS.read_text(encoding="utf-8"))
    ix = build_index(data, par["V3_percentile"], par["V3_tolerance_m"])
    return {
        "V0": pose_box(data),
        "V1": pose_radius(data, par["V1_radius_m"]),
        "V2": frustum(par["V2_max_range_m"]),
        "V3": from_visible(ix.unoccluded),
    }


def _one_seed(split: str, seed: int) -> dict:
    data = load(DEV[0] if split == "dev" else TEST[0])
    return run_seed(data, seed, dev_candidates(data) if split == "dev" else test_strategies(data))


def run_seeds(split: str, seeds: list[int]) -> list[dict]:
    """One process per seed, at most three at a time."""
    with ProcessPoolExecutor(max_workers=3) as pool:
        return list(pool.map(_one_seed, [split] * len(seeds), seeds))


def dev() -> None:
    seq, seeds = DEV
    runs = run_seeds("dev", seeds)
    f1 = {k: float(np.mean([r[k]["f1"] for r in runs])) for k in runs[0] if k.startswith("V")}
    best = {v: max((k for k in f1 if k.startswith(v)), key=f1.get) for v in ("V1", "V2", "V3")}
    for k, x in f1.items():
        fl = np.mean([r[k]["false_look"] for r in runs])
        print(
            f"{k:12s} F1 {x:.3f}  false-look {fl:.3f}{'  <-- chosen' if k in best.values() else ''}"
        )
    print("queries looked at, per seed:", [r["queries_looked_at"] for r in runs])
    _, p, tol = best["V3"].split("|")
    out = {
        "chosen_on": seq,
        "seeds": seeds,
        "V1_radius_m": float(best["V1"].split("|")[1]),
        "V2_max_range_m": float(best["V2"].split("|")[1]),
        "V3_percentile": float(p),
        "V3_tolerance_m": float(tol),
        "dev_f1": {k: round(x, 4) for k, x in f1.items()},
    }
    PARAMS.write_text(json.dumps(out, indent=2), encoding="utf-8")


def test() -> None:
    seq, seeds = TEST
    par = json.loads(PARAMS.read_text(encoding="utf-8"))
    data = load(seq)
    strategies = ["V0", "V1", "V2", "V3"]
    runs = run_seeds("test", seeds)
    table = {
        k: {m: None if runs[0][k][m] is None else ci([r[k][m] for r in runs]) for m in runs[0][k]}
        for k in strategies
    }
    d_f1 = ci([r["V3"]["f1"] - r["V2"]["f1"] for r in runs])
    d_fl = ci([r["V2"]["false_look"] - r["V3"]["false_look"] for r in runs])
    pose = max(table["V0"]["f1"][0], table["V1"]["f1"][0])
    verdicts = {
        "V-H1": pose < 0.50,
        "V-H2": table["V3"]["f1"][0] >= 0.90,
        "V-H3": d_f1[0] >= 0.05 and d_f1[0] - d_f1[1] > 0,
        "V-H4": table["V3"]["false_look"][0] <= 0.05 and d_fl[0] - d_fl[1] > 0,
    }
    res = {
        "sequence": seq, "frames": len(data["ts"]), "frames_without_depth": data["dropped"],
        "params": par, "per_seed": runs, "table": table, "paired_f1_V3_minus_V2": d_f1,
        "paired_false_look_V2_minus_V3": d_fl, "supported": verdicts, "provenance": provenance(),
    }  # fmt: skip
    (RESULTS / "sightline_memory.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    def f(x):
        return "n/a" if x is None else f"{x[0]:.3f} ± {x[1]:.3f}"

    pv = res["provenance"]
    lines = [
        f"# Sightline memory: {seq}",
        "",
        "**Real robot data, geometry only.** TUM RGB-D; ground truth is dense depth. Pre-registered in",
        f"`docs/SIGHTLINE_PREREGISTRATION.md`. {len(data['ts']):,} frames; seeds {seeds}; {QUERIES} "
        "queries per seed; mean ± 95% interval over query seeds.",
        "",
        "| strategy | F1 | false-look rate | miss rate | seen-fraction error |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {k} | "
            + " | ".join(f(table[k][m]) for m in ("f1", "false_look", "miss", "coverage_mae"))
            + " |"
            for k in strategies
        ),
        "",
        f"Queries that some frame looked at, per seed: {[r['queries_looked_at'] for r in runs]} of {QUERIES}.",
        f"Parameters from {par['chosen_on']}: R = {par['V1_radius_m']} m, M = {par['V2_max_range_m']} m, "
        f"percentile {par['V3_percentile']}, tolerance {par['V3_tolerance_m']} m.",
        "",
        f"* Paired F1 difference V3 - V2: {f(d_f1)}",
        f"* Paired false-look difference V2 - V3: {f(d_fl)}",
        *(f"* {k}: {'supported' if v else 'NOT supported'}" for k, v in verdicts.items()),
        "",
        f"Provenance: commit `{pv['git_commit'][:10]}`"
        + (" (with uncommitted changes)" if pv["uncommitted_changes"] else "")
        + f", Python {pv['python']}, NumPy {pv['numpy']}, {pv['os']}.",
    ]
    md = "\n".join(lines) + "\n"
    (RESULTS / "sightline_memory.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").add_argument("sequence", choices=[DEV[0], TEST[0]])
    sub.add_parser("dev")
    sub.add_parser("test")
    args = ap.parse_args()
    if args.cmd == "fetch":
        fetch(args.sequence)
    else:
        {"dev": dev, "test": test}[args.cmd]()


if __name__ == "__main__":
    main()
