#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Spatiotemporal retrieval accuracy against brute-force ground truth.

Question this benchmark answers
-------------------------------
"When I ask for the memories seen inside a 3D box and a time window, does the
index return the right ones?"  Latency tables cannot answer that.  This script
measures *correctness* and *usefulness*.

Why it is not circular
----------------------
Observation vectors are built from the class of the landmark the robot sees
plus Gaussian noise.  They are never computed from the robot's (x, y, z) or
timestamp.  Place and time reach the data only through where the robot walked,
as in a real log.  Ground truth is computed by brute force over every stored
state, so the index is never graded against itself.

Three metrics, from strict to useful
------------------------------------
1. ``set_recall``      Of all states inside box AND window, what fraction does
                       the index return when asked for everything?  Tests the
                       Hilbert cover and the timestamp filter.  Needs no
                       vectors, so no embedding choice can inflate it.
2. ``topk_recall@10``  Overlap of the index's top 10 with the exact top 10
                       (cosine, inside box AND window).
3. ``class_p@10``      Fraction of the top 10 whose true observed class equals
                       the class asked for.  This is the task a robot cares
                       about: "where and when did I see a chair, near here?"

Baselines for ``class_p@10``
----------------------------
* ``oracle``           Exact filter, then exact top 10.  The ceiling.
* ``postfilter_k``     What a plain vector database does without a spatial or
                       time index: fetch the k nearest vectors anywhere, then
                       drop those outside the box or window.
* ``chance``           1 / number of classes.

Replication
-----------
Several independent seeds; each seed builds a new world.  Reported intervals are
95 % Student-t intervals across seeds (the seed, not the query, is the unit of
replication, because queries within one world are correlated).

Run
---
    python benchmarks/spatiotemporal_accuracy.py            # full (several minutes)
    python benchmarks/spatiotemporal_accuracy.py --quick    # smoke test

Writes benchmarks/results/spatiotemporal_accuracy.{json,md}.
Data are SYNTHETIC.  This is a controlled correctness test, not a real-robot
result.  See docs/BENCHMARKS.md for what it does and does not show.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from vestige.local_client import LocalVestigeClient  # noqa: E402
from vestige.schema import WorldState  # noqa: E402

RESULTS = Path(__file__).parent / "results"
BASE_MS = 1_700_000_000_000
STEP_MS = 100  # one observation every 100 ms
EPISODE_GAP_MS = 3_600_000  # one hour between episodes
EPOCH_MS = 5_000
K = 10

# Two-sided 95 % Student-t critical values by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

# Box half-widths (fraction of the unit cube) and window widths (ms).
BOX_HALF = {"small": 0.05, "medium": 0.10, "large": 0.25}
WINDOWS = {"short": 2_000, "medium": 12_000, "long": 3_600_000 * 3}


# --------------------------------------------------------------------- world


def build_world(seed: int, n_states: int, dim: int, n_classes: int, noise: float) -> dict:
    """Walk a robot through a landmark map and log what it sees."""
    rng = np.random.default_rng(seed)
    landmarks = rng.random((120, 3))
    landmark_class = rng.integers(0, n_classes, size=len(landmarks))
    protos = rng.normal(size=(n_classes, dim))
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)

    n_episodes = 20
    steps = n_states // n_episodes
    xyz = np.empty((n_episodes * steps, 3))
    ts = np.empty(n_episodes * steps, dtype=np.int64)
    cls = np.empty(n_episodes * steps, dtype=np.int64)
    vec = np.empty((n_episodes * steps, dim))

    i = 0
    for ep in range(n_episodes):
        pos = rng.random(3)
        heading = rng.normal(size=3)
        for s in range(steps):
            heading = 0.9 * heading + 0.1 * rng.normal(size=3)
            pos = pos + 0.012 * heading / (np.linalg.norm(heading) + 1e-9) * 3
            # Reflect at the walls of the unit cube.
            pos = np.where(pos < 0, -pos, pos)
            pos = np.where(pos > 1, 2 - pos, pos)
            pos = np.clip(pos, 0.0, 1.0)
            nearest = int(np.argmin(np.linalg.norm(landmarks - pos, axis=1)))
            c = int(landmark_class[nearest])
            xyz[i] = pos
            ts[i] = BASE_MS + ep * EPISODE_GAP_MS + s * STEP_MS
            cls[i] = c
            vec[i] = protos[c] + noise * rng.normal(size=dim) / math.sqrt(dim)
            i += 1
    return {"rng": rng, "protos": protos, "xyz": xyz, "ts": ts, "cls": cls, "vec": vec}


def load_client(world: dict, dim: int) -> tuple[LocalVestigeClient, list[str]]:
    client = LocalVestigeClient(
        vector_size=dim, epoch_size_ms=EPOCH_MS, decay_lambda=0, distance="cosine"
    )
    states = [
        WorldState(
            x=float(world["xyz"][i, 0]),
            y=float(world["xyz"][i, 1]),
            z=float(world["xyz"][i, 2]),
            timestamp_ms=int(world["ts"][i]),
            vector=[float(v) for v in world["vec"][i]],
            scene_id=f"c{int(world['cls'][i])}",
        )
        for i in range(len(world["ts"]))
    ]
    ids = client.insert_batch(states)
    return client, ids


# ------------------------------------------------------------------- queries


def exact_mask(world: dict, bounds: dict, window: tuple[int, int]) -> np.ndarray:
    xyz, ts = world["xyz"], world["ts"]
    return (
        (xyz[:, 0] >= bounds["x_min"])
        & (xyz[:, 0] <= bounds["x_max"])
        & (xyz[:, 1] >= bounds["y_min"])
        & (xyz[:, 1] <= bounds["y_max"])
        & (xyz[:, 2] >= bounds["z_min"])
        & (xyz[:, 2] <= bounds["z_max"])
        & (ts >= window[0])
        & (ts <= window[1])
    )


def make_query(world: dict, rng: np.random.Generator, box: str, win: str, noise: float, dim: int):
    """Anchor on a random stored state; pick a target class seen inside the region."""
    n = len(world["ts"])
    for _ in range(50):
        a = int(rng.integers(0, n))
        h = BOX_HALF[box]
        c = world["xyz"][a]
        bounds = {
            "x_min": float(c[0] - h), "x_max": float(c[0] + h),
            "y_min": float(c[1] - h), "y_max": float(c[1] + h),
            "z_min": float(c[2] - h), "z_max": float(c[2] + h),
        }  # fmt: skip
        w = WINDOWS[win]
        t0 = int(world["ts"][a]) - int(rng.integers(0, w + 1))
        window = (t0, t0 + w)
        mask = exact_mask(world, bounds, window)
        if mask.sum() >= K:  # need enough relevant candidates for top-10 to be meaningful
            target = int(rng.choice(world["cls"][mask]))
            q = world["protos"][target] + noise * rng.normal(size=dim) / math.sqrt(dim)
            return bounds, window, mask, target, q
    return None


def crosses_epoch(window: tuple[int, int]) -> bool:
    return window[0] // EPOCH_MS != window[1] // EPOCH_MS


def cosine_topk(vec: np.ndarray, q: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    sub = vec[idx]
    sims = (sub @ q) / (np.linalg.norm(sub, axis=1) * np.linalg.norm(q) + 1e-12)
    order = np.argsort(-sims)[:k]
    return idx[order]


def run_seed(seed: int, n_states: int, dim: int, n_classes: int, noise: float, n_q: int) -> dict:
    world = build_world(seed, n_states, dim, n_classes, noise)
    client, ids = load_client(world, dim)
    id_to_row = {sid: i for i, sid in enumerate(ids)}
    rng = np.random.default_rng(seed + 10_000)
    n_total = len(ids)

    out: dict[str, dict[str, list[float]]] = {}

    current_cross = {"v": False}

    def add(group: str, metric: str, value: float) -> None:
        out.setdefault(group, {}).setdefault(metric, []).append(value)
        pooled = "ALL queries, window inside one epoch"
        if current_cross["v"]:
            pooled = "ALL queries, window spans several epochs"
        for g in (pooled, "ALL queries"):
            out.setdefault(g, {}).setdefault(metric, []).append(value)

    for box in BOX_HALF:
        for win in WINDOWS:
            group = f"box={box},window={win}"
            for _ in range(n_q):
                spec = make_query(world, rng, box, win, noise, dim)
                if spec is None:
                    continue
                bounds, window, mask, target, q = spec
                current_cross["v"] = crosses_epoch(window)
                rows = np.flatnonzero(mask)
                truth_set = set(rows.tolist())

                # 1. set recall: ask for everything, compare to the exact set.
                got_all = client.query(
                    vector=q.tolist(), spatial_bounds=bounds, time_window_ms=window, limit=n_total
                )
                got_rows = {id_to_row[s.id] for s in got_all}
                add(group, "set_recall", len(got_rows & truth_set) / len(truth_set))
                add(group, "set_precision", len(got_rows & truth_set) / max(len(got_rows), 1))
                add(group, "crosses_epoch", 1.0 if crosses_epoch(window) else 0.0)

                # 2. top-10 recall vs exact top-10.
                exact_top = cosine_topk(world["vec"], q, rows, K)
                t0 = time.perf_counter()
                got_top = client.query(
                    vector=q.tolist(), spatial_bounds=bounds, time_window_ms=window, limit=K
                )
                add(group, "latency_ms", (time.perf_counter() - t0) * 1e3)
                got_top_rows = [id_to_row[s.id] for s in got_top]
                add(group, "topk_recall@10", len(set(got_top_rows) & set(exact_top.tolist())) / K)

                # 3. class precision@10 and baselines.
                def class_p(rows_list: list[int], target: int = target) -> float:
                    if not rows_list:
                        return 0.0
                    return sum(1 for r in rows_list if world["cls"][r] == target) / K

                add(group, "class_p@10", class_p(got_top_rows))
                add(group, "class_p@10_oracle", class_p(exact_top.tolist()))
                for kk in (K, 100, 1000):
                    wide = client.query(vector=q.tolist(), limit=kk)
                    kept = [id_to_row[s.id] for s in wide if mask[id_to_row[s.id]]][:K]
                    add(group, f"class_p@10_postfilter_k{kk}", class_p(kept))
                    add(
                        group,
                        f"kept_by_postfilter_k{kk}",
                        len(kept) / K,
                    )
                add(group, "class_p@10_chance", 1.0 / n_classes)
                add(group, "region_size", float(mask.sum()))
    return {g: {m: float(np.mean(v)) for m, v in d.items()} for g, d in out.items()}


# ------------------------------------------------------------------- summary


def ci95(values: list[float]) -> tuple[float, float]:
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, 0.0
    sd = statistics.stdev(values)
    t = T95.get(len(values) - 1, 1.96)
    return mean, t * sd / math.sqrt(len(values))


def summarise(per_seed: list[dict]) -> dict:
    # Per-cell rows first, pooled "ALL queries" rows last.
    groups = sorted(per_seed[0].keys(), key=lambda g: (g.startswith("ALL"), g))
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for g in groups:
        summary[g] = {}
        for m in per_seed[0][g]:
            vals = [s[g][m] for s in per_seed if g in s and m in s[g]]
            mean, half = ci95(vals)
            summary[g][m] = {"mean": mean, "ci95": half, "n_seeds": len(vals)}
    return summary


def fmt(cell: dict[str, float], pct: bool = True) -> str:
    if pct:
        return f"{cell['mean'] * 100:5.1f} ± {cell['ci95'] * 100:.1f}"
    return f"{cell['mean']:.1f} ± {cell['ci95']:.1f}"


def to_markdown(summary: dict, cfg: dict) -> str:
    lines = [
        "# Spatiotemporal accuracy (synthetic, brute-force ground truth)",
        "",
        f"{cfg['seeds']} seeds, {cfg['n_states']:,} states per world, {cfg['n_q']} queries per cell "
        f"per seed, {cfg['n_classes']} classes, dim {cfg['dim']}, observation noise {cfg['noise']}.",
        "Values are percent, mean ± 95 % Student-t interval across seeds.",
        "",
        "| region | set recall | set precision | top-10 recall | class P@10 index | oracle | "
        "post-filter k=10 | k=100 | k=1000 | chance |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g, d in summary.items():
        lines.append(
            f"| {g} | {fmt(d['set_recall'])} | {fmt(d['set_precision'])} | "
            f"{fmt(d['topk_recall@10'])} | {fmt(d['class_p@10'])} | {fmt(d['class_p@10_oracle'])} | "
            f"{fmt(d['class_p@10_postfilter_k10'])} | {fmt(d['class_p@10_postfilter_k100'])} | "
            f"{fmt(d['class_p@10_postfilter_k1000'])} | {fmt(d['class_p@10_chance'])} |"
        )
    lines += [
        "",
        "## Top-10 query latency (ms, in-memory backend, one process)",
        "",
        "| region | mean ± 95 % CI | candidates in region |",
        "|---|---:|---:|",
    ]
    for g, d in summary.items():
        lines.append(
            f"| {g} | {fmt(d['latency_ms'], pct=False)} | {d['region_size']['mean']:.0f} |"
        )
    lines += [
        "",
        "## Share of queries whose window crosses an epoch boundary",
        "",
        "| region | share |",
        "|---|---:|",
    ]
    for g, d in summary.items():
        lines.append(f"| {g} | {d['crosses_epoch']['mean'] * 100:.0f}% |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--states", type=int, default=20000)
    ap.add_argument("--queries", type=int, default=25)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--classes", type=int, default=12)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--tag", default="", help="suffix for result file names")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.states, args.queries = 2, 2000, 6

    cfg = {
        "seeds": args.seeds,
        "n_states": args.states,
        "n_q": args.queries,
        "dim": args.dim,
        "n_classes": args.classes,
        "noise": args.noise,
        "python": platform.python_version(),
        "machine": platform.machine(),
    }
    per_seed = []
    for s in range(args.seeds):
        t0 = time.time()
        per_seed.append(run_seed(s, args.states, args.dim, args.classes, args.noise, args.queries))
        print(f"seed {s} done in {time.time() - t0:.0f}s", flush=True)

    summary = summarise(per_seed)
    RESULTS.mkdir(exist_ok=True)
    name = "spatiotemporal_accuracy_quick" if args.quick else "spatiotemporal_accuracy"
    name += args.tag
    (RESULTS / f"{name}.json").write_text(
        json.dumps({"config": cfg, "summary": summary, "per_seed": per_seed}, indent=2),
        encoding="utf-8",
    )
    md = to_markdown(summary, cfg)
    (RESULTS / f"{name}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
