# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Speed and ranking of the in-memory engine in two versions of the source code.

    python benchmarks/engine_repair.py --old PATH_OF_AN_OLDER_CHECKOUT [--rounds 5]

Each round draws new random data and measures both versions on it, one after the
other, in processes of their own; the order alternates. The data are synthetic.
The table reports the mean over rounds and the 95 % t-interval of the old/new
ratio.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "results" / "engine_repair.json"
SIZES = (1_000, 10_000)
DIM, K, HOUR = 128, 10, 3_600_000
T975 = {3: 4.303, 5: 2.776, 8: 2.365, 10: 2.262}


def _median_ms(run, repeats: int) -> float:
    times = []
    for i in range(repeats):
        start = time.perf_counter()
        run(i)
        times.append(1e3 * (time.perf_counter() - start))
    return statistics.median(times)


def measure(seed: int, n: int) -> dict[str, float]:
    from vestige import LocalVestigeClient, WorldState
    from vestige.temporal.decay import lambda_from_half_life

    rng = np.random.default_rng(seed)
    now = int(time.time() * 1000)
    vectors = rng.normal(size=(n + 20, DIM))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    places = rng.random((n + 20, 3)).tolist()
    times = now - rng.integers(0, 24 * HOUR, n + 20)
    states = [
        WorldState(x=p[0], y=p[1], z=p[2], timestamp_ms=int(t), vector=v.tolist(), scene_id="s")
        for p, t, v in zip(places, times, vectors, strict=True)
    ]
    client = LocalVestigeClient(vector_size=DIM, decay_lambda=0.0)
    client.insert_batch(states[:n])
    box = {f"{a}_{end}": v for a in "xyz" for end, v in (("min", 0.3), ("max", 0.6))}
    window = (now - 12 * HOUR, now - 6 * HOUR)
    out = {
        "box search ms": _median_ms(
            lambda i: client.query(states[i].vector, spatial_bounds=box, limit=K), 7
        ),
        "box and window search ms": _median_ms(
            lambda i: client.query(
                states[i].vector, spatial_bounds=box, time_window_ms=window, limit=K
            ),
            7,
        ),
        "insert ms": _median_ms(lambda i: client.insert(states[n + i]), 7),
    }

    lam = lambda_from_half_life(HOUR)
    recent = LocalVestigeClient(vector_size=DIM, decay_lambda=lam)
    ids = np.array(recent.insert_batch(states[:n]))
    ages = now - times[:n]
    shares = []
    for _ in range(40):
        q = vectors[rng.integers(n)] + rng.normal(size=DIM) * 0.05
        sims = vectors[:n] @ q / np.linalg.norm(q)
        truth = np.where(sims >= 0, sims * np.exp(-lam * ages), sims * np.exp(lam * ages))
        want = set(ids[np.argsort(-truth)[:K]])
        shares.append(len(want & {s.id for s in recent.query(q.tolist(), limit=K)}) / K)
    out["recency recall@10"] = float(np.mean(shares))
    return out


def _run(tree: Path, seed: int, n: int) -> dict[str, float]:
    env = {**os.environ, "PYTHONPATH": str(tree)}
    cmd = [sys.executable, "-P", __file__, "--measure", str(seed), str(n)]
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    return json.loads(done.stdout.splitlines()[-1])


def _commit(tree: Path) -> str:
    cmd = ["git", "-C", str(tree), "rev-parse", "--short", "HEAD"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", type=Path)
    parser.add_argument("--rounds", type=int, default=5, choices=sorted(T975))
    parser.add_argument("--measure", nargs=2, type=int)
    args = parser.parse_args()
    if args.measure:
        print(json.dumps(measure(*args.measure)))
        return
    trees = {"old": args.old.resolve(), "new": ROOT}
    rounds: dict[int, list[dict]] = {n: [] for n in SIZES}
    for r in range(args.rounds):
        for n in SIZES:
            order = ("old", "new") if r % 2 == 0 else ("new", "old")
            rounds[n].append({name: _run(trees[name], r, n) for name in order})
            print(f"round {r + 1}, {n} memories done", flush=True)
    summary = {}
    for n, runs in rounds.items():
        summary[n] = {}
        for key in runs[0]["old"]:
            old, new = ([run[name][key] for run in runs] for name in ("old", "new"))
            row = {"old": statistics.mean(old), "new": statistics.mean(new)}
            if key.endswith("ms"):
                ratios = [a / b for a, b in zip(old, new, strict=True)]
                half = T975[args.rounds] * statistics.stdev(ratios) / math.sqrt(len(ratios))
                row |= {"times faster": statistics.mean(ratios), "plus or minus": half}
            else:
                row |= {"old range": [min(old), max(old)], "new range": [min(new), max(new)]}
            summary[n][key] = row
            print(n, key, {k: v if isinstance(v, list) else round(v, 3) for k, v in row.items()})
    result = {
        "data": "synthetic: random unit vectors, places and times within one day",
        "commits": {name: _commit(tree) for name, tree in trees.items()},
        "machine": ", ".join(
            [platform.processor(), platform.system(), "Python " + platform.python_version()]
        ),
        "settings": {"dimensions": DIM, "k": K, "rounds": args.rounds, "half_life_ms": HOUR},
        "summary": summary,
        "rounds": rounds,
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
