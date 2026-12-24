# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""After the fact: do the two kitchen studies change when untouched things stay visible?

python -m benchmarks.memory_test.untouched    # writes kitchen_untouched_check.json
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import benchmarks.kitchen.study_ahead as ahead
from benchmarks.kitchen.fetch import DATA
from benchmarks.kitchen.robot import Map, Recall, Robot, clock_rule, fit_prior, rate
from benchmarks.kitchen.study import DESIGN, RESULTS, TEST, sign_flip
from benchmarks.kitchen.world import load
from benchmarks.memory_test.replay import NO_MEMORY, Home


def job(task: tuple[str, str]) -> dict[str, float]:
    part, name = task
    if part == "first study":
        prior = fit_prior([load(DATA, n, 12.0)[0] for n in DESIGN])
        out = {}
        for label, kind in (("published", Map), ("untouched stay", Home)):
            world = kind(load(DATA, name, 12.0)[0], prior)
            for memory, recall in (("memory", Recall()), ("no memory", NO_MEMORY)):
                out[f"{memory}, {label}"] = rate(Robot(world, clock_rule, recall=recall).run())
        return out
    ahead.Map = Home  # type: ignore[misc]
    return ahead.study(name, float(part.split()[0]))["found in time"]


def main() -> None:
    parts = ("4 s", "12 s", "first study")
    tasks = [(p, n) for p in parts for n in TEST]
    with ProcessPoolExecutor(5) as pool:
        done = dict(zip(tasks, pool.map(job, tasks), strict=True))
    old = json.loads((RESULTS / "kitchen_ahead_test.json").read_text(encoding="utf-8"))
    out: dict = {"note": "made after both studies, not registered"}
    for p in parts:
        rows = {k: [done[p, n][k] for n in TEST] for k in done[p, TEST[0]]}
        out[p] = {"kitchens": list(TEST), "found in time": rows}
        for k, v in rows.items():
            before = ""
            if p != "first study":
                was = [old[p]["kitchens"][n]["found in time"][k] for n in TEST]
                before = f"was {100 * np.mean(was):5.1f}"
            print(f"{p:12} {k:32} {100 * np.mean(v):5.1f}  {before}")
    first = out["first study"]["found in time"]
    ladder4, ladder12 = out["4 s"]["found in time"], out["12 s"]["found in time"]
    once, waits = "+ opens each place once", "+ waits where the person works"
    pairs = {
        "memory - no memory": (first["memory, untouched stay"], first["no memory, untouched stay"]),
        "better robot, 12 s": (ladder12[once], ladder12["first robot"]),
        "waits where the person works, 4 s": (ladder4[waits], ladder4[once]),
        "learning, 4 s": (ladder4["learned waiting"], ladder4[waits]),
    }
    out["comparisons"] = {}
    for k, (a, b) in pairs.items():
        d = np.array(a) - np.array(b)
        p_value = sign_flip(d.tolist())
        out["comparisons"][k] = {"each": d.tolist(), "mean": float(d.mean()), "p": p_value}
        print(f"{k:36} {100 * d.mean():+5.1f}  {(d > 0).sum()}/7  p {p_value:.3f}")
    path = RESULTS / "kitchen_untouched_check.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
