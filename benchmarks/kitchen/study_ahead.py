# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The better robot, step by step, and a learned policy against the best hand-made rule.

python -m benchmarks.kitchen.study_ahead design    # P01 and P08, used to choose everything
python -m benchmarks.kitchen.study_ahead test      # the other seven: a second use, see the plan
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks.kitchen.ahead import (
    Custom,
    Watcher,
    cover,
    follow,
    knows_next,
    learn_places,
    lessons,
    once,
    recent,
    timer,
)
from benchmarks.kitchen.fetch import DATA
from benchmarks.kitchen.robot import REOPEN_S, Map, Recall, Robot, clock_rule, fit_prior, rate
from benchmarks.kitchen.study import DESIGN, RESULTS, TEST, compare
from benchmarks.kitchen.world import load

ALL = tuple(sorted((*DESIGN, *TEST)))
LEADS = (4.0, 12.0)
FADE_S = 20.0  # best hand-made rule on the design kitchens


def study(name: str, lead: float) -> dict:
    """Every step in one kitchen. Habits and the learned policy come from the other eight."""
    kitchens = {n: load(DATA, n, lead)[0] for n in ALL}
    others = [n for n in ALL if n != name]

    def without(n: str) -> list:
        return [kitchens[o] for o in others if o != n]

    sets = [lessons(Map(kitchens[n], fit_prior(without(n))), Custom.of(without(n))) for n in others]
    teachers = [kitchens[n] for n in others]
    policy = learn_places(sets, Custom.of(teachers))
    world = Map(kitchens[name], fit_prior(teachers))
    runs = {
        "first robot": Robot(world, clock_rule),
        "+ breaks off idle walks": Watcher(world, timer(REOPEN_S), watch=False),
        "+ watches the person": Watcher(world, timer(REOPEN_S)),
        "+ opens each place once": Watcher(world, once()),
        "+ waits where the person works": Watcher(world, once(cover(recent(FADE_S), lead))),
        "learned waiting": Watcher(world, once(cover(policy.chance, lead))),
        "follows the person": Watcher(world, once(follow)),
        "opens doors all the time": Watcher(world, timer(150.0)),
        "knows where the next need is": Watcher(world, once(knows_next)),
        "true places known": Watcher(world, once(), recall=Recall(truth=True)),
    }
    hours = sum(s.length for s in kitchens[name].sessions) / 3600
    for r in runs.values():
        r.run()
    return {
        "requests": len(runs["first robot"].ledger),
        "examples": sum(len(y) for _, y in sets),
        "found in time": {k: rate(r) for k, r in runs.items()},
        "metres per hour": {k: round(r.metres / hours, 1) for k, r in runs.items()},
        "idle doors per hour": {
            k: round(r.idle_doors / hours, 1) for k, r in runs.items() if isinstance(r, Watcher)
        },
        "weights": [round(float(w), 4) for w in policy.weights],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("design", "test"))
    part = parser.parse_args().part
    names = DESIGN if part == "design" else TEST
    jobs = [(n, lead) for lead in LEADS for n in names]
    with ProcessPoolExecutor(3) as pool:
        done = list(pool.map(study, *zip(*jobs, strict=True)))
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    result: dict = {
        "commit": commit.stdout.strip(),
        "data": "HD-EPIC movement annotations, real people; the robot is simulated",
    }
    steps = list(done[0]["found in time"])
    for lead in LEADS:
        k = {n: d for (n, at), d in zip(jobs, done, strict=True) if at == lead}
        result[f"{lead:g} s"] = {"kitchens": k}
        print(f"\n{lead:g} s of notice")
        for s in steps:
            values = [d["found in time"][s] for d in k.values()]
            print(f"{s:31} mean {np.mean(values):.3f} ", *[f"{v:.3f}" for v in values])
        if part == "test":
            pairs = [
                ("+ opens each place once", "first robot"),
                *zip(steps[1:5], steps[:4], strict=True),
                ("learned waiting", "+ waits where the person works"),
                ("knows where the next need is", "+ waits where the person works"),
                ("opens doors all the time", "+ opens each place once"),
            ]
            c = {f"{a} | {b}": compare(k, a, b) for a, b in pairs}
            result[f"{lead:g} s"]["comparisons"] = c
            for q, v in c.items():
                print(f"{q}: {100 * v['mean difference']:+.1f}, p {v['p']:.3f}")
    if part == "test":
        questions = {
            "better robot, 12 s": ("12 s", "+ opens each place once | first robot"),
            "waits where the person works, 4 s": (
                "4 s",
                "+ waits where the person works | + opens each place once",
            ),
            "learning, 4 s": ("4 s", "learned waiting | + waits where the person works"),
        }
        p = {q: result[at]["comparisons"][c]["p"] for q, (at, c) in questions.items()}
        worst = 0.0
        for i, q in enumerate(sorted(p, key=p.__getitem__)):  # Holm
            worst = max(worst, min(1.0, p[q] * (len(p) - i)))
            result.setdefault("registered questions, p after Holm", {})[q] = worst
        print(result["registered questions, p after Holm"])
    path = RESULTS / f"kitchen_ahead_{part}.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
