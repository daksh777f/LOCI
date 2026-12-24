# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Replay each kitchen with one part of memory taken away, and count what is found in time.

python -m benchmarks.kitchen.study design     # P01 and P08, used to choose everything
python -m benchmarks.kitchen.study test       # the other seven, once
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.kitchen.engine import VestigeMemory
from benchmarks.kitchen.fetch import DATA
from benchmarks.kitchen.robot import (
    LEAD_S,
    Map,
    Memory,
    Prior,
    Recall,
    Robot,
    clock_rule,
    fit_prior,
    rate,
    stay,
)
from benchmarks.kitchen.search import Learned, learn
from benchmarks.kitchen.world import is_closed, load

DESIGN = ("P01", "P08")
TEST = ("P02", "P03", "P04", "P05", "P06", "P07", "P09")
RESULTS = Path(__file__).resolve().parents[1] / "results"
SEEDS = (0, 1, 2)


def rebuild(robot: Robot) -> None:
    """Placebo: take the whole memory away and put an equal one back."""
    old, new = robot.memory, Memory(len(robot.world.places))
    new.looked = old.looked.copy()
    new.content = [set(c) for c in old.content]
    new.stays = {c: a.copy() for c, a in old.stays.items()}
    robot.memory = new


def in_closed_place(robot: Robot, number: int, request: object) -> bool:
    session = robot.world.sessions[number][0]
    where = session.things[request.thing].place(request.asked)  # type: ignore[attr-defined]
    return where is not None and is_closed(where)


def study(name: str, prior: Prior, policies: list[list[float]]) -> dict:
    """All conditions in one kitchen."""
    kitchen, quality = load(DATA, name, LEAD_S)
    world = Map(kitchen, prior)
    full = Robot(world, clock_rule).run()
    runs = {
        "full memory": full,
        "no memory": Robot(world, clock_rule, Recall(last_place=False, habits=False)).run(),
        "last place only": Robot(world, clock_rule, Recall(habits=False)).run(),
        "habits only": Robot(world, clock_rule, Recall(last_place=False)).run(),
        "true place known": Robot(world, clock_rule, Recall(truth=True)).run(),
        "placebo": Robot(world, clock_rule, before_answer=rebuild).run(),
        "full memory, never looks around": Robot(world, stay).run(),
    }
    for i, w in enumerate(policies):
        runs[f"learned looking, seed {i}"] = Robot(world, Learned(np.array(w))).run()
    out: dict = {
        "requests": len(full.ledger),
        "days": len({s.name[4:12] for s in kitchen.sessions}),
        "hours": round(sum(s.length for s in kitchen.sessions) / 3600, 2),
        "places": len(world.places),
        "annotation": quality,
        "found in time": {k: rate(r) for k, r in runs.items()},
        "metres": {k: round(r.metres) for k, r in runs.items()},
        "placebo changed": sum(
            a != b for a, b in zip(full.ledger, runs["placebo"].ledger, strict=True)
        ),
    }
    closed = {}
    for k, r in runs.items():
        hits = [t is not None for n, q, t in r.ledger if in_closed_place(r, n, q)]
        closed[k] = float(np.mean(hits))
    out["found in time, thing in a closed place"] = closed
    out["why missed with full memory"] = dict(
        Counter(full.causes.get((n, q), "never asked") for n, q, t in full.ledger if t is None)
    )
    return out


def through_the_engine(name: str, prior: Prior) -> dict:
    kitchen, _ = load(DATA, name, LEAD_S)
    world = Map(kitchen, prior)
    plain = Robot(world, clock_rule).run()
    engine = Robot(world, clock_rule, memory=VestigeMemory).run()
    return {
        "kitchen": name,
        "memories written": engine.memory.events,  # type: ignore[attr-defined]
        "same ledger": plain.ledger == engine.ledger,
    }


def other_notice(name: str, lead: float) -> dict:
    """The primary comparison with more or less notice. Habits come from the design kitchens."""
    prior = fit_prior([load(DATA, n, lead)[0] for n in DESIGN if n != name])
    world = Map(load(DATA, name, lead)[0], prior)
    none = Recall(last_place=False, habits=False)
    found = {
        "full memory": rate(Robot(world, clock_rule).run()),
        "no memory": rate(Robot(world, clock_rule, none).run()),
    }
    return {"found in time": found}


def sign_flip(differences: list[float]) -> float:
    """Exact two-sided p: how often a random sign pattern is at least as far from zero."""
    d = np.array(differences)
    flips = [abs(np.mean(d * s)) for s in itertools.product((1, -1), repeat=len(d))]
    return float(np.mean(np.array(flips) >= abs(d.mean()) - 1e-12))


def compare(kitchens: dict[str, dict], a: str, b: str) -> dict:
    d = [k["found in time"][a] - k["found in time"][b] for k in kitchens.values()]
    return {
        "mean difference": float(np.mean(d)),
        "smallest": min(d),
        "largest": max(d),
        "kitchens above zero": sum(x > 0 for x in d),
        "p": sign_flip(d),
    }


def _learn(seed: int) -> list[float]:
    kitchens = [load(DATA, n, LEAD_S)[0] for n in DESIGN]
    prior = fit_prior(kitchens)
    return learn([Map(k, prior) for k in kitchens], seed).tolist()


def main() -> None:
    part = argparse.ArgumentParser()
    part.add_argument("part", choices=("design", "test"))
    chosen = part.parse_args().part
    design = {n: load(DATA, n, LEAD_S)[0] for n in DESIGN}
    names = DESIGN if chosen == "design" else TEST
    with ProcessPoolExecutor(3) as pool:
        if chosen == "design":  # each design kitchen with the habits of the other one
            priors = [fit_prior([design[o] for o in DESIGN if o != n]) for n in names]
            policies: list[list[float]] = []
            engine = [
                pool.submit(through_the_engine, n, p) for n, p in zip(names, priors, strict=True)
            ]
        else:
            priors = [fit_prior(list(design.values()))] * len(names)
            policies = list(pool.map(_learn, SEEDS))
            engine = []
        kitchens = dict(
            zip(names, pool.map(study, names, priors, [policies] * len(names)), strict=True)
        )
        checks = [e.result() for e in engine]
        notice = {}
        for lead in (8.0, 20.0):
            runs = dict(zip(names, pool.map(other_notice, names, [lead] * len(names)), strict=True))
            notice[f"{lead:g} s"] = compare(runs, "full memory", "no memory")
    for k in kitchens.values():
        if policies:
            k["found in time"]["learned looking"] = float(
                np.mean([k["found in time"][f"learned looking, seed {i}"] for i in SEEDS])
            )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    result = {
        "commit": commit.stdout.strip(),
        "data": "HD-EPIC movement annotations, real people; the robot is simulated",
        "kitchens": kitchens,
        "policies": policies,
        "engine check": checks,
    }
    if chosen == "test":
        result["comparisons"] = {
            "primary: full memory - no memory": compare(kitchens, "full memory", "no memory"),
            "full memory - last place only": compare(kitchens, "full memory", "last place only"),
            "full memory - habits only": compare(kitchens, "full memory", "habits only"),
            "true place known - full memory": compare(kitchens, "true place known", "full memory"),
            "learned looking - clock rule": compare(kitchens, "learned looking", "full memory"),
            "clock rule - never looks around": compare(
                kitchens, "full memory", "full memory, never looks around"
            ),
        }
    result["other notice"] = notice
    path = RESULTS / f"kitchen_{chosen}.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for n, k in kitchens.items():
        print(n, {c: round(v, 3) for c, v in k["found in time"].items()})
        print("  ", k["why missed with full memory"], "placebo changed", k["placebo changed"])
    print(json.dumps(result.get("comparisons", checks), indent=1))


if __name__ == "__main__":
    main()
