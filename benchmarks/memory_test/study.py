# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Every memory in the same kitchens with the same eyes.

python -m benchmarks.memory_test.study design    # P01 and P08, may be run at any time
python -m benchmarks.memory_test.study leave     # how often do things leave unseen?
python -m benchmarks.memory_test.study choose    # which of my two rules is the default?
python -m benchmarks.memory_test.study engine    # the same answers from Vestige itself?
python -m benchmarks.memory_test.study test      # the other seven, once, after the plan is pushed
"""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks.kitchen.fetch import DATA
from benchmarks.kitchen.robot import fit_prior, rate
from benchmarks.kitchen.study import RESULTS, TEST, sign_flip
from benchmarks.kitchen.world import load
from benchmarks.memory_test.replay import NO_MEMORY, Eyes, Home, KnowsPlaces, Replay, honesty
from benchmarks.memory_test.systems import (
    DEPENDS,
    FRESH,
    VISIT_GAP_S,
    ForgetsAtOnce,
    Visits,
    entrants,
    new_look,
)
from benchmarks.memory_test.systems import engine as in_engine

DESIGN = ("P01", "P08")
LEAD = 12.0
CONFUSE = 0.05  # assumed, not measured
EYES = {
    "perfect": (0.0, 0.0, 0.0),
    "12 % missed, fresh every look": (0.12, CONFUSE, 0.0),
    "12 % missed, half repeat": (0.12, CONFUSE, 0.5),
    "12 % missed, all repeat": (0.12, CONFUSE, 1.0),
    "30 % missed, fresh every look": (0.30, CONFUSE, 0.0),
    "30 % missed, all repeat": (0.30, CONFUSE, 1.0),
}
SEEDS = 3
T90 = {2: 6.314, 7: 1.943}  # two-sided 90 % t, by the number of kitchens
CHOSEN = FRESH  # by the rule in choose()


NONE, KNOWS = "no memory", "knows every true place"
SYSTEMS = (NONE, *entrants(0.0, 0.0), KNOWS)


def job(task: tuple[str, str, str]) -> dict:
    """One memory in one kitchen with one kind of eyes, as a mean over the seeds."""
    name, eyes, label = task
    miss, confuse, repeat = EYES[eyes]
    others = [load(DATA, n, LEAD)[0] for n in DESIGN if n != name]
    world = Home(load(DATA, name, LEAD)[0], fit_prior(others))
    system = entrants(miss, confuse).get(label, ForgetsAtOnce)
    found, said = [], []
    for seed in range(SEEDS if miss else 1):
        look = Eyes(miss, confuse, repeat, seed)
        if label == NONE:
            robot = Replay(world, look, system, NO_MEMORY)
        else:
            robot = (KnowsPlaces if label == KNOWS else Replay)(world, look, system)
        found.append(rate(robot.run()))
        said += robot.said
    return {"found": float(np.mean(found)), **honesty(said)}


def check(task: tuple[str, str]) -> tuple[str, str, int, int]:
    """Replay with the plain rule and with the engine: how many requests end differently?"""
    name, label = task
    miss, confuse, repeat = EYES["12 % missed, half repeat"]
    world = Home(
        load(DATA, name, LEAD)[0],
        fit_prior([load(DATA, n, LEAD)[0] for n in DESIGN if n != name]),
    )
    eyes = Eyes(miss, confuse, repeat)
    a = Replay(world, eyes, entrants(miss, confuse)[label]).run()
    b = Replay(world, eyes, in_engine(miss, confuse)[label]).run()
    return name, label, len(a.ledger), sum(x != y for x, y in zip(a.ledger, b.ledger, strict=True))


class Counts(Visits):
    """With perfect eyes: at the next look, is the thing still where it was seen last?"""

    def __init__(self, spots: np.ndarray) -> None:
        super().__init__(spots)
        self.stayed = {"between visits": [0, 0], "between looks of a visit": [0, 0]}

    def looked(self, place: int, t: float, found: set[str]) -> None:
        if new_look(dict(self.last), place, t, found):
            for cls, visits in self.misses[place].items():
                if visits == [0]:
                    pause = t - self.time[place, cls] > VISIT_GAP_S
                    row = self.stayed["between visits" if pause else "between looks of a visit"]
                    row[0] += 1
                    row[1] += cls not in found
        super().looked(place, t, found)


def leave() -> None:
    out: dict[str, dict] = {}
    for name in DESIGN:
        others = [load(DATA, n, LEAD)[0] for n in DESIGN if n != name]
        robot = Replay(Home(load(DATA, name, LEAD)[0], fit_prior(others)), Eyes(), Counts).run()
        stayed = robot.memory.system.stayed
        out[name] = {k: {"looks": a, "left": b, "share": b / a} for k, (a, b) in stayed.items()}
        rows = [s[0] for s in robot.world.sessions]
        after = [
            thing.cls in {x.cls for x in later.things}
            for now, later in zip(rows, rows[1:], strict=False)
            for thing in now.things
        ]
        out[name]["things without a label in the next session"] = {
            "things": len(after),
            "without": after.count(False),
            "share": after.count(False) / len(after),
        }
    print(json.dumps(out, indent=1))
    path = RESULTS / "memory_test_leave.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


def choose() -> None:
    """Which of my two rules is the default? Fixed before I looked: the lowest squared error,
    as a mean over the five kinds of eyes that make errors and both design kitchens."""
    tasks = [(n, e, s) for s in (FRESH, DEPENDS) for e in EYES if e != "perfect" for n in DESIGN]
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(job, tasks))
    out: dict = {
        s: {
            e: float(
                np.mean(
                    [
                        r["squared error"]
                        for t, r in zip(tasks, rows, strict=True)
                        if t[1:] == (e, s)
                    ]
                )
            )
            for e in EYES
            if e != "perfect"
        }
        for s in (FRESH, DEPENDS)
    }
    out["mean"] = {s: float(np.mean(list(out[s].values()))) for s in (FRESH, DEPENDS)}
    print(json.dumps(out, indent=1))
    path = RESULTS / "memory_test_choice.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


def engine() -> None:
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(check, [(n, s) for n in DESIGN for s in in_engine(0.0, 0.0)]))
    for row in rows:
        print("{}  {}: {} requests, {} end differently in the engine".format(*row))
    keys = ("kitchen", "memory", "requests", "different")
    out = [dict(zip(keys, row, strict=True)) for row in rows]
    path = RESULTS / "memory_test_engine.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


def main(which: str) -> None:
    kitchens = DESIGN if which == "design" else TEST
    tasks = [(n, e, s) for s in SYSTEMS for e in EYES for n in kitchens]
    with ProcessPoolExecutor(5) as pool:
        done = dict(zip(tasks, pool.map(job, tasks), strict=True))
    table = {e: {s: {n: done[n, e, s] for n in kitchens} for s in SYSTEMS} for e in EYES}
    out: dict = {"kitchens": list(kitchens), "eyes": EYES, "seeds": SEEDS, "table": table}
    out["commit"] = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    out["learned from"] = "habits from P01 and P08, without the kitchen that is scored"

    def found(eyes: str, system: str) -> np.ndarray:
        return np.array([table[eyes][system][n]["found"] for n in kitchens])

    def error(eyes: str, system: str) -> np.ndarray:
        return np.array([table[eyes][system][n]["squared error"] for n in kitchens])

    for eyes in EYES:
        print(f"\n{eyes:36} found  to newest | error | wrong 'gone' | gone things called gone")
        for s in SYSTEMS:
            v, d = found(eyes, s), found(eyes, s) - found(eyes, "newest sighting")
            line = f"  {s:34} {100 * v.mean():5.1f}  {100 * d.mean():+5.1f}"
            if s not in (NONE, KNOWS):
                rows = [table[eyes][s][n] for n in kitchens]
                no, wrong, gone = (
                    sum(r[k] for r in rows)
                    for k in ("says gone", "says gone but there", "truly gone")
                )
                line += f" | {error(eyes, s).mean():.4f} | {100 * wrong / max(no, 1):4.1f} %"
                line += f" | {100 * (no - wrong) / gone:4.1f} %"
            print(line)

    new, old, doubt, newest = CHOSEN, SYSTEMS[5], SYSTEMS[4], SYSTEMS[2]
    print("\nmy rule - the best simple rival, picked on these kitchens")
    out["against the best simple rival"] = {}
    for eyes in EYES:
        most = max(SYSTEMS[1:5], key=lambda s: found(eyes, s).mean())
        least = min(SYSTEMS[1:5], key=lambda s: error(eyes, s).mean())
        d, e = found(eyes, new) - found(eyes, most), error(eyes, new) - error(eyes, least)
        half = float(T90[len(d)] * d.std(ddof=1) / len(d) ** 0.5)
        out["against the best simple rival"][eyes] = {
            "found": {
                "rival": most,
                "each": d.tolist(),
                "mean": float(d.mean()),
                "90 % interval, plus or minus": half,
                "level within 1 point": bool(abs(d.mean()) + half <= 0.01),
            },
            "squared error": {"rival": least, "each": e.tolist(), "mean": float(e.mean())},
        }
        gap = f"{100 * d.mean():+5.1f} +- {100 * half:.1f} ({most})"
        print(f"{eyes:30} {gap} | {e.mean():+.4f} ({least})")
    fresh, repeats = "30 % missed, fresh every look", "30 % missed, all repeat"
    often, always = "12 % missed, fresh every look", "12 % missed, all repeat"
    questions = {
        "1. squared error: mine - doubt": error(always, new) - error(always, doubt),
        "2. found: mine - before": found(often, new) - found(often, old),
        "3. lead of doubt: repeats - fresh": (found(repeats, doubt) - found(repeats, newest))
        - (found(fresh, doubt) - found(fresh, newest)),
    }
    for eyes in (fresh, repeats):
        lead = (found(eyes, doubt) - found(eyes, newest)).mean()
        room = (found(eyes, KNOWS) - found(eyes, newest)).mean()
        print(
            f"{eyes}: doubt takes {100 * lead / room:.0f} % of the room above the newest sighting"
        )
    ps = {q: sign_flip(d.tolist()) for q, d in questions.items()}
    out["registered"], before = {}, 0.0
    print()
    for i, q in enumerate(sorted(ps, key=lambda k: ps[k])):
        before = max(before, min(1.0, ps[q] * (len(ps) - i)))
        d = questions[q]
        out["registered"][q] = {"each": d.tolist(), "mean": float(d.mean()), "holm": before}
        print(
            f"{q:36} {100 * d.mean():+6.2f}  {(d > 0).sum()}/{len(d)} up  p after Holm {before:.3f}"
        )
    path = RESULTS / f"memory_test_{which}.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    extra = {"engine": engine, "leave": leave, "choose": choose}
    extra[sys.argv[1]]() if sys.argv[1] in extra else main(sys.argv[1])
