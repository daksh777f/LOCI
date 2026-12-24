# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Is Vestige still the best judge of its own certainty when every rival gets calibrated?

    python -m benchmarks.memory_test.calibrated

A rule that only says 0 or 1 loses on squared error for a cheap reason: nobody told it how often it
is right. So here every memory, Vestige too, gets a monotone correction that is learned on one
design kitchen and applied to the other. Eyes with the miss rates measured on two real detectors.
Exploratory: two kitchens, simulated robot and eyes. No rule was changed for this.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks.kitchen.world import load
from benchmarks.memory_test import study
from benchmarks.memory_test.measured import eyes
from benchmarks.memory_test.replay import Eyes, Home, Replay


def said(task: tuple[str, str, str]) -> list[tuple[float, bool]]:
    """Every (belief, truth) of one memory in one kitchen, over the seeds of the study."""
    name, kind, label = task
    miss, confuse, repeat = eyes()[kind]
    others = [load(study.DATA, n, study.LEAD)[0] for n in study.DESIGN if n != name]
    world = Home(load(study.DATA, name, study.LEAD)[0], study.fit_prior(others))
    out = []
    for seed in range(study.SEEDS):
        robot = Replay(
            world, Eyes(miss, confuse, repeat, seed), study.entrants(miss, confuse)[label]
        )
        robot.run()
        out += robot.said
    return out


def isotonic(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The best rising correction: pool neighbours until the share of truth never falls."""
    blocks: list[list[float]] = []  # share, weight, lowest x
    for v in np.unique(x):
        blocks.append([float(y[x == v].mean()), float((x == v).sum()), float(v)])
        while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
            b, a = blocks.pop(), blocks.pop()
            w = a[1] + b[1]
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / w, w, a[2]])
    return np.array([b[2] for b in blocks]), np.array([b[0] for b in blocks])


def corrected(x: np.ndarray, rule: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    start, share = rule
    return share[np.clip(np.searchsorted(start, x, side="right") - 1, 0, None)]


def main() -> None:
    kinds, systems = list(eyes()), list(study.entrants(0.0, 0.0))
    tasks = [(k, e, s) for s in systems for e in kinds for k in study.DESIGN]
    with ProcessPoolExecutor(4) as pool:
        rows = {t: np.array(r, float) for t, r in zip(tasks, pool.map(said, tasks), strict=True)}
    table: dict = {}
    for e in kinds:
        for s in systems:
            cell = {}
            for k, other in (study.DESIGN, study.DESIGN[::-1]):
                (x, y), (x2, y2) = rows[k, e, s].T, rows[other, e, s].T
                fixed = corrected(x, isotonic(x2, y2))
                cell[k] = {
                    "asked": len(x),
                    "as it is": round(float(((x - y) ** 2).mean()), 4),
                    "corrected on the other kitchen": round(float(((fixed - y) ** 2).mean()), 4),
                }
            table.setdefault(e, {})[s] = cell
    out = {
        "note": "squared error of belief, lower is better; exploratory, two design kitchens; "
        "robot and eyes simulated, miss rates measured",
        "eyes": eyes(),
        "table": table,
    }
    path = study.RESULTS / "memory_test_calibrated.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for e, t in table.items():
        print(e)
        for s, c in t.items():
            print(
                f"  {s:26s}",
                *(
                    f"{k} {v['as it is']} -> {v['corrected on the other kitchen']}"
                    for k, v in c.items()
                ),
            )


if __name__ == "__main__":
    main()
