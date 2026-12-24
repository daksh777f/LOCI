"""Does it help to model repeated misses better? Tried after the test, on the design kitchens only.

``Vestige, looks depend`` forgets that a thing that was just detected is not hidden. ``Types`` knows
it. One version is told how often misses repeat, which no real robot knows, so it shows what
such a model can gain at best here. The other assumes that half of them do.

    python -m benchmarks.memory_test.repeats
"""

import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks.memory_test import study
from benchmarks.memory_test.systems import FRESH, Visits, entrants, fresh
from vestige.presence import Rates


def state_belief(visits: Sequence[int], m: float, q: float, r: Rates) -> float:
    """Chance that a thing is still there. Three ways to be there: *f* misses are drawn at every
    look, *v* visible for the whole visit, *h* hidden for the whole visit. *q* is the share of
    lasting draws. The first visit began with a detection, so nothing is hidden in it."""
    m = max(m, 0.02)
    gone = r.wrong
    f, v, h = (1 - gone) * (1 - q), (1 - gone) * q, 0.0
    for i, looks in enumerate(visits):
        if i:
            there = f + v + h
            gone += there * r.leave_visit
            there *= 1 - r.leave_visit
            f, v, h = there * (1 - q), there * q * (1 - m), there * q * m
        for _ in range(min(looks, 200)):
            gone += (f + v + h) * r.leave_look
            f, v, h = f * m, v * 0.02, h
            f, v, h = (x * (1 - r.leave_look) for x in (f, v, h))
        total = f + v + h + gone
        f, v, h, gone = f / total, v / total, h / total, gone / total
    return f + v + h


class Types(Visits):
    """Like Visits, with the belief above."""

    def __init__(self, spots: np.ndarray, rates: Rates, m: float, q: float) -> None:
        super().__init__(spots, rates)
        self.m, self.q = m, q

    def where(self, cls: str, t: float) -> np.ndarray:
        rows = (x.get(cls) for x in self.misses)
        return np.array(
            [0.0 if v is None else state_belief(v, self.m, self.q, self.rates) for v in rows]
        )


TOLD, HALF = "repeats modelled, told how many", "repeats modelled, half assumed"
RULES = ("believes the last look", FRESH, TOLD, HALF)
EYES = [e for e in study.EYES if e != "perfect"]


def job(task: tuple[str, str, str]) -> dict:
    name, eyes, label = task
    if label in (TOLD, HALF):
        miss, confuse, repeat = study.EYES[eyes]
        q = repeat if label == TOLD else 0.5
        study.entrants = lambda m, c: {label: lambda s: Types(s, fresh(m, c), miss, q)}
    else:
        study.entrants = entrants
    return study.job(task)


def main() -> None:
    tasks = [(k, e, r) for e in EYES for r in RULES for k in study.DESIGN]
    with ProcessPoolExecutor(4) as pool:
        rows = dict(zip(tasks, pool.map(job, tasks), strict=True))
    out = {
        "kitchens": list(study.DESIGN),
        "note": "exploratory, after the test, two design kitchens; robot and eyes simulated",
        "table": {e: {r: {k: rows[k, e, r] for k in study.DESIGN} for r in RULES} for e in EYES},
    }
    path = study.RESULTS / "memory_test_repeats.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for e in EYES:
        print(e)
        for r in RULES:
            x = [rows[k, e, r] for k in study.DESIGN]
            found = " ".join(f"{100 * y['found']:5.1f}" for y in x)
            error = " ".join(f"{y['squared error']:.4f}" for y in x)
            print(f"  {r:32s} found {found} | error {error}")


if __name__ == "__main__":
    main()
