# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""After the test: was the hand-made rival of the learned policy weak, or the middle a bad place?

python -m benchmarks.kitchen.check_ahead    # needs kitchen_ahead_test.json
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks.kitchen.ahead import Watcher, cover, once, recent
from benchmarks.kitchen.fetch import DATA
from benchmarks.kitchen.robot import Map, fit_prior, rate
from benchmarks.kitchen.study import RESULTS, TEST, sign_flip
from benchmarks.kitchen.study_ahead import ALL
from benchmarks.kitchen.world import load

LEAD = 4.0
FADES = (5.0, 10.0, 20.0, 40.0, 80.0, 200.0, 1000.0, 1e9)  # 1e9: all use so far counts the same


def scores(name: str) -> list[float]:
    teachers = [load(DATA, n, LEAD)[0] for n in ALL if n != name]
    world = Map(load(DATA, name, LEAD)[0], fit_prior(teachers))
    return [rate(Watcher(world, once(cover(recent(f), LEAD))).run()) for f in FADES]


def main() -> None:
    test = json.loads((RESULTS / "kitchen_ahead_test.json").read_text(encoding="utf-8"))
    learned = np.array(
        [test["4 s"]["kitchens"][n]["found in time"]["learned waiting"] for n in TEST]
    )
    with ProcessPoolExecutor(3) as pool:
        table = dict(zip(ALL, pool.map(scores, ALL), strict=True))
    tuned, chosen = [], []
    for n in TEST:  # the fade that is best on average in the other eight kitchens
        best = int(np.mean([table[o] for o in ALL if o != n], axis=0).argmax())
        tuned.append(table[n][best])
        chosen.append(FADES[best])
    rivals = {f"fade {f:g} s": np.array([table[n][i] for n in TEST]) for i, f in enumerate(FADES)}
    rivals["fade tuned on the other eight"] = np.array(tuned)
    rivals["best fade of each kitchen, chosen with its own score"] = np.array(
        [max(table[n]) for n in TEST]
    )
    out: dict = {"note": "made after the test, not registered", "chosen fades": chosen}
    for k, v in rivals.items():
        d = learned - v
        out[k] = {
            "found in time": v.tolist(),
            "learned minus this": float(d.mean()),
            "kitchens above zero": int((d > 0).sum()),
            "p": sign_flip(d.tolist()),
        }
        print(f"{k:55} {v.mean():.4f} learned {100 * d.mean():+.2f} {(d > 0).sum()}/7", end=" ")
        print(f"p {out[k]['p']:.3f}")
    path = RESULTS / "kitchen_ahead_check.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
