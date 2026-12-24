# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Learn when to look into which closed place.

Direct policy search with the cross-entropy method. The recording does not react
to the robot, so the return of a policy is exact: replay the kitchen, count what
was found in time. Credit reaches over days, which matters because a look into a
cupboard can pay off much later.
"""

from __future__ import annotations

import numpy as np

from benchmarks.kitchen.robot import REOPEN_S, Map, Robot, rate

START = np.array([-2 * np.log1p(REOPEN_S), 2.0, 0, 0, 0, -1.0, 0, 0, 0, 0, 0])  # the clock rule
SPREAD = np.array([1.5, 0.5, 1.0, 0.7, 0.7, 1.0, 1.0, 1.0, 0.7, 1.0, 0.4])
ROUNDS, TRIES = 12, 24


class Learned:
    """Open the closed place with the highest score, or stay if none is above 0."""

    def __init__(self, weights: np.ndarray) -> None:
        self.weights = weights

    def __call__(self, robot: Robot) -> int:
        w = robot.world
        n = len(w.places)
        looked = robot.memory.looked
        age = np.log1p(np.minimum(robot.now - looked, 1e6))
        elsewhere = np.log(w.prior("*") * n / 2 + 0.02)  # demand in other kitchens
        here = (robot.taken + 0.5) / (robot.taken.sum() + 0.5 * n) * n
        asked = robot.session.requests[max(0, robot.next - 12) : robot.next]
        busy = sum(robot.t - r.asked < 60 for r in asked) / 3
        features = np.stack(
            [
                np.ones(n),
                age,
                looked < 0,
                elsewhere,
                np.log(here),
                w.seconds[robot.at] / 10,
                np.full(n, busy),
                np.full(n, min(robot.t, 1800) / 1800),
                np.log1p([len(c) for c in robot.memory.content]),
                np.full(n, float(w.closed[robot.at])),
                elsewhere * (age - 7),
            ]
        )
        score = np.where(w.closed, self.weights @ features, -np.inf)
        score[robot.at] = -np.inf
        best = int(score.argmax())
        return best if score[best] > 0 else -1


def learn(worlds: list[Map], seed: int) -> np.ndarray:
    """The policy that finds most in time over *worlds*."""
    rng = np.random.default_rng(seed)

    def value(weights: np.ndarray) -> float:
        return float(np.mean([rate(Robot(w, Learned(weights)).run()) for w in worlds]))

    mean, spread = START.copy(), SPREAD.copy()
    best = (value(mean), mean)
    for _ in range(ROUNDS):
        tries = [mean + spread * rng.normal(size=len(mean)) for _ in range(TRIES)]
        values = np.array([value(t) for t in tries])
        top = [tries[i] for i in np.argsort(-values)[: TRIES // 4]]
        if values.max() > best[0]:
            best = (float(values.max()), tries[int(values.argmax())])
        mean = 0.3 * mean + 0.7 * np.mean(top, axis=0)
        spread = 0.3 * spread + 0.7 * np.maximum(np.std(top, axis=0), 0.1)
    return best[1]
