# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Test your own rule for "it was not there" on the rooms of the absence study.

Write a file with one function:

    def evidence(q):                    # q: a dict of arrays, one value per question
        return q["seen"] - q["score"]   # higher = more surely absent

and run it (see README.md in this folder for the data):

    python -m benchmarks.absence.bench my_rule.py

A rule that has to learn something also defines ``fit(q)``. It gets the development rooms with the
answers in ``q["present"]`` and returns anything; ``evidence(q, fitted)`` then receives it. Each
detector is one call. The test rooms' answers are never passed to a rule.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType

import numpy as np

from benchmarks.absence.classes import CLASSES
from benchmarks.absence.evaluate import FITTED, NEVER, room_scores, videos
from benchmarks.absence.learned import noticed, partly_seen
from benchmarks.absence.remote import DATA
from benchmarks.absence.rules import DETECTORS, Feat, curves, measure

CACHE = DATA / "bench"
AGAINST = {  # what a new rule is compared with: name on the page -> rule of the study
    "ECROM's term plus class frequency": "score_opportunity_and_class",
    "Low scores plus coverage (ours)": "soft_evidence",
    "Coverage and class, no scores": "learned_coverage",
    "ECROM's term alone": "score_times_opportunity",
    "Every frame an independent look": "independent_looks",
    "Share of the place seen": "seen",
}
SHARED = ("side", "window", "seen", "free", "occupied", "looks", "best_look")
BOOT = 2000
SEED = 20261223


def questions(r: Feat, det: str) -> dict[str, np.ndarray]:
    """What a rule may know about each question of one room. No answers."""
    ok = partly_seen(r)
    q = {k: r.col[k][ok].astype(float) for k in SHARED}
    q |= {
        "class_id": r.cls[ok],
        "class_name": np.array(CLASSES)[r.cls[ok]],
        "score": r.col[f"in_{det}_all"][ok].astype(float),
        "score_near": r.col[f"by_{det}_all"][ok].astype(float),
        "frames_with_score": r.col[f"times_{det}_all"][ok].astype(float),
        "reported": noticed(r, det)[ok],
    }
    return q


def _room(args: tuple[str, bool]) -> dict:
    """Questions, answers and the known rules' evidence for one room, cached on disk."""
    video, with_rules = args
    path = CACHE / f"{video}{'_rules' if with_rules else ''}.npz"
    if not path.exists():
        r = Feat(video)
        out = {f"{d}/q/{k}": v for d in DETECTORS for k, v in questions(r, d).items()}
        out["present"] = (r.col["present"] > 0)[partly_seen(r)]
        if with_rules:
            s = room_scores((video, json.loads(FITTED.read_text())))["s"]
            out |= {f"{d}/s/{k}": s[f"{d}/{k}"] for d in DETECTORS for k in AGAINST.values()}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def load(part: tuple[str, ...], with_rules: bool) -> list[dict]:
    names = [(v, with_rules) for p in part for v in videos(p)]
    with ProcessPoolExecutor(3) as pool:
        return list(pool.map(_room, names))


def ask(room: dict, det: str) -> dict[str, np.ndarray]:
    head = f"{det}/q/"
    return {k[len(head) :]: v for k, v in room.items() if k.startswith(head)}


def run(rule: ModuleType, dev: list[dict], test: list[dict]) -> dict[str, list[np.ndarray]]:
    """Detector -> per test room, the rule's evidence. Reported objects never get a No."""
    out = {}
    for det in DETECTORS:
        score: Callable = rule.evidence
        if hasattr(rule, "fit"):
            rows = [ask(r, det) for r in dev]
            q = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
            q["present"] = np.concatenate([r["present"] for r in dev])
            q["room"] = np.concatenate([np.full(len(r["present"]), i) for i, r in enumerate(dev)])
            fitted = rule.fit(q)

            def score(x: dict, fitted: object = fitted) -> np.ndarray:
                return rule.evidence(x, fitted)

        out[det] = []
        for r in test:
            q = ask(r, det)
            s = np.asarray(score(q), float)
            if s.shape != r["present"].shape or not np.isfinite(s).all():
                raise ValueError(f"evidence must be {r['present'].shape} finite numbers")
            out[det].append(np.where(q["reported"], NEVER, s))
    return out


def compare(mine: dict[str, list[np.ndarray]], test: list[dict]) -> dict:
    """Useful No at 5 % and 10 % wrong No, mean of the detectors, and paired differences."""
    present = [r["present"] for r in test]
    every = {"yours": mine} | {
        name: {d: [r[f"{d}/s/{rule}"] for r in test] for d in DETECTORS}
        for name, rule in AGAINST.items()
    }
    c = {n: [curves(s[d], present) for d in DETECTORS] for n, s in every.items()}
    draws = np.random.default_rng(SEED).integers(0, len(test), (BOOT, len(test)))

    def value(name: str, pick: np.ndarray | slice = slice(None)) -> np.ndarray:
        return np.mean([measure(x, pick)[:2] for x in c[name]], 0)

    boot = {n: np.array([value(n, d) for d in draws]) for n in c}
    out = {}
    for n in c:
        lo, hi = np.quantile(boot["yours"] - boot[n], (0.025, 0.975), axis=0)
        out[n] = {
            "useful_no": (100 * value(n)).round(1).tolist(),
            "yours_minus_this": (100 * (value("yours") - value(n))).round(1).tolist(),
            "interval": (100 * np.stack([lo, hi], 1)).round(1).tolist(),
        }
    return out


def table(res: dict) -> str:
    lines = [
        "| Rule | Useful No at 5 % wrong No | Yours minus this | At 10 % | Yours minus this |",
        "|---|---:|---|---:|---|",
    ]
    for name, r in sorted(res.items(), key=lambda kv: -kv[1]["useful_no"][0]):
        cells = []
        for i in (0, 1):
            lo, hi = r["interval"][i]
            gap = (
                "" if name == "yours" else f"{r['yours_minus_this'][i]:+.1f} [{lo:+.1f}, {hi:+.1f}]"
            )
            cells += [f"{r['useful_no'][i]:.1f} %", gap]
        lines.append(f"| {'**yours**' if name == 'yours' else name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Test a rule for 'it was not there'.")
    p.add_argument("rule", type=Path, help="a Python file that defines evidence(q)")
    path = p.parse_args().rule
    spec = importlib.util.spec_from_file_location("rule", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import {path}")
    rule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rule)
    dev = load(("development", "development_extra"), False) if hasattr(rule, "fit") else []
    test = load(("test",), True)
    print(table(compare(run(rule, dev, test), test)))
    print("\n40 test rooms, mean of two detectors, 95 % intervals from resampling rooms.")
    print("These rooms are public: they were blind for the registered study only.")


if __name__ == "__main__":
    main()
