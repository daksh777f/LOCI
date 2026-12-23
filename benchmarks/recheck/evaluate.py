# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Does a better model of misses choose better places for a second look? Exploratory.

All 100 recordings were used before, in the absence study. Learned rules are cross-fitted.

    python -m benchmarks.recheck.evaluate    # writes results/recheck.json and recheck.md
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.absence.features import SIZES
from benchmarks.recheck.rank import GRID, IN_VIEW, MIN_LATER, Replay, expected, fit, recovery
from benchmarks.recheck.replay import DETECTORS, PARTS, rooms_of

RESULTS = Path(__file__).resolve().parents[1] / "results"
FOLDS, SPLITS, BOOT, SEED = 5, 10, 5000, 20261223
BUDGETS = (0.1, 0.25, 0.5)
BASE = "least_seen"
RULES = {  # what the memory has to store for each, and its name on the page
    "arbitrary_order": "Nothing: arbitrary order",
    "score_only": "Best detector score and class",
    "near_2m": "Robot position: fewest frames within 2 m",
    "far_from_path": "Robot position: farthest from the path",
    "least_seen": "Share of the place seen: least first",
    "exposure_times_score": "Share seen and best score (ECROM's term), class",
    "learned_coverage": "Everything about viewing, class (learned)",
    "soft_evidence": "The same plus best score (learned)",
    "independent_looks": "Chance of a miss, frames independent",
    "dependent_looks": "Chance of a miss, frames linked",
    "best_possible": "Best possible order",
}


def orders(r: Replay, det: str, model: dict) -> dict[str, np.ndarray]:
    """Rule -> value per place; the highest is checked first."""
    out = {k: v.sum(1) for k, v in expected(r, det, model).items()}
    return out | {
        "least_seen": 1 - r.place[:, 0],
        "arbitrary_order": np.zeros(len(r.place)),
        "near_2m": -(r.distance <= 2).sum(1).astype(float),
        "far_from_path": r.distance.min(1),
    }


def second_look(rooms: list[Replay], splits: list[list[dict]], in_view: bool) -> dict:
    """Missed objects recovered by the order of each rule, and paired gaps to ``BASE``.

    One random split into folds can decide whether a learned rule looks better, so every number is
    the mean of several splits. ``splits_above_zero`` counts splits whose own interval is above 0.
    """
    targets = [r.in_view if in_view else r.target for r in rooms]
    n = np.array([t.sum() for t in targets])

    def curves(rule: str, values: list[dict]) -> np.ndarray:
        return np.array(
            [
                recovery(r, t.sum(1) if rule == "best_possible" else v[rule], t)
                for r, v, t in zip(rooms, values, targets, strict=True)
            ]
        )

    c = {rule: np.array([curves(rule, v) for v in splits]) for rule in RULES}
    area = {rule: np.trapezoid(x, GRID, axis=2) for rule, x in c.items()}  # splits x rooms
    draws = np.random.default_rng(SEED).integers(0, len(rooms), (BOOT, len(rooms)))
    total = np.maximum(n[draws].sum(1), 1)

    def interval(gap: np.ndarray) -> np.ndarray:
        return np.quantile(gap[draws].sum(1) / total, (0.025, 0.975))

    out: dict = {"objects": int(n.sum()), "rooms_with_one": int((n > 0).sum()), "rules": {}}
    for rule in RULES:
        gap = area[rule] - area[BASE]
        out["rules"][rule] = {
            "recovered_at_20_percent": round(float(c[rule][:, :, 20].mean(0).sum() / n.sum()), 3),
            "mean_recovered": round(float(area[rule].mean(0).sum() / n.sum()), 3),
            "minus_least_seen": round(float(gap.mean(0).sum() / n.sum()), 3),
            "interval": interval(gap.mean(0)).round(3).tolist(),
            "splits_above_zero": sum(bool(interval(g)[0] > 0) for g in gap),
        }
    return out


def budgets(rooms: list[Replay], values: list[dict]) -> dict:
    """Skip places until the rule itself expects ``budget`` missed objects in them."""
    draws = np.random.default_rng(SEED).integers(0, len(rooms), (BOOT, len(rooms)))
    out: dict = {}
    for budget in BUDGETS:
        for rule in ("independent_looks", "dependent_looks", "learned_coverage", "soft_evidence",
                     "exposure_times_score"):  # fmt: skip
            lost, skipped = [], []
            for r, v in zip(rooms, values, strict=True):
                gone = (r.present * ~r.noticed).sum(1)
                order = np.argsort(v[rule], kind="stable")
                k = int((np.cumsum(v[rule][order]) <= budget).sum())
                lost.append(gone[order[:k]].sum())
                skipped.append(k / len(gone))
            x = np.array(lost, float)
            out.setdefault(str(budget), {})[rule] = {
                "places_skipped": round(float(np.mean(skipped)), 3),
                "lost_per_room": round(float(x.mean()), 3),
                "interval": np.quantile(x[draws].mean(1), (0.025, 0.975)).round(3).tolist(),
            }
    return out


def crossfit(rooms: list[Replay], det: str, split: int) -> list[dict]:
    fold = np.random.default_rng(SEED + split).permutation(len(rooms)) % FOLDS
    out: list[dict] = [{} for _ in rooms]
    for k in range(FOLDS):
        model = fit([r for r, f in zip(rooms, fold, strict=True) if f != k], det)
        for i in np.nonzero(fold == k)[0]:
            out[i] = orders(rooms[i], det, model)
    return out


def held_out_budget(det: str, yes: float) -> dict:
    """The miss models were fitted on the development rooms, so only the other rooms count here."""
    model = fit([Replay.load(v, det, yes) for v in rooms_of(*PARTS[:2])], det)
    rooms = [Replay.load(v, det, yes) for v in rooms_of(*PARTS[2:])]
    return {"rooms": len(rooms)} | budgets(rooms, [orders(r, det, model) for r in rooms])


def page(res: dict) -> str:
    out = [
        "# Where should a robot look again? Exploratory tables",
        "",
        "Written by `python -m benchmarks.recheck.evaluate` from `recheck.json`. Real room scans",
        "(ARKitScenes, recorded by hand, not by a robot); all rooms were used before, nothing here",
        "was registered. Intervals are 95 %, from resampling rooms.",
        "",
        "Mean recovered: share of the missed objects found again, averaged over every number of",
        f"places checked from none to all. Learned rules: mean of {SPLITS} random splits into",
        f"{FOLDS} folds.",
    ]
    for key, title in (
        ("second_look", "All missed objects that the second half of the recording reports"),
        ("second_look_in_view", f"Only objects that were in view in at least {IN_VIEW} frames"),
    ):
        count = [f"{d}: {res[d][key]['objects']} objects" for d in DETECTORS]
        out += ["", f"## {title}", ""]
        out += ["| What the memory stores | " + " | | ".join(count) + " | |"]
        out += ["|---|" + "---:|---|" * len(DETECTORS)]
        sub = ["mean recovered | minus least seen"] * len(DETECTORS)
        out += ["| | " + " | ".join(sub) + " |"]
        for rule, name in RULES.items():
            row = [name]
            for d in DETECTORS:
                x = res[d][key]["rules"][rule]
                lo, hi = x["interval"]
                row += [
                    f"{x['mean_recovered']:.3f}",
                    "" if rule == BASE else f"{x['minus_least_seen']:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                ]
            out.append("| " + " | ".join(row) + " |")
    out += [
        "",
        "## A budget of objects that may be missed",
        "",
        "Each rule skips places until its own numbers add up to the budget. Lost: annotated",
        "objects in skipped places that the detector never reported.",
        f"{res['dfine']['budget']['rooms']} rooms.",
        "",
        "| Budget per room | Rule | "
        + " | ".join(f"{d}: skipped | lost" for d in DETECTORS)
        + " |",
        "|---|---|" + "---:|---|" * len(DETECTORS),
    ]
    for b in map(str, BUDGETS):
        for rule in res["dfine"]["budget"][b]:
            row = [b, RULES[rule]]
            for d in DETECTORS:
                x = res[d]["budget"][b][rule]
                lo, hi = x["interval"]
                row += [
                    f"{100 * x['places_skipped']:.0f} %",
                    f"{x['lost_per_room']:.3f} [{lo:.3f}, {hi:.3f}]",
                ]
            out.append("| " + " | ".join(row) + " |")
    return "\n".join(out) + "\n"


def detector(args: tuple[str, float]) -> dict:
    det, yes = args
    rooms = [Replay.load(v, det, yes, half=True) for v in rooms_of(*PARTS)]
    splits = [crossfit(rooms, det, i) for i in range(SPLITS)]
    return {
        "rooms": len(rooms),
        "places_per_room": round(float(np.mean([r.can_check.sum() for r in rooms])), 1),
        "objects_missed_in_first_half": sum(r.missed for r in rooms),
        "second_look": second_look(rooms, splits, in_view=False),
        "second_look_in_view": second_look(rooms, splits, in_view=True),
        "budget": held_out_budget(det, yes),
    }


def main() -> None:
    yes = json.loads(SIZES.read_text())["yes_score"]
    res: dict = {
        "status": "exploratory; all rooms were used before",
        "min_seen_later": MIN_LATER,
        "splits": SPLITS,
    }
    with ProcessPoolExecutor(2) as pool:
        res |= dict(
            zip(DETECTORS, pool.map(detector, [(d, yes[d]) for d in DETECTORS]), strict=True)
        )
    (RESULTS / "recheck.json").write_text(json.dumps(res, indent=1) + "\n")
    (RESULTS / "recheck.md").write_text(page(res), encoding="utf-8")
    print(page(res))


if __name__ == "__main__":
    main()
