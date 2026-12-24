# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The open memory test again with measured eyes, on the two design kitchens only. Exploratory.

    python -m benchmarks.memory_test.measured

The open memory test had to assume how often misses repeat. ``benchmarks.recheck.new_view`` measured
it for two real detectors. Here the simulated eyes miss and repeat as often as those detectors. No
rule was changed for this.
"""

import json
from concurrent.futures import ProcessPoolExecutor

from benchmarks.memory_test import study

DETECTORS = {"dfine": "like D-FINE", "owlvit": "like OWL-ViT"}


def eyes() -> dict[str, tuple[float, float, float]]:
    """Missed, called by a wrong name (still assumed), share of misses that repeat."""
    seen = json.loads((study.RESULTS / "new_view_others.json").read_text())
    return {
        name: (
            round(1 - seen[d]["found anyway"]["same view"]["value"], 3),
            study.CONFUSE,
            round(seen[d]["lasting"]["same view"]["value"], 3),
        )
        for d, name in DETECTORS.items()
    }


def job(task: tuple[str, str, str]) -> dict:
    study.EYES = eyes()
    return study.job(task)


def main() -> None:
    kinds = eyes()
    tasks = [(k, e, s) for s in study.SYSTEMS for e in kinds for k in study.DESIGN]
    with ProcessPoolExecutor(5) as pool:
        rows = dict(zip(tasks, pool.map(job, tasks), strict=True))
    out = {
        "kitchens": list(study.DESIGN),
        "note": "exploratory, two design kitchens; robot and eyes simulated, miss rates measured",
        "eyes": kinds,
        "table": {
            e: {s: {k: rows[k, e, s] for k in study.DESIGN} for s in study.SYSTEMS} for e in kinds
        },
    }
    path = study.RESULTS / "memory_test_measured.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for e, rates in kinds.items():
        print(e, rates)
        for s in study.SYSTEMS:
            x = [rows[k, e, s] for k in study.DESIGN]
            found = " ".join(f"{100 * y['found']:5.1f}" for y in x)
            errors = [y["squared error"] for y in x]  # None for the robot that knows every place
            error = " ".join("  -  " if v is None else f"{v:.3f}" for v in errors)
            print(f"  {s:26s} found {found} | error {error}")


if __name__ == "__main__":
    main()
