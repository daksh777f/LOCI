"""Write the tables of an absence result file as markdown.

python -m benchmarks.absence.report [result.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULT = Path(__file__).resolve().parents[1] / "results" / "absence.json"
DETECTORS = {"dfine": "D-FINE", "owlvit": "OWL-ViT"}
MAIN = (
    "soft_evidence",
    "learned_coverage",
    "score_opportunity_and_class",
    "score_and_class",
    "score_times_opportunity",
)


def pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def span(r: dict, signed: bool = False) -> str:
    f = (lambda v: f"{100 * v:+.1f}") if signed else (lambda v: f"{100 * v:.1f}")
    return f"{f(r['value'])} [{f(r['ci'][0])}, {f(r['ci'][1])}]"


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def verdict(r: dict) -> str:
    if r["ci"][0] > 0:
        return "mine better"
    return "rival better" if r["ci"][1] < 0 else "no difference shown"


def report(d: dict) -> str:
    q, rooms = d["test_queries"], {k: len(v) for k, v in d["rooms"].items()}
    out = [
        "# Absence study: all tables",
        "Written by `python -m benchmarks.absence.report` from `absence.json` "
        f"(commit `{d['git']['commit'][:7]}`). "
        f"{rooms['calibration']} calibration rooms, {rooms['test']} test rooms. "
        f"{q['present, partly seen']:,} present and {q['empty, partly seen']:,} empty queries "
        f"at least 5 % seen; {q['present, not seen']:,} present and "
        f"{q['empty, not seen']:,} empty queries were hardly seen, where every rule answers "
        "Cannot say.",
        "Intervals are 95 %, from resampling rooms. All numbers are percentages; differences are "
        "in percentage points. Wrong No: share of the places with the object that get a No. "
        "Useful No: share of the places without it that get a No.",
        "## My rule (`soft_evidence`) minus each rival, mean of the two detectors",
    ]
    gain = d["ours_minus_rival_mean_of_detectors"]
    out.append(
        table(
            ["Rival", "Useful No at 5 % wrong No", "", "At 10 % wrong No", "", "Area under curve"],
            [
                [
                    f"`{k}`",
                    span(v["useful@5"], True),
                    verdict(v["useful@5"]),
                    span(v["useful@10"], True),
                    verdict(v["useful@10"]),
                    span(v["auc"], True),
                ]
                for k, v in gain.items()
            ],
        )  # fmt: skip
    )
    out.append("## The same, per detector: useful No at 5 % wrong No")
    each = d["ours_minus_rival"]
    rows = [
        [f"`{k}`"] + [span(each[f"{s}/{k}"]["useful@5"], True) for s in DETECTORS]
        for k in gain
        if all(f"{s}/{k}" in each for s in DETECTORS)
    ]
    out.append(table(["Rival", *DETECTORS.values()], rows))
    out.append("## Useful No of every rule")
    rules = list(dict.fromkeys(k.split("/")[1] for k in d["rules"]))
    for m, name in (
        ("useful@5", "At 5 % wrong No"),
        ("useful@10", "At 10 % wrong No"),
        ("auc", "Area under the curve"),
    ):
        rows = [
            [f"`{r}`"]
            + [
                span(d["rules"][f"{s}/{r}"][m]) if f"{s}/{r}" in d["rules"] else ""
                for s in ("dfine", "owlvit", "split")
            ]
            for r in sorted(rules, key=lambda r: -d["rules"][f"dfine/{r}"][m]["value"])
        ]
        out += [f"### {name}", table(["Rule", "D-FINE", "OWL-ViT", "Alternating"], rows)]
    out.append("## Predicted and observed misses of annotated objects in view")
    rows = []
    for det, label in DETECTORS.items():
        for hz, r in d["misses"][det].items():
            for how in ("independent", "dependent"):
                c, ci = r[how]["at_most_5_percent"], r[how]["observed_over_predicted_ci"]
                ratio = c["observed"] / c["predicted"] if c["n"] else float("nan")
                rows.append(
                    [label, hz, how, c["n"], pct(c["predicted"]), pct(c["observed"]),
                     f"{ratio:.1f} [{ci[0]:.1f}, {ci[1]:.1f}]", r[how]["log_loss"]]
                )  # fmt: skip
    head = ["Detector", "Frames", "Looks counted as", "Cases judged ≤ 5 %", "Predicted missed"]
    out.append(table([*head, "Observed missed", "Observed / predicted", "Log loss, all"], rows))
    out.append(f"## Threshold chosen on calibration rooms, target {pct(d['target'])} wrong No")
    rows = [
        [f"`{k}`", pct(g["wrong_no"]), pct(g["useful_no"]), pct(g["redraws_wrong_no"]),
         pct(g["redraws_useful_no"]), pct(g["redraws_above_target"])]
        for k, g in d["guarantee"].items()
        if k.split("/")[1] in (*MAIN, "coverage_veto", "independent_looks")
    ]  # fmt: skip
    head = ["Rule", "Wrong No", "Useful No", "Redraws: wrong No", "Redraws: useful No"]
    out.append(table([*head, "Redraws above target"], rows))
    out.append("## Parts of the queries: useful No at 5 % wrong No")
    for det, label in DETECTORS.items():
        rows = [
            [part, f"{r['present']:,}", f"{r['empty']:,}"]
            + [f"{100 * r[f'{det}/{k}'][0]:.1f}" for k in MAIN]
            for part, r in d["slices"].items()
        ]
        out += [
            f"### {label}",
            table(["Part", "Present", "Empty", *[f"`{k}`" for k in MAIN]], rows),
        ]
    out.append("## Classes at the calibrated threshold (`soft_evidence`)")
    rows = []
    for c, r in d["classes"].items():
        row = [c, r["present"], r["empty"]]
        for det in DETECTORS:
            wrong, useful = r[f"{det}/soft_evidence"]
            row += [
                f"{wrong} ({pct(wrong / max(r['present'], 1))})",
                pct(useful / max(r["empty"], 1)),
            ]
        rows.append(row)
    head = ["Class", "Present", "Empty", "D-FINE wrong No", "useful No", "OWL-ViT wrong No"]
    out.append(table([*head, "useful No"], rows))
    return "\n\n".join(out) + "\n"


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULT
    text = report(json.loads(path.read_text()))
    path.with_suffix(".md").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
