"""Draw the figures of the absence study from its result files.

python -m benchmarks.absence.figure [result.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULT = Path(__file__).resolve().parents[1] / "results" / "absence.json"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE = "#257de0", "#f47230"
RIVALS = {
    "learned_coverage": "where the camera looked, no scores",
    "score_opportunity_and_class": "ECROM's evidence term + class",
    "score_and_class": "score + class, not where it looked",
    "coverage_veto": "a lower detection threshold",
    "class_only": "class alone",
    "score_times_opportunity": "ECROM's evidence term",
    "independent_looks": "every frame a new chance",
    "seen": "share of the place seen",
}


def text(x: float, y: float, s: str, size: int = 13, fill: str = INK, **kw: str) -> str:
    more = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in kw.items())
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}"{more}>{s}</text>'


def svg(w: int, h: int, label: str, body: list[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
            f'height="{h}" role="img" aria-label="{label}" '
            'font-family="system-ui, Segoe UI, Helvetica, Arial, sans-serif">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
            *body,
            "</svg>\n",
        ]
    )


def bar(x: float, y: float, w: float, h: float, fill: str) -> str:
    r = min(4, w / 2)
    return (
        f'<path d="M{x:.1f} {y:.1f}h{w - r:.1f}'
        f"a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}v{h - 2 * r:.1f}"
        f'a{r:.1f} {r:.1f} 0 0 1 -{r:.1f} {r:.1f}h-{w - r:.1f}z" fill="{fill}"/>'
    )


def misses(d: dict) -> str:
    rows = []
    for det, name in (("dfine", "D-FINE"), ("owlvit", "OWL-ViT")):
        c = d["misses"][det]["2.0 Hz"]["independent"]["at_most_5_percent"]
        rows.append((name, c["n"], 100 * c["predicted"], 100 * c["observed"]))
    top = max(r[3] for r in rows)
    x0, scale = 96, 440 / top
    n = len(d["rooms"]["test"])
    out = [
        text(20, 30, "Many looks do not make a miss impossible", 17, font_weight="600"),
        text(20, 50, "Objects in view that the detector should almost never miss (at most 5 % by "
             "the independent-frames model)", 12, MUTED),
        f'<rect x="{x0}" y="66" width="11" height="11" rx="2" fill="{BLUE}"/>',
        text(x0 + 17, 76, "missed, predicted", 12, MUTED),
        f'<rect x="{x0 + 140}" y="66" width="11" height="11" rx="2" fill="{ORANGE}"/>',
        text(x0 + 157, 76, "missed, observed", 12, MUTED),
    ]  # fmt: skip
    for i, (name, k, p, o) in enumerate(rows):
        y = 96 + i * 72
        out += [
            text(x0 - 12, y + 20, name, 13, text_anchor="end", font_weight="600"),
            text(x0 - 12, y + 37, f"{k:,} cases", 11, MUTED, text_anchor="end"),
            bar(x0, y, p * scale, 22, BLUE),
            text(x0 + p * scale + 7, y + 16, f"{p:.1f} %"),
            bar(x0, y + 24, o * scale, 22, ORANGE),
            text(x0 + o * scale + 7, y + 40, f"{o:.1f} %"),
        ]
    out.append(f'<line x1="{x0}" y1="90" x2="{x0}" y2="222" stroke="{MUTED}"/>')
    out.append(
        text(
            20,
            246,
            f"{n} recorded rooms (ARKitScenes, handheld scans), 2 frames per second.",
            11,
            MUTED,
        )
    )
    return svg(620, 258, "Predicted and observed misses of two detectors", out)


def gains(d: dict) -> str:
    g = d["ours_minus_rival_mean_of_detectors"]
    rows = [(k, v, g[k]["useful@5"]) for k, v in RIVALS.items()]
    lo = min(0, *(100 * r["ci"][0] for _, _, r in rows))
    hi = max(100 * r["ci"][1] for _, _, r in rows)
    x0, x1, y0, step = 262, 590, 84, 30
    at = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    end = y0 + step * len(rows)
    out = [
        text(20, 30, "Correct Nos gained over each other rule", 17, font_weight="600"),
        text(20, 50, "Percentage points more empty places answered No, at 5 % wrong Nos; mean of "
             "two detectors, 95 % interval", 12, MUTED),
    ]  # fmt: skip
    for v in range(int(lo // 10) * 10, int(hi) + 1, 10):
        if v < lo:
            continue
        ink = MUTED if v == 0 else GRID
        out += [
            f'<line x1="{at(v):.1f}" y1="{y0 - 14}" x2="{at(v):.1f}" y2="{end - 10}" '
            f'stroke="{ink}"/>',
            text(at(v), end + 8, f"{v:+d}" if v else "0", 11, MUTED, text_anchor="middle"),
        ]
    for i, (_, name, r) in enumerate(rows):
        y = y0 + i * step
        a, m, b = (at(100 * v) for v in (r["ci"][0], r["value"], r["ci"][1]))
        out += [
            text(x0 - 14, y + 4, name, 12.5, text_anchor="end"),
            f'<line x1="{a:.1f}" y1="{y}" x2="{b:.1f}" y2="{y}" stroke="{BLUE}" stroke-width="2" '
            'stroke-linecap="round"/>',
            f'<circle cx="{m:.1f}" cy="{y}" r="5" fill="{BLUE}" stroke="#ffffff" '
            'stroke-width="2"/>',
            text(x1 + 14, y + 4, f"{100 * r['value']:+.1f}", 12.5),
        ]
    return svg(660, end + 24, "Gain of the tested rule over each rival", out)


def seen(d: dict) -> str:
    rows = [k for k in d["dfine"] if k != "0.50 to 1.00"]
    top = max(d[s][k]["wrong_no"]["value"] for s in ("dfine", "owlvit") for k in rows)
    x0, scale = 136, 400 / top
    out = [
        text(20, 30, "How often an object that is there goes undetected", 17, font_weight="600"),
        text(
            20,
            50,
            "Places with the object where nothing was detected, by the share of the place seen",
            12,
            MUTED,
        ),
        f'<rect x="{x0}" y="66" width="11" height="11" rx="2" fill="{BLUE}"/>',
        text(x0 + 17, 76, "D-FINE", 12, MUTED),
        f'<rect x="{x0 + 90}" y="66" width="11" height="11" rx="2" fill="{ORANGE}"/>',
        text(x0 + 107, 76, "OWL-ViT", 12, MUTED),
    ]
    for i, k in enumerate(rows):
        y = 96 + i * 62
        lo, hi = (round(100 * float(v)) for v in k.split(" to "))
        out.append(text(x0 - 12, y + 28, f"{lo} to {hi} % seen", 13, text_anchor="end"))
        for j, (s, ink) in enumerate((("dfine", BLUE), ("owlvit", ORANGE))):
            v = d[s][k]["wrong_no"]["value"]
            out += [
                bar(x0, y + 24 * j, v * scale, 22, ink),
                text(x0 + v * scale + 7, y + 24 * j + 16, f"{100 * v:.1f} %"),
            ]
    end = 96 + 62 * len(rows)
    out.append(f'<line x1="{x0}" y1="90" x2="{x0}" y2="{end - 10}" stroke="{MUTED}"/>')
    note = "recorded rooms (ARKitScenes). Computed after the registered test (exploratory)."
    out.append(text(20, end + 14, f"{d['rooms']} {note}", 11, MUTED))
    return svg(620, end + 28, "Wrong No by share of the place seen", out)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULT
    d = json.loads(path.read_text())
    for name, draw in (("misses", misses), ("gains", gains)):
        path.with_name(f"{path.stem}_{name}.svg").write_text(draw(d), "utf-8", newline="\n")
    extra = path.with_name(f"{path.stem}_plain_no.json")
    if extra.exists():
        shown = seen(json.loads(extra.read_text()))
        extra.with_suffix(".svg").write_text(shown, "utf-8", newline="\n")


if __name__ == "__main__":
    main()
