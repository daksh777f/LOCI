"""The registered analysis. Fit on development rooms, choose thresholds on calibration rooms, score
once on test rooms.

    python -m benchmarks.absence.evaluate fresh     # fit on 12 rooms, score the 18 others
    python -m benchmarks.absence.evaluate develop   # all 30, each room scored by the other 29
    python -m benchmarks.absence.evaluate fit       # fit on all 30, write fitted.json
    python -m benchmarks.absence.evaluate rehearse  # run the whole analysis on development rooms
    python -m benchmarks.absence.evaluate test      # write benchmarks/results/absence.json, once
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.absence.calibration import THIN, confident, log_loss, object_windows, reliability
from benchmarks.absence.classes import CLASSES
from benchmarks.absence.freeze_rooms import OUT as ROOMS
from benchmarks.absence.guarantee import outcome, threshold
from benchmarks.absence.learned import (
    NEVER,
    SYSTEMS,
    fit_rules,
    noticed,
    partly_seen,
    rule_scores,
    with_veto,
)
from benchmarks.absence.remote import DATA
from benchmarks.absence.rules import (
    DETECTORS,
    MEASURES,
    Curves,
    Feat,
    curves,
    fit_all,
    measure,
    scores,
)

warnings.filterwarnings("ignore", message="Mean of empty slice")
HERE = Path(__file__).parent
FITTED = HERE / "fitted.json"
RESULT = HERE.parent / "results" / "absence.json"
OURS = "soft_evidence"
LEARNED = (
    "class_only",
    "learned_coverage",
    "score_times_opportunity",
    "score_and_class",
    "soft_evidence",
)
MAIN = (*LEARNED[1:], "score_opportunity_and_class")
VETO_AT = {"dfine": 0.2, "owlvit": 0.05}  # best at 5 % wrong No on the first 12 rooms
TARGET = 0.10
MIN_FRAMES = 20
BOOT = 5000
SPLITS = 1000
SEED = 20261223
KEEP = ("window", "side", "furnished", "seen", "cls")


def videos(part: str) -> list[str]:
    """Rooms of a part, in frozen order. A recording with too few frames gives way to a reserve."""
    frozen = json.loads(ROOMS.read_text())

    def enough(video: str) -> bool:
        with np.load(DATA / "rooms" / f"{video}.npz") as f:
            return len(f["t"]) >= MIN_FRAMES

    names = {k: [r["video"] for r in v] for k, v in frozen.items() if k != "seed"}
    if part not in ("calibration", "test"):
        return [v for v in names[part] if enough(v)]
    spare = iter(names["reserve"])
    out = {}
    for p in ("calibration", "test"):
        out[p] = [v if enough(v) else next(s for s in spare if enough(s)) for v in names[p]]
    return out[part]


def _fit(args: tuple[str, str, list[str]]) -> dict:
    kind, name, rooms = args
    feats = [Feat(v) for v in rooms]
    if kind == "placement":
        m = fit_all(feats, name)
        return {**m, "geometry": m["geometry"].round(5).tolist()}
    return fit_rules(feats, name, LEARNED)


def fit(rooms: list[str]) -> dict:
    jobs = [("placement", d, rooms) for d in DETECTORS] + [("system", s, rooms) for s in SYSTEMS]
    with ProcessPoolExecutor(3) as pool:
        got = list(pool.map(_fit, jobs))
    out: dict = {"placement": {}, "system": {}}
    for (kind, name, _), m in zip(jobs, got, strict=True):
        out[kind][name] = m
    return out


def room_scores(args: tuple[str, dict]) -> dict:
    video, model = args
    r = Feat(video)
    ok = partly_seen(r)
    present = r.col["present"] > 0
    out: dict = {k: np.asarray(r.col[k])[ok] for k in KEEP}
    out |= {"video": video, "present": present[ok], "s": {}, "noticed": {}, "objects": {}}
    out["not_seen"] = [int((present & ~ok).sum()), int((~present & ~ok).sum())]
    for system in SYSTEMS:
        yes = noticed(r, system)
        out["noticed"][system] = yes[ok]
        s = rule_scores(r, system, model["system"][system])
        # ECROM's term with what it leaves out: how often an object of this class goes unnoticed.
        s["score_opportunity_and_class"] = s["score_times_opportunity"] + s["class_only"]
        s["coverage_veto"] = with_veto(s["learned_coverage"], r, system, VETO_AT)
        if system in DETECTORS:
            m = dict(model["placement"][system])
            m["geometry"] = np.array(m["geometry"])
            s |= scores(r, m)
            out["objects"][system] = [object_windows(r, m, system, k) for k in THIN.values()]
        for rule, v in s.items():
            out["s"][f"{system}/{rule}"] = np.where(yes, NEVER, v)[ok]
    return out


def interval(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in np.nanquantile(x, [0.025, 0.975])]


def compare(rooms: list[dict]) -> dict:
    """Every rule on its own, and ours minus each rival on the same resampled rooms."""
    rng = np.random.default_rng(SEED)
    present = [r["present"] for r in rooms]
    c: dict[str, Curves] = {k: curves([r["s"][k] for r in rooms], present) for k in rooms[0]["s"]}
    draws = rng.integers(0, len(rooms), (BOOT, len(rooms)))
    boot = {k: np.array([measure(v, d) for d in draws]) for k, v in c.items()}
    own = {k: measure(v) for k, v in c.items()}

    def gain(pairs: list[tuple[str, str]]) -> dict:
        value = np.mean([own[a] - own[b] for a, b in pairs], 0)
        spread = np.mean([boot[a] - boot[b] for a, b in pairs], 0)
        return {
            m: {"value": round(float(value[i]), 4), "ci": interval(spread[:, i])}
            for i, m in enumerate(MEASURES)
        }

    rivals = [k.split("/")[1] for k in own if k.startswith("dfine/") and k != f"dfine/{OURS}"]
    return {
        "rules": {
            k: {
                m: {"value": round(float(own[k][i]), 4), "ci": interval(boot[k][:, i])}
                for i, m in enumerate(MEASURES)
            }
            for k in own
        },
        "ours_minus_rival_mean_of_detectors": {
            r: gain([(f"{d}/{OURS}", f"{d}/{r}") for d in DETECTORS]) for r in rivals
        },
        "ours_minus_rival": {
            f"{s}/{r}": gain([(f"{s}/{OURS}", f"{s}/{r}")])
            for s in SYSTEMS
            for r in rivals
            if f"{s}/{r}" in own
        },
        "split_minus_single_detector": {
            d: gain([(f"split/{OURS}", f"{d}/{OURS}")]) for d in DETECTORS
        },
    }


def _stack(rooms: list[dict], rule: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.concatenate([r["s"][rule] for r in rooms]),
        np.concatenate([r["present"] for r in rooms]),
        np.concatenate([np.full(len(r["present"]), i) for i, r in enumerate(rooms)]),
    )


def guarantee(cal: list[dict], test: list[dict]) -> dict:
    """The registered threshold, and the average over many redraws of calibration and test rooms."""
    rng = np.random.default_rng(SEED)
    both = cal + test
    orders = [rng.permutation(len(both)) for _ in range(SPLITS)]
    out = {}
    for k in test[0]["s"]:
        t = threshold(*_stack(cal, k), TARGET)
        c = curves([r["s"][k] for r in both], [r["present"] for r in both])
        has = ~np.isnan(c.wrong[:, 0])
        got = []
        for o in orders:
            a, b = o[: len(cal)], o[len(cal) :]
            n = has[a].sum()
            safe = (c.wrong[a][has[a]].sum(0) + 1) / (n + 1) <= TARGET
            at = (
                int(safe.argmax()) if safe.any() else -1
            )  # the last threshold is infinity: never No
            got.append([np.nanmean(c.wrong[b][:, at]), np.nanmean(c.useful[b][:, at])])
        out[k] = {
            "threshold": None if np.isinf(t) else round(t, 6),
            **{m: round(v, 4) for m, v in outcome(*_stack(test, k), t).items()},
            "redraws_wrong_no": round(float(np.mean([g[0] for g in got])), 4),
            "redraws_useful_no": round(float(np.mean([g[1] for g in got])), 4),
            "redraws_above_target": round(float(np.mean([g[0] > TARGET for g in got])), 4),
        }
    return out


def misses(rooms: list[dict], det: str) -> dict:
    """Predicted against observed misses of annotated objects that were in view."""
    rng = np.random.default_rng(SEED)
    out = {}
    for j, hz in enumerate(THIN):
        per_room = [r["objects"][det][j] for r in rooms if len(r["objects"][det][j])]
        t = np.concatenate(per_room)
        row: dict = {"object_windows": len(t), "missed": round(float(t[:, 5].mean()), 4)}
        draws = rng.integers(0, len(per_room), (BOOT, len(per_room)))
        for name, col in (("independent", 3), ("dependent", 4)):
            sums = np.array(
                [[(m := x[:, col] <= 0.05).sum(), x[m, col].sum(), x[m, 5].sum()] for x in per_room]
            )
            b = sums[draws].sum(1)
            row[name] = {
                "log_loss": round(log_loss(t[:, col], t[:, 5]), 4),
                "at_most_5_percent": confident(t[:, col], t[:, 5]),
                "observed_over_predicted_ci": interval(b[:, 2] / np.maximum(b[:, 1], 1e-9)),
                "bands": reliability(t[:, col], t[:, 5]),
            }
        out[f"{hz} Hz"] = row
    return out


def slices(rooms: list[dict], rules: list[str]) -> dict:
    """Useful No at 5 % and 10 % wrong No within parts of the queries."""
    present = [r["present"] for r in rooms]
    parts = {
        "window 5 s": [r["window"] == 5 for r in rooms],
        "window 15 s": [r["window"] == 15 for r in rooms],
        "whole recording": [r["window"] == 0 for r in rooms],
        "1 m regions": [r["side"] == 1 for r in rooms],
        "2 m regions": [r["side"] == 2 for r in rooms],
        "empty regions with furniture": [r["present"] | (r["furnished"] > 0) for r in rooms],
        "empty regions without furniture": [r["present"] | (r["furnished"] == 0) for r in rooms],
        "at least half seen": [r["seen"] >= 0.5 for r in rooms],
    }
    out: dict = {}
    for name, keep in parts.items():
        p = [a[m] for a, m in zip(present, keep, strict=True)]
        row: dict = {
            "present": int(sum(x.sum() for x in p)),
            "empty": int(sum((~x).sum() for x in p)),
        }
        for k in rules:
            c = curves([r["s"][k][m] for r, m in zip(rooms, keep, strict=True)], p)
            row[k] = [round(float(v), 4) for v in measure(c)[:2]]
        out[name] = row
    return out


def by_class(rooms: list[dict], rules: list[str], at: dict[str, float]) -> dict:
    """At the calibrated threshold: queries, wrong Nos and useful Nos of every class (pooled)."""
    cls = np.concatenate([r["cls"] for r in rooms])
    present = np.concatenate([r["present"] for r in rooms])
    out = {}
    for i, name in enumerate(CLASSES):
        m = cls == i
        if m.any():
            row: dict = {"present": int(present[m].sum()), "empty": int((~present[m]).sum())}
            for k in rules:
                no = np.concatenate([r["s"][k] for r in rooms])[m] >= at[k]
                row[k] = [int(no[present[m]].sum()), int(no[~present[m]].sum())]
            out[name] = row
    return out


def git_state() -> dict:
    def run(*a: str) -> str:
        return subprocess.run(
            ["git", *a], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "changed_files": run("status", "--porcelain", "--", "benchmarks/absence").splitlines(),
    }


def left_out(args: tuple[str, list[str]]) -> dict:
    """Score one room with models fitted on all the others."""
    video, rooms = args
    others = [v for v in rooms if v != video]
    model = {
        "placement": {d: _fit(("placement", d, others)) for d in DETECTORS},
        "system": {s: _fit(("system", s, others)) for s in SYSTEMS},
    }
    return room_scores((video, model))


def analyse(cal_videos: list[str], test_videos: list[str], model: dict | None) -> dict:
    """Without a model, every test room is scored by models fitted on the other test rooms."""
    with ProcessPoolExecutor(3) as pool:
        if model is None:
            got = list(pool.map(left_out, [(v, test_videos) for v in test_videos]))
        else:
            got = list(pool.map(room_scores, [(v, model) for v in cal_videos + test_videos]))
    cal, test = got[: len(cal_videos)], got[len(cal_videos) :]
    main_rules = [f"{s}/{r}" for s in SYSTEMS for r in MAIN]
    g = guarantee(cal, test) if cal else {}
    at = {k: v["threshold"] if v["threshold"] is not None else np.inf for k, v in g.items()}
    present = np.concatenate([r["present"] for r in test])
    return {
        "git": git_state(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "target": TARGET,
        "rooms": {"calibration": cal_videos, "test": test_videos},
        "test_queries": {
            "present, partly seen": int(present.sum()),
            "empty, partly seen": int((~present).sum()),
            "present, not seen": sum(r["not_seen"][0] for r in test),
            "empty, not seen": sum(r["not_seen"][1] for r in test),
            **{
                f"noticed by {s}": [
                    int(np.concatenate([r["noticed"][s] for r in test])[present].sum()),
                    int(np.concatenate([r["noticed"][s] for r in test])[~present].sum()),
                ]
                for s in SYSTEMS
            },
        },
        **compare(test),
        "guarantee": g,
        "misses": {d: misses(test, d) for d in DETECTORS},
        "slices": slices(test, main_rules),
        "classes": by_class(test, main_rules, at) if g else {},
    }


def show(res: dict) -> None:
    print({k: len(v) for k, v in res["rooms"].items()}, res["test_queries"])

    def line(name: str, r: dict) -> str:
        return f"{name:34s}" + "  ".join(
            f"{m} {r[m]['value']:+.3f} [{r[m]['ci'][0]:+.3f}, {r[m]['ci'][1]:+.3f}]"
            for m in MEASURES[:2]
        )

    for k, r in sorted(res["rules"].items(), key=lambda x: -x[1]["useful@5"]["value"]):
        g = res["guarantee"].get(k)
        tail = "" if not g else f"  kept {g['wrong_no']:.3f} {g['useful_no']:.3f}"
        tail += (
            "" if not g else f" redraws {g['redraws_wrong_no']:.3f} {g['redraws_useful_no']:.3f}"
        )
        print(line(k, r) + tail)
    for part in (
        "ours_minus_rival_mean_of_detectors",
        "ours_minus_rival",
        "split_minus_single_detector",
    ):
        print("--", part)
        for k, r in res[part].items():
            print(line(k, r))
    for det, m in res["misses"].items():
        for hz, row in m.items():
            for name in ("independent", "dependent"):
                c = row[name]["at_most_5_percent"]
                print(
                    f"{det} {hz} {name:11s} log loss {row[name]['log_loss']} n {c['n']}"
                    f" predicted {c['predicted']:.4f} observed {c['observed']:.4f}"
                    f" ratio {row[name]['observed_over_predicted_ci']}"
                )


def main() -> None:
    what = sys.argv[1]
    if what == "fresh":
        model = fit(videos("development"))
        res = analyse([], videos("development_extra"), model)
        (RESULT.parent / "absence_fresh_check.json").write_text(json.dumps(res, indent=1) + "\n")
        show(res)
    elif what == "develop":
        res = analyse([], videos("development") + videos("development_extra"), None)
        (RESULT.parent / "absence_development.json").write_text(json.dumps(res, indent=1) + "\n")
        show(res)
    elif what == "fit":
        FITTED.write_text(
            json.dumps(fit(videos("development") + videos("development_extra")), indent=1) + "\n"
        )
    elif what == "rehearse":
        # The models were fitted on these rooms, so the numbers mean nothing: this checks the code.
        dev = videos("development") + videos("development_extra")
        res = analyse(dev[:13], dev[13:], json.loads(FITTED.read_text()))
        (DATA / "rehearsal.json").write_text(json.dumps(res, indent=1))
        show(res)
    elif what == "test":
        if RESULT.exists():
            raise SystemExit(f"{RESULT} exists; the test rooms are scored once")
        if git_state()["changed_files"]:
            raise SystemExit("benchmarks/absence has uncommitted changes; commit them first")
        res = analyse(videos("calibration"), videos("test"), json.loads(FITTED.read_text()))
        RESULT.write_text(json.dumps(res, indent=1) + "\n")
        show(res)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
