"""Rules that read the detector's own scores, and the strongest rules that do not.

A *system* is a choice of which detector sees which frames. All three cost the same: one detector
pass per stored frame.

* ``dfine`` and ``owlvit``: one detector on every frame;
* ``split``: D-FINE on the even frames, OWL-ViT on the odd ones.

Within a system, a detection at or above the detector's threshold in or next to the region rules out
a No. Below that, a rule turns the evidence into one number:

* ``class_only``: how often an unnoticed object of this class is there at all.
* ``learned_coverage``: that, plus how well and how often the region was seen. The strongest rule
  that uses only where the camera looked.
* ``coverage_veto``: learned coverage, but never No when the detector gave the class even a weak
  score there. This is what lowering the detection threshold does.
* ``score_times_opportunity``: the evidence term of ECROM (arXiv 2610.00330): a likelihood ratio of
  the highest localised score, discounted by the fraction of the region that was observed.
* ``score_opportunity_and_class`` (evaluate.py): that plus ``class_only``, both log-odds.
* ``score_and_class``: the highest score and the class, without coverage.
* ``soft_evidence``: learned coverage and the highest scores in one model.
"""

from __future__ import annotations

import numpy as np

from benchmarks.absence.classes import CLASSES, KEEP_SCORE
from benchmarks.absence.rules import MIN_SEEN, Feat, config

SYSTEMS = {
    "dfine": (("dfine", "all"),),
    "owlvit": (("owlvit", "all"),),
    "split": (("dfine", "even"), ("owlvit", "odd")),
}
COVERAGE = ("side", "seen", "looks", "best_look", "free", "seen_x_looks")
NEVER = -1e6  # evidence of a query that may not be answered No
PENALTY, CLASS_PENALTY = 1.0, 3.0
VETO_GRID = {"dfine": [0.1, 0.15, 0.2, 0.25, 0.3], "owlvit": [0.03, 0.05, 0.075, 0.1, 0.15]}
SCORE_BINS = {
    "dfine": np.array([0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.75]),
    "owlvit": np.array([0.03, 0.04, 0.05, 0.065, 0.08, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4]),
}


def noticed(r: Feat, system: str) -> np.ndarray:
    """A confident detection in the region or within the class's reach of it."""
    thr = config()["yes_score"]
    return np.any([r.col[f"by_{d}_{part}"] >= thr[d] for d, part in SYSTEMS[system]], axis=0)


def partly_seen(r: Feat) -> np.ndarray:
    return r.col["seen"] >= MIN_SEEN


def table(r: Feat, system: str) -> dict[str, np.ndarray]:
    c = r.col
    looks = np.log1p(c["looks"])
    out = {
        "side": (c["side"] == 2).astype(float),
        "seen": c["seen"],
        "looks": looks,
        "best_look": c["best_look"],
        "free": c["free"],
        "seen_x_looks": c["seen"] * looks,
    }
    for d, part in SYSTEMS[system]:
        top = c[f"in_{d}_{part}"]
        out[f"score_{d}"] = np.log(np.maximum(top, KEEP_SCORE[d] / 2) / KEEP_SCORE[d])
        out[f"any_{d}"] = (top > 0).astype(float)
    return out


def names(rule: str, system: str) -> tuple[str, ...]:
    if rule == "class_only":
        return ("side",)
    if rule == "learned_coverage":
        return COVERAGE
    base = ("side",) if rule == "score_and_class" else COVERAGE
    return base + tuple(f"{k}_{d}" for d, _ in SYSTEMS[system] for k in ("score", "any"))


def room_weights(present: np.ndarray, room: np.ndarray) -> np.ndarray:
    """Present and empty queries weigh the same in total, and so does every room within each."""
    w = np.zeros(len(present))
    for state in (True, False):
        mine = present == state
        for k in np.unique(room[mine]):
            m = mine & (room == k)
            w[m] = 1 / m.sum()
        w[mine] *= 300 / w[mine].sum()
    return w


def fit_logistic(x: np.ndarray, cls: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    mean, sd = x.mean(0), x.std(0) + 1e-9
    a = np.column_stack([np.ones(len(y)), (x - mean) / sd, np.eye(len(CLASSES))[cls]])
    pen = np.r_[1e-3, np.full(x.shape[1], PENALTY), np.full(len(CLASSES), CLASS_PENALTY)]
    b = np.zeros(a.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(a @ b, -30, 30)))
        g = a.T @ (w * (y - p)) - pen * b
        b += np.linalg.solve((a * (w * p * (1 - p))[:, None]).T @ a + np.diag(pen), g)
    k = x.shape[1]
    return {
        "mean": mean.tolist(), "sd": sd.tolist(), "bias": float(b[0]),
        "weights": b[1 : k + 1].tolist(), "class_offset": b[k + 1 :].tolist(),
    }  # fmt: skip


def apply(m: dict, x: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """Evidence for absence: minus the log-odds that an unnoticed object is there."""
    z = (x - np.array(m["mean"])) / np.array(m["sd"])
    return -(m["bias"] + z @ np.array(m["weights"]) + np.array(m["class_offset"])[cls])


def rising(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool adjacent violators: the closest non-decreasing sequence."""
    blocks: list[list[float]] = []
    for x, n in zip(v, w, strict=True):
        blocks.append([x, n, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            b, a = blocks.pop(), blocks.pop()
            n2 = a[1] + b[1]
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / n2, n2, a[2] + b[2]])
    return np.concatenate([np.full(int(k), x) for x, _, k in blocks])


def fit_ratio(top: np.ndarray, present: np.ndarray, seen: np.ndarray, det: str) -> list[float]:
    """log likelihood ratio per score bin, from regions that were mostly seen."""
    b = np.searchsorted(SCORE_BINS[det], top, side="right")
    n = len(SCORE_BINS[det]) + 1
    use = seen >= 0.5
    one = np.bincount(b[use & present], minlength=n) + 1.0
    zero = np.bincount(b[use & ~present], minlength=n) + 1.0
    log_ratio = np.log(one / one.sum()) - np.log(zero / zero.sum())
    return np.clip(rising(log_ratio, one + zero), -6, 6).tolist()


def fit_rules(rooms: list[Feat], system: str, rules: tuple[str, ...]) -> dict:
    """Logistic rules learn from regions where nothing was noticed; the ratio from all seen ones."""
    seen = [partly_seen(r) for r in rooms]
    ok = [s & ~noticed(r, system) for r, s in zip(rooms, seen, strict=True)]
    tables = [table(r, system) for r in rooms]

    def cat(parts: list[np.ndarray], keep: list[np.ndarray]) -> np.ndarray:
        return np.concatenate([p[m] for p, m in zip(parts, keep, strict=True)])

    present = [r.col["present"] > 0 for r in rooms]
    y, cls = cat(present, ok), cat([r.cls for r in rooms], ok)
    room = np.concatenate([np.full(m.sum(), i) for i, m in enumerate(ok)])
    w = room_weights(y, room)
    out: dict = {}
    for rule in rules:
        if rule == "score_times_opportunity":
            out[rule] = {
                d: fit_ratio(
                    cat([r.col[f"in_{d}_{part}"] for r in rooms], seen),
                    cat(present, seen),
                    cat([r.col["seen"] for r in rooms], seen),
                    d,
                )
                for d, part in SYSTEMS[system]
            }
        else:
            use = names(rule, system)
            x = cat([np.column_stack([t[n] for n in use]) for t in tables], ok)
            out[rule] = fit_logistic(x, cls, y.astype(float), w)
    return out


def rule_scores(r: Feat, system: str, model: dict) -> dict[str, np.ndarray]:
    t = table(r, system)
    out = {}
    for rule, m in model.items():
        if rule == "score_times_opportunity":
            s = np.zeros(len(r.cls))
            for d, part in SYSTEMS[system]:
                b = np.searchsorted(SCORE_BINS[d], r.col[f"in_{d}_{part}"], side="right")
                c = r.col["seen"]
                s -= np.log(1 - c + c * np.exp(np.array(m[d])[b]))
            out[rule] = s
        else:
            out[rule] = apply(m, np.column_stack([t[n] for n in names(rule, system)]), r.cls)
    return out


def with_veto(s: np.ndarray, r: Feat, system: str, limit: dict[str, float]) -> np.ndarray:
    weak = np.any([r.col[f"in_{d}_{p}"] >= limit[d] for d, p in SYSTEMS[system]], axis=0)
    return np.where(weak, NEVER, s)
