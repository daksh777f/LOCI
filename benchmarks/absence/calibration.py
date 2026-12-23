"""Is "we looked k times and saw nothing" worth what the arithmetic says?

Real annotated objects only: for every object and window in which it was in view, the predicted
chance that the detector misses it throughout, against what happened. Repeated with frames thinned
to 1 Hz and 0.5 Hz: a sound prediction must not depend on the frame rate it was computed at.
"""

from __future__ import annotations

import numpy as np

from benchmarks.absence.miss_model import covariates, miss
from benchmarks.absence.rules import Feat, config

THIN = {2.0: 1, 1.0: 2, 0.5: 4}


def object_windows(r: Feat, model: dict, det: str, every: int = 1) -> np.ndarray:
    """Rows: window start, window length in frames, class, p independent, p dependent, missed."""
    cfg = config()
    size, thr = np.array(cfg["size"]), cfg["yes_score"][det]
    d = r.z[f"det_{det}"]
    d = d[(d[:, 2] >= thr) & (d[:, 0] % every == 0)]
    rows = []
    for i, c in enumerate(r.z["obj_class"]):
        v = r.z["obj"][i]
        x = covariates(v)
        m = d[d[:, 1] == c]
        near = np.linalg.norm(m[:, 3:5] - r.z["obj_center"][i, :2], axis=1)
        found = m[near <= max(size[c, 0] / 2, 0.5), 0].astype(int)
        for w in range(len(r.win)):
            f = np.arange(r.span(w).start, r.span(w).stop)
            f = f[f % every == 0]
            view = v[f, 1] >= 1
            if not view.any():
                continue
            p = [
                float(miss(model[k], x[f], c, view, r.look[f]))
                for k in ("independent", "dependent")
            ]
            rows.append([f[0], len(f), c, *p, not np.isin(f, found).any()])
    return np.array(rows, float).reshape(-1, 6)


BANDS = [0.0, 0.01, 0.05, 0.2, 0.5, 1.0 + 1e-9]


def reliability(p: np.ndarray, missed: np.ndarray) -> list[dict]:
    out = []
    for lo, hi in zip(BANDS, BANDS[1:], strict=False):
        m = (p >= lo) & (p < hi)
        out.append(
            {
                "band": [lo, min(hi, 1.0)],
                "n": int(m.sum()),
                "predicted": float(p[m].mean()) if m.any() else None,
                "observed": float(missed[m].mean()) if m.any() else None,
            }
        )
    return out


def confident(p: np.ndarray, missed: np.ndarray, limit: float = 0.05) -> dict:
    """Where the model says at most ``limit`` chance of a miss: how often was it missed?"""
    m = p <= limit
    return {
        "n": int(m.sum()),
        "share_of_all": float(m.mean()),
        "predicted": float(p[m].mean()) if m.any() else None,
        "observed": float(missed[m].mean()) if m.any() else None,
    }


def log_loss(p: np.ndarray, missed: np.ndarray) -> float:
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(np.where(missed > 0, np.log(q), np.log(1 - q))))
