"""How often does a detector miss an object it had in view, over many looks?

Two models of the same detector, fitted on annotated objects in development rooms:

* independent: every frame is a fresh chance, so the misses multiply;
* dependent: each object has its own hidden difficulty, and each *look* (a run of frames from nearly
  the same viewpoint) has its own too. Repeating a look adds little; ten looks at an object the
  detector does not recognise add little as well.

The dependent model is a logistic regression with two nested random effects. The integrals are
Gauss-Hermite sums, the fit is Adam on the marginal likelihood.
"""

from __future__ import annotations

import numpy as np

NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(9)
WEIGHTS = WEIGHTS / WEIGHTS.sum()
TURN_DEG, MOVE_M = 15.0, 0.25  # a new look starts after this much camera motion


def looks(axis: np.ndarray, org: np.ndarray) -> np.ndarray:
    """Look number of every frame: a new one starts when the camera has turned or moved enough."""
    out, k, ref = np.zeros(len(axis), int), 0, 0
    for i in range(1, len(axis)):
        turn = np.degrees(np.arccos(np.clip(axis[i] @ axis[ref], -1, 1)))
        if turn > TURN_DEG or np.linalg.norm(org[i] - org[ref]) > MOVE_M:
            k, ref = k + 1, i
        out[i] = k
    return out


def covariates(v: np.ndarray) -> np.ndarray:
    """(..., [hit, clear, on, past, area, dist]) to (..., 5) regressors."""
    hit, clear, area, dist = v[..., 0], v[..., 1], v[..., 4], v[..., 5]
    area = np.where(np.isfinite(area), area, np.maximum(hit, 1))
    return np.stack(
        [
            np.ones_like(hit),
            np.log2(np.maximum(clear, 1)) / 4 - 1.5,  # unblocked size in the image
            clear / np.maximum(hit, 1) - 1,  # share not blocked
            np.minimum(hit / np.maximum(area, 1), 1) - 1,  # share inside the image
            np.log2(np.maximum(dist, 0.3)) - 1,  # distance, 2 m = 0
        ],
        -1,
    )


def _sig(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def fit(x, cls, obj, look, y, n_cls: int, dependent: bool, steps: int = 250) -> dict:
    """Fit on object-frames in view, sorted by object and then by look."""
    new_obj = np.r_[True, np.diff(obj) != 0]
    new_look = new_obj | np.r_[True, np.diff(look) != 0]
    obj, look = np.cumsum(new_obj) - 1, np.cumsum(new_look) - 1
    look_at = np.nonzero(new_look)[0]
    first = obj[look_at]
    obj_at = np.nonzero(np.r_[True, np.diff(first) != 0])[0]
    k = x.shape[1]
    theta = np.concatenate([np.zeros(k + n_cls), [0.0, 0.0] if dependent else [-9.0, -9.0]])
    m, s = np.zeros_like(theta), np.zeros_like(theta)
    for step in range(1, steps + 1):
        beta, gam, (lo, lv) = theta[:k], theta[k : k + n_cls], theta[-2:]
        so, sv = np.exp(lo), np.exp(lv)
        eta = (x @ beta + gam[cls])[:, None, None] + so * NODES[:, None] + sv * NODES[None]
        p = _sig(eta)  # frames x object node x look node
        ll = np.log(np.where(y[:, None, None], p, 1 - p) + 1e-12)
        a = np.add.reduceat(ll, look_at, axis=0)
        top = a.max(2, keepdims=True)
        w_look = np.exp(a - top) * WEIGHTS
        like = w_look.sum(2, keepdims=True)
        w_look /= like
        b = np.add.reduceat((np.log(like) + top)[..., 0], obj_at, axis=0)
        w_obj = np.exp(b - b.max(1, keepdims=True)) * WEIGHTS
        w_obj /= w_obj.sum(1, keepdims=True)
        post = w_obj[obj][:, :, None] * w_look[look]  # responsibility of every node pair
        r = post * (y[:, None, None] - p)
        tot = r.sum((1, 2))
        g = np.concatenate(
            [
                x.T @ tot,
                np.bincount(cls, tot, n_cls) - gam,  # class offsets: ridge towards 0
                [
                    so * (r.sum(2) * NODES).sum() if dependent else 0.0,
                    sv * (r.sum(1) * NODES).sum() if dependent else 0.0,
                ],
            ]
        )
        m, s = 0.9 * m + 0.1 * g, 0.99 * s + 0.01 * g * g
        theta = theta + 0.08 * (m / (1 - 0.9**step)) / (np.sqrt(s / (1 - 0.99**step)) + 1e-8)
    return {
        "beta": theta[:k].tolist(),
        "class_offset": theta[k : k + n_cls].tolist(),
        "sd_object": float(np.exp(theta[-2])) if dependent else 0.0,
        "sd_look": float(np.exp(theta[-1])) if dependent else 0.0,
    }


def miss(model: dict, x: np.ndarray, cls: int, view: np.ndarray, look: np.ndarray) -> np.ndarray:
    """Chance that every frame in the window misses the object.

    ``x`` (..., frames, regressors), ``view`` (..., frames) true where the object was in view,
    ``look`` (frames) look numbers.
    """
    eta = x @ np.array(model["beta"]) + model["class_offset"][cls]
    if model["sd_object"] == 0:
        return np.exp((view * np.log(1 - _sig(eta) + 1e-12)).sum(-1))
    starts = np.r_[0, np.nonzero(np.diff(look))[0] + 1]
    total = np.zeros(eta.shape[:-1])
    for u, wu in zip(NODES, WEIGHTS, strict=True):
        per_look = 0.0
        for v, wv in zip(NODES, WEIGHTS, strict=True):
            p = _sig(eta + model["sd_object"] * u + model["sd_look"] * v)
            s = np.add.reduceat(view * np.log(1 - p + 1e-12), starts, axis=-1)
            per_look = per_look + wv * np.exp(s)
        total += wu * np.exp(np.log(per_look + 1e-300).sum(-1))
    return total
