# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The miss model of the absence study, fitted on found objects only.

An object that was never found leaves no record. A robot that fits its miss rate on the objects in
its memory therefore sees survivors only. ``found=True`` corrects for that: the likelihood
of every object is divided by the chance that it was found at all.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.optimize import minimize


def grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Evenly spaced nodes for a standard normal: long histories need a fine, even grid."""
    u = np.linspace(-4.5, 4.5, n)
    w = np.exp(-u * u / 2)
    return u, w / w.sum()


@njit(cache=True, fastmath=True)
def _kernel(ef, y, look_at, obj_at, odds, wu, wv, w, never):
    """Per object: log P(history), and the gradient of the weighted sum.

    ``never``: take the history "no hit at all" instead, and the gradient of -log(1 - P(history)).
    """
    n_f, n_l, n_o = len(ef), len(look_at), len(obj_at)
    nu, nv = odds.shape
    ll, tot, res = np.zeros(n_o), np.zeros(n_f), np.zeros((nu, nv))
    for o in range(n_o):
        l0, l1 = obj_at[o], obj_at[o + 1] if o + 1 < n_o else n_l
        a, b, c = np.ones((l1 - l0, nu, nv)), np.zeros((l1 - l0, nu)), np.zeros(nu)
        for i in range(l1 - l0):
            e = look_at[l0 + i + 1] if l0 + i + 1 < n_l else n_f
            for f in range(look_at[l0 + i], e):
                for u in range(nu):
                    for v in range(nv):
                        m = 1 / (1 + ef[f] * odds[u, v])
                        a[i, u, v] *= 1 - m if y[f] and not never else m
            for u in range(nu):
                for v in range(nv):
                    a[i, u, v] *= wv[v]
                    b[i, u] += a[i, u, v]
                b[i, u] = max(b[i, u], 1e-300)
                c[u] += np.log(b[i, u])
        top = c.max()
        d = np.exp(c - top) * wu
        total = d.sum()
        ll[o] = np.log(total) + top
        scale = w[o]
        if never:
            ll[o] = min(ll[o], -1e-9)
            scale /= np.exp(-ll[o]) - 1
        for i in range(l1 - l0):
            e = look_at[l0 + i + 1] if l0 + i + 1 < n_l else n_f
            for f in range(look_at[l0 + i], e):
                hit = 1.0 if y[f] and not never else 0.0
                for u in range(nu):
                    k = scale * d[u] / total / b[i, u]
                    for v in range(nv):
                        r = k * a[i, u, v] * (hit - 1 + 1 / (1 + ef[f] * odds[u, v]))
                        tot[f] += r
                        res[u, v] += r
    return ll, tot, res


class Data:
    """Object-frames sorted by object, then by look."""

    def __init__(self, x, cls, obj, look, y, n_cls: int, nodes: tuple[int, int] = (31, 13)) -> None:
        (self.u, self.wu), (self.v, self.wv) = grid(nodes[0]), grid(nodes[1])
        self.x, self.cls, self.y, self.n_cls = x, cls, y.astype(bool), n_cls
        new_obj = np.r_[True, np.diff(obj) != 0]
        new_look = new_obj | np.r_[True, np.diff(look) != 0]
        self.look_at = np.nonzero(new_look)[0]
        self.obj_at = np.nonzero(new_obj[self.look_at])[0]
        self.n = len(self.obj_at)

    def _call(self, theta: np.ndarray, w: np.ndarray, never: bool) -> tuple:
        k = self.x.shape[1]
        so, sv = np.exp(theta[-2:])
        ef = np.exp(self.x @ theta[:k] + theta[k : k + self.n_cls][self.cls])
        odds = np.exp(so * self.u[:, None] + sv * self.v[None])
        ll, tot, res = _kernel(
            ef, self.y, self.look_at, self.obj_at, odds, self.wu, self.wv, w, never
        )
        spread = [so * (res.sum(1) @ self.u), sv * (res.sum(0) @ self.v)]
        return ll, np.concatenate([self.x.T @ tot, np.bincount(self.cls, tot, self.n_cls), spread])

    def run(self, theta: np.ndarray, w: np.ndarray, found: bool) -> tuple[np.ndarray, np.ndarray]:
        """Log-likelihood per object and the gradient of its sum; ``found``: given it was found."""
        ll, g = self._call(theta, w, False)
        if found:
            l0, g0 = self._call(theta, w, True)
            ll, g = ll - np.log1p(-np.exp(l0)), g + g0
        return ll, g

    def never(self, theta: np.ndarray) -> np.ndarray:
        """Chance of never being found, per object."""
        return np.exp(self._call(theta, np.ones(self.n), True)[0])


def fit(
    d: Data,
    found: bool = False,
    dependent: bool = True,
    w: np.ndarray | None = None,
    start: np.ndarray | None = None,
    spread: float | None = None,
) -> tuple[np.ndarray, float]:
    """Penalised maximum likelihood, given that every object was found if ``found``.

    ``w`` weighs objects, ``spread`` fixes the object spread.
    """
    w = np.ones(d.n) if w is None else w
    k = d.x.shape[1]
    theta = np.zeros(k + d.n_cls + 2) if start is None else start.copy()
    free = np.ones(len(theta), bool)
    if not dependent:
        theta[-2:], free[-2:] = -9.0, False
    if spread is not None:
        theta[-2], free[-2] = np.log(spread), False
    full = theta.copy()

    def loss(v: np.ndarray) -> tuple[float, np.ndarray]:
        full[free] = v
        ll, g = d.run(full, w, found)
        gam = full[k : k + d.n_cls]  # class offsets: ridge towards 0, as in the study
        g[k : k + d.n_cls] -= gam
        return gam @ gam / 2 - w @ ll, -g[free]

    bounds = [(-12, 12)] * len(theta)
    bounds[-2] = bounds[-1] = (-9, 2.3)
    got = minimize(
        loss, theta[free], jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-9},
        bounds=[b for b, f in zip(bounds, free, strict=True) if f],
    )  # fmt: skip
    full[free] = got.x
    return full.copy(), -float(got.fun)


def share_never(p0: np.ndarray, w: np.ndarray) -> float:
    """Every found object stands for 1 / P(found) objects."""
    return float(1 - w.sum() / (w / np.maximum(1 - p0, 1e-6)).sum())
