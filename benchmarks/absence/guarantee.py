"""Choose the threshold on calibration rooms so that wrong Nos stay below a target in new rooms.

Conformal risk control (Angelopoulos et al., arXiv 2208.02814). The loss of a room is the share of
its present queries (partly seen) that were answered No. It lies in [0, 1] and can only fall as the
threshold rises, so with n exchangeable rooms the smallest threshold with

    (n * mean loss + 1) / (n + 1) <= target

keeps the expected loss of a new room at or below the target. Rooms without such a query carry no
loss and are left out, for calibration and for test alike.
"""

from __future__ import annotations

import numpy as np


def room_loss(s: np.ndarray, present: np.ndarray, room: np.ndarray, t: np.ndarray) -> np.ndarray:
    """rooms x thresholds: share of a room's present queries answered No."""
    out = []
    for k in np.unique(room[present]):
        mine = np.sort(s[(room == k) & present])
        out.append(1 - np.searchsorted(mine, t, side="left") / len(mine))
    return np.array(out).reshape(-1, len(t))


def threshold(s: np.ndarray, present: np.ndarray, room: np.ndarray, target: float) -> float:
    """Smallest safe threshold, or infinity (never say No) if no threshold is safe."""
    grid = np.unique(s)
    loss = room_loss(s, present, room, grid)
    n = len(loss)
    if not n:
        return float("inf")
    safe = (loss.sum(0) + 1) / (n + 1) <= target
    return float(grid[safe.argmax()]) if safe.any() else float("inf")


def outcome(s: np.ndarray, present: np.ndarray, room: np.ndarray, t: float) -> dict[str, float]:
    """Mean over rooms of wrong Nos (present queries) and useful Nos (empty queries)."""
    no = s >= t
    wrong = [no[(room == k) & present].mean() for k in np.unique(room[present])]
    useful = [no[(room == k) & ~present].mean() for k in np.unique(room[~present])]
    return {
        "wrong_no": float(np.mean(wrong)) if wrong else 0.0,
        "useful_no": float(np.mean(useful)) if useful else 0.0,
        "rooms": len(wrong),
    }
