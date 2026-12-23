# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""An example for ``bench.py``: much seen, a low best score and a rare class speak for absence."""

from __future__ import annotations

import numpy as np


def fit(q: dict) -> dict:
    """How often each class is there although the detector did not report it."""
    hidden = ~q["reported"]
    n = q["class_id"].max() + 1
    there = np.bincount(q["class_id"][hidden & q["present"]], minlength=n) + 1.0
    asked = np.bincount(q["class_id"][hidden], minlength=n) + 20.0
    return {"rate": there / asked}


def evidence(q: dict, fitted: dict) -> np.ndarray:
    rate = fitted["rate"][np.minimum(q["class_id"], len(fitted["rate"]) - 1)]
    return 2 * q["seen"] - 3 * q["score"] - np.log(rate)
