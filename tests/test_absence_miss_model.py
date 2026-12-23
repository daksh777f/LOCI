"""The miss model recovers known settings and behaves as the text says."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.absence.miss_model import fit, looks, miss


def _simulate(rng, n_obj, n_look, n_frame, sd_obj, sd_look):
    obj = np.repeat(np.arange(n_obj), n_look * n_frame)
    look = np.tile(np.repeat(np.arange(n_look), n_frame), n_obj)
    x = np.c_[np.ones(len(obj)), rng.normal(size=len(obj))]
    eta = x @ [0.3, 1.0] + sd_obj * rng.normal(size=n_obj)[obj]
    eta += sd_look * rng.normal(size=(n_obj, n_look))[obj, look]
    return x, obj, look, rng.random(len(obj)) < 1 / (1 + np.exp(-eta))


def test_fit_recovers_the_spread_between_objects_and_looks():
    x, obj, look, y = _simulate(np.random.default_rng(0), 300, 5, 4, 1.5, 0.8)
    m = fit(x, np.zeros(len(obj), int), obj, look, y, 1, dependent=True)
    assert abs(m["beta"][1] - 1.0) < 0.15
    assert abs(m["sd_object"] - 1.5) < 0.3
    assert abs(m["sd_look"] - 0.8) < 0.25


def test_independent_model_is_overconfident_when_objects_differ():
    rng = np.random.default_rng(1)
    x, obj, look, y = _simulate(rng, 400, 4, 4, 2.0, 0.5)
    c = np.zeros(len(obj), int)
    seen = np.array([not y[obj == i].any() for i in range(400)])
    guess = {}
    for dep in (False, True):
        m = fit(x, c, obj, look, y, 1, dependent=dep)
        view = np.ones(16)
        guess[dep] = np.mean([miss(m, x[obj == i], 0, view, look[:16]) for i in range(400)])
    assert guess[False] < 0.3 * seen.mean()
    assert abs(guess[True] - seen.mean()) < 0.05


def test_repeating_one_look_helps_less_than_new_looks():
    m = {"beta": [0.0], "class_offset": [0.0], "sd_object": 1.0, "sd_look": 1.0}
    x, view = np.ones((8, 1)), np.ones(8)
    same = miss(m, x, 0, view, np.zeros(8, int))
    new = miss(m, x, 0, view, np.arange(8))
    assert new < same


def test_frames_without_the_object_in_view_change_nothing():
    m = {"beta": [0.5], "class_offset": [0.0], "sd_object": 1.0, "sd_look": 0.5}
    assert miss(m, np.ones((6, 1)), 0, np.zeros(6), np.arange(6)) == pytest.approx(1.0)


def test_looks_split_on_turn_and_on_motion():
    a = np.radians([0, 5, 20, 21, 21, 21])
    axis = np.c_[np.cos(a), np.sin(a), np.zeros(6)]
    org = np.zeros((6, 3))
    org[5, 0] = 0.4
    assert looks(axis, org).tolist() == [0, 0, 1, 1, 1, 2]
