"""The page that asks a person about the pictures of the absence study."""

import json

import numpy as np
import pytest

pytest.importorskip("PIL")
pytest.importorskip("onnxruntime")

from benchmarks.absence import judge  # noqa: E402

SIZE = (640, 480)
SQUARE = [(100, 100, 200, 100), (200, 100, 200, 200), (200, 200, 100, 200), (100, 200, 100, 100)]


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        ([150, 150, 300, 300], True),  # overlaps a corner
        ([120, 120, 180, 180], True),  # lies inside the drawing
        ([201, 100, 300, 200], False),  # lies next to it
    ],
)
def test_a_drawn_object_meets_the_detection_only_where_they_overlap(box, expected):
    assert judge.meets(SQUARE, box, SIZE) is expected


def test_a_drawing_outside_the_picture_meets_nothing():
    outside = [(700, 100, 800, 200)]
    assert judge.meets(outside, [600, 0, 900, 480], SIZE) is False
    assert judge.meets([], [0, 0, 640, 480], SIZE) is False


def test_rays_find_an_object_whose_edges_are_outside_the_picture():
    chair = judge.CLASSES.index("chair")
    room = {
        "t": np.zeros(1),
        "R": np.eye(3)[None],
        "p": np.zeros((1, 3)),
        "K": np.array([[256, 192, 210, 210, 128, 96]], float),
        "depth_mm": np.full((1, 192, 256), 2000),
        "box_class": np.array([chair]),
        "box_center": np.array([[0.0, 0.0, 3.0]]),
        "box_size": np.array([[20.0, 20.0, 1.0]]),
        "box_axes": np.eye(3)[None],
    }
    place = {"frame": 0, "class": "chair", "box": [300, 200, 340, 280]}
    assert judge.rays_that_hit(place, room) == 1.0
    assert not any(judge.meets(o, place["box"], SIZE) for o in judge.outlines(place, room, 640))
    room["box_center"] = np.array([[0.0, 0.0, -3.0]])  # behind the camera
    assert judge.rays_that_hit(place, room) == 0.0


def test_a_note_keeps_the_verdict_and_bad_input_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "ANSWERS", tmp_path / "answers.json")
    judge.record({"id": "1", "verdict": "other", "seen": "other"})
    judge.record({"id": "1", "note": "a tap"})
    with pytest.raises(ValueError):
        judge.record({"id": "1", "verdict": "maybe"})
    with pytest.raises(ValueError):
        judge.record({"id": "practice5", "verdict": "other"})
    saved = json.loads((tmp_path / "answers.json").read_text("utf-8"))
    assert list(saved) == ["1"]
    assert (saved["1"]["verdict"], saved["1"]["note"]) == ("other", "a tap")
