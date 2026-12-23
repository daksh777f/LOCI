"""The page that asks a person about the pictures of the absence study."""

import json

import pytest

pytest.importorskip("PIL")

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
