# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""A robot among people who really moved these things.

The recordings are HD-EPIC (CC BY 4.0): nine people in their own kitchens, with
every object movement annotated by time, 3D place and fixture. The recording
runs on whatever the robot does, so the same episode can be replayed with one
memory changed and nothing else. The robot, its travel and its eyes are
simulated.

An episode is one whole kitchen: all its recorded sessions in order.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

CLOSED = ("cupboard", "drawer", "fridge", "freezer", "dishwasher", "oven", "microwave", "bin")


def object_class(name: str) -> str:
    """The class only: 'plate2' is a plate. The robot never learns the instance."""
    name = re.sub(r"\(.*?\)|\d+", " ", name.lower())
    return " ".join(name.split()) or "thing"


@dataclass(frozen=True)
class Move:
    start: float
    end: float
    source: str
    target: str


@dataclass
class Thing:
    cls: str
    first: str
    moves: list[Move]

    def place(self, t: float) -> str | None:
        """Where it lies at *t*; None while somebody holds it."""
        here = self.first
        for m in self.moves:
            if t < m.start:
                return here
            if t < m.end:
                return None
            here = m.target
        return here


@dataclass(frozen=True)
class Request:
    """Somebody will pick up a *cls* at *due*. The robot is told *lead* before."""

    cls: str
    asked: float
    due: float
    thing: int


@dataclass
class Session:
    name: str
    begins: float  # seconds since the first session of the kitchen
    length: float
    things: list[Thing]
    requests: list[Request] = field(default_factory=list)


@dataclass
class Kitchen:
    name: str
    fixtures: dict[str, tuple[float, float, float]]
    sessions: list[Session]


def is_closed(fixture: str) -> bool:
    return any(word in fixture for word in CLOSED)


def _known(fixture: object) -> bool:
    return isinstance(fixture, str) and fixture.lower() not in ("", "null", "none")


def load(folder: Path, kitchen: str, lead: float) -> tuple[Kitchen, dict[str, int]]:
    """Read one kitchen. Also returns how much of the annotation was unusable."""
    assoc = json.loads((folder / "assoc_info.json").read_text(encoding="utf-8"))
    masks = json.loads((folder / "mask_info.json").read_text(encoding="utf-8"))
    count: dict[str, int] = defaultdict(int)
    spots: dict[str, list[list[float]]] = defaultdict(list)
    sessions = []
    names = sorted(v for v in assoc if v.startswith(kitchen + "-"))
    origin = datetime.strptime(names[0][4:], "%Y%m%d-%H%M%S")
    for video in names:
        things, length = [], 0.0
        for item in assoc[video].values():
            moves: list[Move] = []
            for track in sorted(item["tracks"], key=lambda k: k["time_segment"][0]):
                start, end = track["time_segment"]
                length = max(length, end)
                count["tracks"] += 1
                marks = [masks[video][m] for m in track["masks"] if m in masks[video]]
                marks = [m for m in marks if _known(m.get("fixture")) and m.get("3d_location")]
                marks.sort(key=lambda m: m["frame_number"])
                if len(marks) < 2:
                    count["without two places"] += 1
                    continue
                for mark in marks:
                    spots[mark["fixture"]].append(mark["3d_location"])
                source, target = marks[0]["fixture"], marks[-1]["fixture"]
                if moves and moves[-1].target != source:
                    count["place jumped between moves"] += 1
                if moves and start < moves[-1].end:
                    count["overlapping"] += 1
                    continue
                moves.append(Move(start, end, source, target))
            if moves:
                things.append(Thing(object_class(item["name"]), moves[0].source, moves))
        begins = (datetime.strptime(video[4:], "%Y%m%d-%H%M%S") - origin).total_seconds()
        session = Session(video, begins, length, things)
        for index, thing in enumerate(things):
            rest_since = 0.0
            for m in thing.moves:
                asked = m.start - lead
                if asked >= rest_since:  # it lay still when the robot was asked
                    session.requests.append(Request(thing.cls, asked, m.start, index))
                rest_since = m.end
        session.requests.sort(key=lambda r: r.asked)
        sessions.append(session)
    place = {
        f: tuple(sorted(axis)[len(axis) // 2] for axis in zip(*points, strict=True))
        for f, points in spots.items()
    }
    return Kitchen(kitchen, place, sessions), dict(count)  # type: ignore[arg-type]
