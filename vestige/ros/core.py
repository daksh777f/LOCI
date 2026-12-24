# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Turn detections, a depth picture and a camera pose into sightings and looks. No ROS here.

The hard part for a robot is not to store what it detected. It is to notice what it did *not*
detect although it had a clear view. For every known place this module checks three things: is the
place inside the picture, did the depth camera measure something there, and is nothing in front of
it? Only then does a missing detection count against the thing.

Consecutive frames repeat the same mistake (docs/ABSENCE_RESULTS.md), so a place gets at most one
look per ``look_every_s``, however fast the camera is.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vestige.local_client import LocalVestigeClient
from vestige.presence import Presence, Rates
from vestige.schema import WorldState

_DIM = 64
_DAY_MS = 86_400_000
_RADIUS = 1e-5  # places are exact here, because a detection snaps to the place it belongs to


def name_vector(name: str) -> list[float]:
    """A fixed random direction per name. It says "same name or not", nothing about meaning."""
    v = np.random.default_rng(zlib.crc32(name.encode())).normal(size=_DIM)
    return [float(x) for x in v / np.linalg.norm(v)]


@dataclass(frozen=True)
class Place:
    """Where a thing was last seen, in metres on the map, and the chance that it is still there."""

    name: str
    xyz: tuple[float, float, float]
    belief: float
    seen_ms: int


@dataclass
class _Spot:
    name: str
    xyz: np.ndarray
    seen_ms: int
    looked_ms: int


class ObjectMemory:
    """What is where, for one robot in one map.

    Args:
        lower, upper: Two corners of the mapped space in metres. Things outside are ignored.
        same_m: A detection this close to a known place of the same name is the same thing.
        look_every_s: A place gets at most one look in this time.
        rates: How often the detector misses things and how often things leave.
        log: A file that receives every sighting and look, and is read again at the start.
    """

    def __init__(
        self,
        lower: Sequence[float],
        upper: Sequence[float],
        *,
        same_m: float = 0.25,
        look_every_s: float = 10.0,
        rates: Rates = Rates(),  # noqa: B008
        log: Path | None = None,
    ) -> None:
        self.lower = np.asarray(lower, dtype=float)
        self.size = np.asarray(upper, dtype=float) - self.lower
        if self.lower.shape != (3,) or self.size.shape != (3,) or (self.size <= 0).any():
            raise ValueError("lower and upper need three numbers each, lower below upper")
        self.same_m, self.look_every_ms = same_m, round(look_every_s * 1000)
        self.spots: list[_Spot] = []
        self.memory = Presence(
            LocalVestigeClient(epoch_size_ms=_DAY_MS, vector_size=_DIM),
            LocalVestigeClient(epoch_size_ms=_DAY_MS, vector_size=_DIM),
            rates=rates,
            radius=_RADIUS,
        )
        self._log = None
        if log is not None:
            if log.exists():
                self._read(log)
            log.parent.mkdir(parents=True, exist_ok=True)
            torn = log.exists() and not log.read_bytes().endswith(b"\n")
            self._log = log.open("a", encoding="utf-8")
            if torn:
                self._log.write("\n")  # else the next line would be lost as well

    def see(
        self,
        t_ms: int,
        detections: Sequence[tuple[str, Sequence[float]]],
        depth: np.ndarray,
        camera: np.ndarray,
        pose: np.ndarray,
    ) -> None:
        """One camera frame.

        Args:
            t_ms: Time of the frame in milliseconds.
            detections: Name and position on the map, in metres, of everything detected. An empty
                list matters: it says that the detector ran and found nothing.
            depth: Metres per pixel, 0 where the camera has no reading.
            camera: The 3 x 3 camera matrix of the depth picture.
            pose: 4 x 4 transform from the camera to the map.
        """
        for spot in self.spots:
            due = t_ms - max(spot.looked_ms, spot.seen_ms) >= self.look_every_ms
            if due and clear_view(spot.xyz, depth, camera, pose):
                self._look(spot, t_ms)
        for name, position in detections:
            xyz = np.asarray(position, dtype=float)
            inside = (xyz >= self.lower) & (xyz <= self.lower + self.size)
            if not inside.all():
                continue
            near = [s for s in self.spots if s.name == name]
            near.sort(key=lambda s: float(np.linalg.norm(s.xyz - xyz)))
            if near and np.linalg.norm(near[0].xyz - xyz) <= self.same_m:
                # Seen again. One sighting per look is enough, and it also repairs a look of
                # the same pass in which one frame missed the thing.
                spot = near[0]
                if t_ms - spot.seen_ms >= self.look_every_ms or spot.looked_ms >= spot.seen_ms:
                    self._saw(spot, t_ms)
            else:
                spot = _Spot(name, xyz, t_ms, -1)
                self.spots.append(spot)
                self._saw(spot, t_ms)

    def where(self, name: str) -> list[Place]:
        """Every place where a thing of this name may still be, the most believed first."""
        return [
            Place(name, self._metres(b.state), b.belief, b.state.timestamp_ms)
            for b in self.memory.where(name_vector(name))
        ]

    def everything(self) -> list[Place]:
        """All things, sorted by name."""
        return [p for name in sorted({s.name for s in self.spots}) for p in self.where(name)]

    def close(self) -> None:
        if self._log:
            self._log.close()
            self._log = None

    def _unit(self, xyz: np.ndarray) -> tuple[float, float, float]:
        x, y, z = np.clip((xyz - self.lower) / self.size, 0.0, 1.0)
        return float(x), float(y), float(z)

    def _metres(self, s: WorldState) -> tuple[float, float, float]:
        x, y, z = np.array([s.x, s.y, s.z]) * self.size + self.lower
        return float(x), float(y), float(z)

    def _saw(self, spot: _Spot, t_ms: int) -> None:
        x, y, z = self._unit(spot.xyz)
        self.memory.saw(WorldState(x=x, y=y, z=z, timestamp_ms=t_ms, vector=name_vector(spot.name)))
        spot.seen_ms = t_ms
        self._write("saw", spot, t_ms)

    def _look(self, spot: _Spot, t_ms: int) -> None:
        self.memory.looked(*self._unit(spot.xyz), t_ms, _DIM)
        spot.looked_ms = t_ms
        self._write("looked", spot, t_ms)

    def _write(self, what: str, spot: _Spot, t_ms: int) -> None:
        if self._log:
            row = [what, spot.name, [float(v) for v in spot.xyz], t_ms]
            self._log.write(json.dumps(row) + "\n")
            self._log.flush()

    def _read(self, log: Path) -> None:
        known: dict[tuple, _Spot] = {}
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                what, name, xyz, t_ms = json.loads(line)
            except ValueError:  # the power went off in the middle of a line
                continue
            key = (name, *xyz)
            if key not in known:
                known[key] = _Spot(name, np.array(xyz), t_ms, -1)
                self.spots.append(known[key])
            (self._saw if what == "saw" else self._look)(known[key], t_ms)


def clear_view(
    xyz: np.ndarray,
    depth: np.ndarray,
    camera: np.ndarray,
    pose: np.ndarray,
    *,
    edge: int = 20,
    slack_m: float = 0.10,
) -> bool:
    """Did the camera see this place, with nothing in front of it?"""
    x, y, z = (np.linalg.inv(pose) @ np.append(xyz, 1.0))[:3]
    if z <= 0.2:
        return False
    u = round(float(camera[0, 0] * x / z + camera[0, 2]))
    v = round(float(camera[1, 1] * y / z + camera[1, 2]))
    height, width = depth.shape
    if not (edge <= u < width - edge and edge <= v < height - edge):
        return False
    patch = depth[v - 3 : v + 4, u - 3 : u + 4]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    return patch.size >= 5 and float(np.median(patch)) >= z - slack_m
