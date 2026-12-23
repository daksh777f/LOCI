"""A small reader for ROS 1 recordings (rosbag 2.0): only what this test needs, no ROS."""

from __future__ import annotations

import bz2
import mmap
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np


def _fields(b: bytes) -> dict[str, bytes]:
    out, i = {}, 0
    while i < len(b):
        n = struct.unpack_from("<I", b, i)[0]
        key, value = b[i + 4 : i + 4 + n].split(b"=", 1)
        out[key.decode()] = value
        i += 4 + n
    return out


def _records(b: Any, i: int = 0) -> Iterator[tuple[dict[str, bytes], Any]]:
    while i + 8 <= len(b):
        n = struct.unpack_from("<I", b, i)[0]
        m = struct.unpack_from("<I", b, i + 4 + n)[0]
        yield _fields(bytes(b[i + 4 : i + 4 + n])), b[i + 8 + n : i + 8 + n + m]
        i += 8 + n + m


def messages(path: Path) -> Iterator[tuple[str, bytes]]:
    """Every (topic, raw message), in the order of the file."""
    topic: dict[int, str] = {}
    with open(path, "rb") as f:
        b = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        if bytes(b[:13]) != b"#ROSBAG V2.0\n":
            raise ValueError(f"{path} is not a rosbag 2.0 file")
        for head, data in _records(b, 13):
            if head["op"] != b"\x05":  # only chunks hold messages
                continue
            if head["compression"] == b"lz4":
                import lz4.frame

                data = lz4.frame.decompress(bytes(data))
            elif head["compression"] == b"bz2":
                data = bz2.decompress(bytes(data))
            for h, d in _records(memoryview(data)):
                k = struct.unpack("<I", h["conn"])[0]
                if h["op"] == b"\x07":
                    topic[k] = h["topic"].decode()
                elif h["op"] == b"\x02":
                    yield topic[k], bytes(d)


def _text(r: bytes, i: int) -> tuple[str, int]:
    n = struct.unpack_from("<I", r, i)[0]
    return r[i + 4 : i + 4 + n].decode(), i + 4 + n


def _header(r: bytes, i: int = 0) -> tuple[float, str, int]:
    _, sec, nano = struct.unpack_from("<III", r, i)
    frame, i = _text(r, i + 12)
    return sec + nano * 1e-9, frame.strip("/"), i


def stamp(r: bytes) -> float:
    return _header(r)[0]


def image(r: bytes) -> tuple[str, np.ndarray]:
    """(camera frame, picture): RGB as uint8, depth in metres with 0 for "no reading"."""
    _, frame, i = _header(r)
    h, w = struct.unpack_from("<II", r, i)
    kind, i = _text(r, i + 8)
    _, step, n = struct.unpack_from("<BII", r, i)
    raw = r[i + 9 : i + 9 + n]
    if kind in ("rgb8", "bgr8"):
        pic = np.frombuffer(raw, np.uint8).reshape(h, step)[:, : 3 * w].reshape(h, w, 3)
        return frame, pic[..., ::-1] if kind == "bgr8" else pic
    if kind in ("16UC1", "mono16"):
        z = np.frombuffer(raw, "<u2").reshape(h, step // 2)[:, :w] / 1000
    elif kind == "32FC1":
        z = np.frombuffer(raw, "<f4").reshape(h, step // 4)[:, :w]
    else:
        raise ValueError(f"unknown picture format {kind}")
    return frame, np.nan_to_num(z).astype(np.float32)


def camera_matrix(r: bytes) -> np.ndarray:
    _, _, i = _header(r)
    _, i = _text(r, i + 8)
    n = struct.unpack_from("<I", r, i)[0]
    return np.array(struct.unpack_from("<9d", r, i + 4 + 8 * n)).reshape(3, 3)


def transforms(r: bytes) -> Iterator[tuple[float, str, str, tuple[float, ...]]]:
    """(time, parent, child, x y z qx qy qz qw) of a tf message."""
    n, i = struct.unpack_from("<I", r, 0)[0], 4
    for _ in range(n):
        t, parent, i = _header(r, i)
        child, i = _text(r, i)
        yield t, parent, child.strip("/"), struct.unpack_from("<7d", r, i)
        i += 56
