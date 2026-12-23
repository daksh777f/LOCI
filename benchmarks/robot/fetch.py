"""Get one kitchen recording (about 2 GB) or the labels of all kitchen visits.

    python -m benchmarks.robot.fetch 3
    python -m benchmarks.robot.fetch labels

ObChange, Langer et al., TU Wien, CC BY 4.0: https://researchdata.tuwien.ac.at/records/y3ggy-hxp10
The server is slow (hours for one recording). Run the same command again to continue.
"""

from __future__ import annotations

import http.client
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.absence.remote import RemoteZip
from benchmarks.robot.extract import DATA

URL = "https://researchdata.tuwien.ac.at/api/records/y3ggy-hxp10/files/{}/content"
STEP = 1 << 20


def part(url: str, start: int, n: int) -> bytes:
    for _ in range(100):
        wait = 5
        try:
            ask = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + n - 1}"})  # noqa: S310
            with urllib.request.urlopen(ask, timeout=90) as f:  # noqa: S310
                data: bytes = f.read()
                if f.status == 206 and len(data) == n:
                    return data
        except urllib.error.HTTPError as e:  # 429: the server allows 90 requests per minute
            wait = int(e.headers.get("Retry-After") or 60) + 2
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(wait)
    raise SystemExit("the server does not answer; run the command again to continue")


def recording(scene: int) -> None:
    url, name = URL.format("Kitchen.zip"), f"scene{scene}.bag"
    info = RemoteZip(url).members[f"GH30_kitchen/{name}"]
    a, b = struct.unpack("<HH", part(url, info.header_offset, 30)[26:30])
    start = info.header_offset + 30 + a + b
    pieces = DATA / f"scene{scene}_parts"
    pieces.mkdir(parents=True, exist_ok=True)

    def get(k: int) -> Path:
        p, n = pieces / f"{k:05d}", min(STEP, info.compress_size - k * STEP)
        if not (p.exists() and p.stat().st_size == n):
            new = p.with_suffix(".tmp")
            new.write_bytes(part(url, start + k * STEP, n))
            new.replace(p)
        return p

    unpack, crc = zlib.decompressobj(-15), 0
    new = DATA / f"scene{scene}.tmp"
    with ThreadPoolExecutor(2) as pool:
        files = list(pool.map(get, range(-(-info.compress_size // STEP))))
    with open(new, "wb") as f:
        for p in files:
            data = unpack.decompress(p.read_bytes())
            crc = zlib.crc32(data, crc)
            f.write(data)
    if crc != info.CRC or new.stat().st_size != info.file_size:
        raise SystemExit("the file is damaged")
    new.replace(DATA / name)
    for p in files:
        p.unlink()
    pieces.rmdir()


def labels() -> None:
    z = RemoteZip(URL.format("ObChange.zip"))
    for name in z.members:
        w = name.split("/")
        if "Kitchen" not in w or not name.endswith(("ds002.anno", "table.txt")):
            continue
        at = w[w.index("Kitchen") + 1 :]
        out = DATA / at[0] / "labels" / (f"{at[2]}.anno" if at[1] == "planes" else at[1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(z.get(name))


if __name__ == "__main__":
    labels() if sys.argv[1] == "labels" else recording(int(sys.argv[1]))
