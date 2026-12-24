"""Read single files out of a remote zip with HTTP range requests, under a byte cap."""

from __future__ import annotations

import io
import json
import os
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(
    os.environ.get("ABSENCE_DATA") or Path(__file__).resolve().parents[1] / "data" / "absence"
)
LEDGER = DATA / "bytes.json"
CAP_BYTES = 8_000_000_000


def spend(n: int) -> int:
    """Add ``n`` bytes to the download ledger; stop the program at the cap."""
    DATA.mkdir(parents=True, exist_ok=True)
    used = (json.loads(LEDGER.read_text())["bytes"] if LEDGER.exists() else 0) + n
    LEDGER.write_text(json.dumps({"bytes": used}))
    if used > CAP_BYTES:
        raise SystemExit(f"download cap reached: {used / 1e9:.2f} GB")
    return used


def head(url: str) -> int | None:
    """Size of a remote file, or None if it does not exist."""
    try:
        req = urllib.request.Request(url, method="HEAD")  # noqa: S310 - https only, see urls()
        with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
            return int(r.headers["Content-Length"])
    except urllib.error.HTTPError:
        return None


class RemoteZip(io.RawIOBase):
    def __init__(self, url: str) -> None:
        self.url, self.pos, self.got = url, 0, 0
        size = head(url)
        if size is None:
            raise FileNotFoundError(url)
        self.size = size
        self.members = {i.filename: i for i in zipfile.ZipFile(self).infolist()}

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        n = min(self.size - self.pos, n if n >= 0 else self.size)
        out = self._range(self.pos, n) if n > 0 else b""
        self.pos += len(out)
        return out

    def _range(self, start: int, n: int) -> bytes:
        span = {"Range": f"bytes={start}-{start + n - 1}"}
        req = urllib.request.Request(self.url, headers=span)  # noqa: S310
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
                    if r.status != 206:
                        raise RuntimeError(f"no range support: {r.status}")
                    data = r.read()
                if len(data) == min(n, self.size - start):
                    self.got += len(data)
                    return data
            except OSError:
                pass
            time.sleep(1.5 * (attempt + 1))
        raise OSError(f"range request failed: {self.url}")

    def get(self, name: str) -> bytes:
        i = self.members[name]
        raw = self._range(i.header_offset, 30 + len(name) + 300 + i.compress_size)
        a, b = struct.unpack("<HH", raw[26:30])
        body = raw[30 + a + b : 30 + a + b + i.compress_size]
        out = zlib.decompress(body, -15) if i.compress_type == zipfile.ZIP_DEFLATED else body
        if zlib.crc32(out) != i.CRC:
            raise OSError(f"bad checksum: {name}")
        return out

    def get_many(self, names: list[str]) -> list[bytes]:
        with ThreadPoolExecutor(6) as pool:
            return list(pool.map(self.get, names))
