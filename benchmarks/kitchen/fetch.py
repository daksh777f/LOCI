# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Fetch the HD-EPIC movement annotations (10 MB, CC BY 4.0) and check them.

python -m benchmarks.kitchen.fetch
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "hdepic"
SOURCE = (
    "https://raw.githubusercontent.com/hd-epic/hd-epic-annotations/"
    "9a47a428a90d83a2fd5d87356afe97bef5649989/scene-and-object-movements/"
)
SHA256 = {
    "assoc_info.json": "f5c6852ccf400dea945758abb168df5b789e4bb13d8387f68ec17c0b9b751204",
    "mask_info.json": "2ea7ce0dfa5aff5a144e29953d02c19d372fed3f8eb8ce871c09e6eed55e551f",
}


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, wanted in SHA256.items():
        path = DATA / name
        if not path.exists():
            urllib.request.urlretrieve(SOURCE + name, path)  # noqa: S310
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != wanted:
            raise SystemExit(f"{path} is not the file this study used ({got})")
        print(name, "ok")


if __name__ == "__main__":
    main()
