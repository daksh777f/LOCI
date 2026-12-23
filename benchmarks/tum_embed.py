# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Embed the TUM RGB-D Pioneer robot sequences with CLIP, without storing images.

Data: TUM RGB-D benchmark, Freiburg 2 Pioneer sequences (CC BY 4.0,
https://cvg.cit.tum.de/data/datasets/rgbd-dataset). Each archive is streamed
from the server straight into the image embedder: no archive and no image is
written to disk. For each sequence the script keeps only

* the RGB frame timestamps,
* the ground-truth position and orientation nearest to each frame (within 20 ms),
* the CLIP ViT-B/32 image embedding of each frame (512-dim, unit length),

in ``benchmarks/data/tum/<sequence>.npz``, plus the SHA-256 and size of the
archive it read. It also embeds the fixed text queries of
``docs/PREREGISTRATION.md`` into ``benchmarks/data/tum/text_queries.npz``.

usage: python benchmarks/tum_embed.py [--sequences pioneer_360 ...] [--max-frames N]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "tum"
CACHE = ROOT / "data" / "fastembed_cache"  # kept out of TEMP so models survive cleanup
BASE = "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_{}.tgz"
SEQUENCES = ("pioneer_360", "pioneer_slam", "pioneer_slam2", "pioneer_slam3")
IMAGE_MODEL = "Qdrant/clip-ViT-B-32-vision"
TEXT_MODEL = "Qdrant/clip-ViT-B-32-text"
MAX_GT_GAP_S = 0.02  # frames without a ground-truth pose this close are dropped
BATCH = 64

# Fixed in docs/PREREGISTRATION.md, section 3. Do not edit without a deviation-log entry.
TEXT_QUERIES = (
    "a chair",
    "a desk",
    "a door",
    "a person",
    "a computer monitor",
    "a cardboard box",
    "a window",
    "a plant",
    "a table",
    "a shelf",
    "a trash can",
    "a bag",
    "a whiteboard",
    "a corridor",
    "a wall",
    "a cable on the floor",
    "a robot",
    "a lamp",
    "stairs",
    "a poster",
)


class _HashingReader(io.RawIOBase):
    """File-like wrapper that hashes and counts every byte read through it."""

    def __init__(self, raw) -> None:
        self.raw = raw
        self.sha = hashlib.sha256()
        self.nbytes = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        data = self.raw.read(len(b))
        n = len(data)
        b[:n] = data
        self.sha.update(data)
        self.nbytes += n
        return n


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _parse_groundtruth(text: str) -> np.ndarray:
    rows = [
        [float(x) for x in line.split()]
        for line in text.splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return np.asarray(rows, dtype=np.float64)  # t tx ty tz qx qy qz qw


def embed_sequence(name: str, model, max_frames: int | None) -> dict:
    from PIL import Image

    url = BASE.format(name)
    req = urllib.request.Request(url, headers={"User-Agent": "tum-embed/1.0"})  # noqa: S310  # nosec B310 - fixed https URL
    stamps: list[float] = []
    vecs: list[np.ndarray] = []
    batch_imgs: list = []
    batch_ts: list[float] = []
    gt_text = None
    t0 = time.perf_counter()

    def flush() -> None:
        if batch_imgs:
            vecs.extend(model.embed(batch_imgs, batch_size=32))
            stamps.extend(batch_ts)
            batch_imgs.clear()
            batch_ts.clear()

    with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310  # nosec B310 - fixed https URL
        reader = _HashingReader(resp)
        buffered = io.BufferedReader(reader, buffer_size=1 << 20)
        with tarfile.open(fileobj=buffered, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                parts = member.name.split("/")
                if parts[-1] == "groundtruth.txt":
                    gt_text = tar.extractfile(member).read().decode("utf-8")
                elif len(parts) >= 2 and parts[-2] == "rgb" and parts[-1].endswith(".png"):
                    if max_frames is not None and len(stamps) + len(batch_ts) >= max_frames:
                        continue
                    data = tar.extractfile(member).read()
                    batch_imgs.append(Image.open(io.BytesIO(data)).convert("RGB"))
                    batch_ts.append(float(parts[-1][:-4]))
                    if len(batch_imgs) >= BATCH:
                        flush()
                        print(f"  {name}: {len(stamps)} frames embedded", flush=True)
            flush()
        # drain the rest so the hash covers the whole archive
        while buffered.read(1 << 20):
            pass

    if gt_text is None:
        raise RuntimeError(f"{name}: groundtruth.txt not found in archive")
    gt = _parse_groundtruth(gt_text)
    ts = np.asarray(stamps)
    emb = _unit(np.stack(vecs))
    order = np.argsort(ts)
    ts, emb = ts[order], emb[order]
    idx = np.clip(np.searchsorted(gt[:, 0], ts), 1, len(gt) - 1)
    nearest = np.where(np.abs(gt[idx - 1, 0] - ts) <= np.abs(gt[idx, 0] - ts), idx - 1, idx)
    keep = np.abs(gt[nearest, 0] - ts) <= MAX_GT_GAP_S
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{name}.npz",
        timestamp_s=ts[keep],
        xyz=gt[nearest[keep], 1:4].astype(np.float32),
        quat_xyzw=gt[nearest[keep], 4:8].astype(np.float32),
        embedding=emb[keep].astype(np.float32),
    )
    return {
        "sequence": name,
        "url": url,
        "archive_sha256": reader.sha.hexdigest(),
        "archive_bytes": reader.nbytes,
        "rgb_frames": int(len(ts)),
        "frames_with_pose": int(keep.sum()),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sequences", nargs="+", default=list(SEQUENCES), choices=SEQUENCES)
    ap.add_argument("--max-frames", type=int, default=None, help="smoke test only")
    args = ap.parse_args()

    from fastembed import ImageEmbedding, TextEmbedding

    CACHE.mkdir(parents=True, exist_ok=True)
    text_model = TextEmbedding(TEXT_MODEL, cache_dir=str(CACHE))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "text_queries.npz",
        phrases=np.asarray(TEXT_QUERIES),
        embedding=_unit(np.stack(list(text_model.embed(list(TEXT_QUERIES))))),
    )
    image_model = ImageEmbedding(IMAGE_MODEL, cache_dir=str(CACHE))

    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update(
        {
            "source": "TUM RGB-D benchmark, CC BY 4.0, https://cvg.cit.tum.de/data/datasets/rgbd-dataset",
            "image_model": IMAGE_MODEL,
            "text_model": TEXT_MODEL,
            "max_gt_gap_s": MAX_GT_GAP_S,
            "max_frames": args.max_frames,
        }
    )
    manifest.setdefault("sequences", {})
    for name in args.sequences:
        for attempt in range(3):
            try:
                print(f"{name}: streaming", flush=True)
                info = embed_sequence(name, image_model, args.max_frames)
                break
            except Exception as exc:  # network hiccup: retry the whole stream
                print(f"{name}: attempt {attempt + 1} failed: {exc}", flush=True)
                if attempt == 2:
                    raise
        manifest["sequences"][name] = info
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    sys.exit(main())
