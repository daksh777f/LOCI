"""Fetch one room at a time, run both detectors, keep poses, depth, boxes and detections only.

    python -m benchmarks.absence.process_rooms development [first] [last]

Detector A runs through OpenVINO on an Intel GPU when that package is importable, else through
onnxruntime on the CPU. On ten real frames the two gave the same 29 boxes (score and pixel
differences of 0.000). Detector B runs on the CPU: its 8-bit weights gave different boxes in
OpenVINO.

No image is ever written to disk. Output: ``benchmarks/data/absence/rooms/<video>.npz`` (not
committed: the dataset has its own licence).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from benchmarks.absence.classes import CLASSES, HZ, KEEP_SCORE, LABELS, MAX_S
from benchmarks.absence.freeze_rooms import OUT as ROOMS
from benchmarks.absence.freeze_rooms import urls
from benchmarks.absence.geometry import quarter_turns, unturn
from benchmarks.absence.remote import DATA, RemoteZip, spend

MAX_POSE_GAP_S = 0.02
MIN_FREE_GB = 41
MODELS = DATA / "models"
SOURCES = Path(__file__).with_name("models.json")

DFINE = {
    13: "cabinet_shelf", 134: "refrigerator", 150: "stove", 269: "stove", 76: "bed", 82: "sink",
    221: "washer", 154: "toilet", 192: "bathtub", 135: "oven", 311: "dishwasher", 48: "stool",
    3: "chair", 10: "table", 99: "table", 168: "table", 169: "table", 38: "tv_monitor",
    51: "sofa",
}  # fmt: skip
PROMPTS = {
    "cabinet": "cabinet_shelf", "shelf": "cabinet_shelf", "refrigerator": "refrigerator",
    "stove": "stove", "bed": "bed", "sink": "sink", "washing machine": "washer",
    "toilet": "toilet", "bathtub": "bathtub", "oven": "oven", "dishwasher": "dishwasher",
    "stool": "stool", "chair": "chair", "table": "table", "tv monitor": "tv_monitor",
    "sofa": "sofa",
}  # fmt: skip


def rotation(v: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(v))
    if a < 1e-9:
        return np.eye(3)
    x, y, z = v / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


class Detectors:
    def __init__(self) -> None:
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 4
        for name, source in json.loads(SOURCES.read_text()).items():
            if hashlib.sha256((MODELS / name).read_bytes()).hexdigest() != source["sha256"]:
                raise SystemExit(f"{name} is not the file from {source['url']}")
        # The study ran D-FINE with OpenVINO on an Intel GPU. Another backend rounds differently, so
        # it is used only when asked for.
        if os.environ.get("ABSENCE_DFINE_ON_CPU") == "1":
            cpu = ort.InferenceSession(str(MODELS / "dfine_m" / "model.onnx"), opt)
            self.a = lambda x: cpu.run(["logits", "pred_boxes"], {"pixel_values": x})
            self.backend = f"onnxruntime {ort.__version__} CPU"
        else:
            self.a, self.backend = self._gpu(MODELS / "dfine_m" / "model.onnx")
        self.b = ort.InferenceSession(str(MODELS / "owlvit" / "model.onnx"), opt)
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(MODELS / "owlvit" / "tokenizer.json"))
        ids = [tok.encode(f"a photo of a {p}").ids[:16] for p in PROMPTS]
        self.ids = np.zeros((len(ids), 16), np.int64)
        self.mask = np.zeros_like(self.ids)
        for i, t in enumerate(ids):
            self.ids[i, : len(t)], self.mask[i, : len(t)] = t, 1
        self.a_map = [(col, CLASSES.index(c)) for col, c in DFINE.items()]
        self.b_map = [(i, CLASSES.index(c)) for i, c in enumerate(PROMPTS.values())]

    @staticmethod
    def _gpu(path: Path):
        import openvino as ov

        core = ov.Core()
        if "GPU" not in core.available_devices:
            raise SystemExit("no OpenVINO GPU; set ABSENCE_DFINE_ON_CPU=1 to use the CPU instead")
        model = core.read_model(str(path))
        model.reshape({"pixel_values": [1, 3, 640, 640]})
        cfg = {"INFERENCE_PRECISION_HINT": "f32", "CACHE_DIR": str(DATA / "ov_cache")}
        req = core.compile_model(model, "GPU", cfg).create_infer_request()

        def run(x: np.ndarray) -> list[np.ndarray]:
            req.infer({"pixel_values": x})
            return [req.get_tensor(n).data.copy() for n in ("logits", "pred_boxes")]

        return run, f"OpenVINO {ov.__version__} GPU"

    @staticmethod
    def _collect(logits, boxes, mapping, floor, size) -> np.ndarray:
        """Rows of (class, score, x0, y0, x1, y1); one row per box and class above the floor."""
        prob = 1 / (1 + np.exp(-logits.astype(np.float64)))
        score = np.zeros((len(prob), len(CLASSES)))
        for col, cls in mapping:
            score[:, cls] = np.maximum(score[:, cls], prob[:, col])
        q, c = np.nonzero(score >= floor)
        cx, cy, w, h = (boxes[q] * np.array([size[0], size[1]] * 2)).T
        return np.stack([c, score[q, c], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)

    def dfine(self, im: Image.Image) -> np.ndarray:
        x = np.asarray(im.resize((640, 640), 2), np.float32).transpose(2, 0, 1)[None] / 255
        lo, bx = self.a(x)
        return self._collect(lo[0], bx[0], self.a_map, KEEP_SCORE["dfine"], im.size)

    def owlvit(self, im: Image.Image) -> np.ndarray:
        mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
        std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
        x = (np.asarray(im.resize((768, 768), 3), np.float32) / 255 - mean) / std
        feed = {
            "input_ids": self.ids,
            "attention_mask": self.mask,
            "pixel_values": x.transpose(2, 0, 1)[None],
        }
        lo, bx = self.b.run(["logits", "pred_boxes"], feed)
        return self._collect(lo[0], bx[0], self.b_map, KEEP_SCORE["owlvit"], im.size)


def _stamp(name: str) -> float:
    return float(name.rsplit("_", 1)[-1].rsplit(".", 1)[0])


def fetch(room: dict) -> dict:
    v, u = room["video"], urls(room["fold"], room["video"])
    boxes, rgb = RemoteZip(u["boxes"]), RemoteZip(u["rgb"])
    root = f"{v}/{v}_frames/"
    traj = np.array(
        [[float(x) for x in s.split()] for s in boxes.get(root + "lowres_wide.traj").splitlines()]
    )
    depth = {_stamp(n): n for n in boxes.members if "/lowres_depth/" in n and n.endswith(".png")}
    intr = {
        _stamp(n): n
        for n in boxes.members
        if "/lowres_wide_intrinsics/" in n and n.endswith(".pincam")
    }
    color = {_stamp(n): n for n in rgb.members if n.endswith(".png")}
    dt, ct = np.array(sorted(depth)), np.array(sorted(color))
    it = np.array(sorted(intr))

    def near(ts: np.ndarray, t: float) -> tuple[float, float]:
        s = float(ts[np.abs(ts - t).argmin()])
        return s, abs(s - t)

    pick, last = [], -1e9
    for t in dt:
        if t - dt[0] > MAX_S:
            break
        if t - last < 1 / HZ - 0.03:
            continue
        pose = int(np.abs(traj[:, 0] - t).argmin())
        c, gap = near(ct, traj[pose, 0])
        if abs(traj[pose, 0] - t) > MAX_POSE_GAP_S or gap > MAX_POSE_GAP_S:
            continue
        pick.append((t, pose, c, near(it, t)[0]))
        last = t
    if not pick:  # no frame with a pose: evaluate.py replaces the room
        spend(boxes.got + rgb.got)
        return {"t": np.zeros(0), "box_class": np.zeros(0, int), "mb": np.array(0.0)}
    png = boxes.get_many([depth[p[0]] for p in pick])
    cam = boxes.get_many([intr[p[3]] for p in pick])
    img = rgb.get_many([color[p[2]] for p in pick])
    ann = json.loads(boxes.get(f"{v}/{v}_3dod_annotation.json"))["data"]
    spend(boxes.got + rgb.got)
    known = [o for o in ann if o["label"] in LABELS]
    obb = [o["segments"]["obbAligned"] for o in known]
    return {
        "img": img,
        "t": np.array([traj[p[1], 0] for p in pick]),
        "R": np.stack([rotation(traj[p[1], 1:4]) for p in pick]),
        "p": np.stack([traj[p[1], 4:7] for p in pick]),
        "K": np.array([[float(x) for x in c.split()] for c in cam]),
        "depth_mm": np.stack([np.asarray(Image.open(io.BytesIO(b)), np.uint16) for b in png]),
        "box_class": np.array([CLASSES.index(LABELS[o["label"]]) for o in known], int),
        "box_center": np.array([o["centroid"] for o in obb], float).reshape(-1, 3),
        "box_size": np.array([o["axesLengths"] for o in obb], float).reshape(-1, 3),
        "box_axes": np.array([o["normalizedAxes"] for o in obb], float).reshape(-1, 3, 3),
        "skipped_labels": np.array(sorted({o["label"] for o in ann} - set(LABELS))),
        "mb": np.array((boxes.got + rgb.got) / 1e6),
    }


def detect(room: dict, det: Detectors) -> dict:
    blobs = room.pop("img")

    def run(name: str) -> np.ndarray:
        out = []
        for i, blob in enumerate(blobs):
            im = Image.open(io.BytesIO(blob)).convert("RGB")
            k = quarter_turns(room["R"][i])
            rows = getattr(det, name)(im.rotate(90 * k, expand=True))
            rows[:, 2:] = unturn(rows[:, 2:], k, *im.size)
            out.append(np.c_[np.full(len(rows), i), rows])
        return np.concatenate(out).astype(np.float32)  # frame, class, score, box

    with ThreadPoolExecutor(2) as pool:  # one detector on the GPU, one on the CPU
        for name, rows in zip(KEEP_SCORE, pool.map(run, KEEP_SCORE), strict=True):
            room[f"det_{name}"] = rows
    return room


def main() -> None:
    part = sys.argv[1]
    lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 10**6)
    rooms = json.loads(ROOMS.read_text())[part][lo:hi]
    out_dir = DATA / "rooms"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rooms if not (out_dir / f"{r['video']}.npz").exists()]
    det = Detectors()
    print("D-FINE:", det.backend, flush=True)
    with ThreadPoolExecutor(1) as pool:  # fetch the next room while this one is processed
        nxt = pool.submit(fetch, todo[0]) if todo else None
        for i, r in enumerate(todo):
            if shutil.disk_usage(DATA).free / 1e9 < MIN_FREE_GB:
                raise SystemExit("too little free disk space")
            t0 = time.time()
            room = nxt.result()
            nxt = pool.submit(fetch, todo[i + 1]) if i + 1 < len(todo) else None
            n = len(room["t"])
            room = detect(room, det) if n else room
            tmp = out_dir / f"{r['video']}.part.npz"
            np.savez_compressed(tmp, visit=r["visit"], backend=det.backend, **room)
            tmp.replace(out_dir / f"{r['video']}.npz")
            print(
                f"{part} {r['video']}: {n} frames, {len(room['box_class'])} boxes, "
                f"{float(room['mb']):.0f} MB, {time.time() - t0:.0f} s, "
                f"total {spend(0) / 1e9:.2f} GB",
                flush=True,
            )


if __name__ == "__main__":
    main()
