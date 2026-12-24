"""Both detectors of the absence study on the saved pictures, for every YCB name. No labels.

python -m benchmarks.robot.detect 3
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.robot.extract import DATA
from benchmarks.robot.names import YCB

MODELS = Path("benchmarks/data/absence/models")
IDS = list(YCB)
LOWEST = {"dfine": 0.02, "owlvit": 0.01}


def rows(
    logits: np.ndarray, box: np.ndarray, size: tuple[int, int], columns: list[list[int]], low: float
) -> np.ndarray:
    """(YCB number, score, x0, y0, x1, y1) of every box that scores at least ``low``."""
    p = 1 / (1 + np.exp(-logits.astype(np.float64)))
    out = [np.empty((0, 6))]
    for number, c in zip(IDS, columns, strict=True):
        if not c:
            continue
        s = p[:, c].max(1)
        q = np.nonzero(s >= low)[0]
        cx, cy, w, h = (box[q] * np.array([*size, *size])).T
        n = np.full(len(q), number)
        out.append(np.stack([n, s[q], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1))
    return np.concatenate(out)


def work(job: tuple[str, list[Path]]) -> tuple[str, dict[str, np.ndarray]]:
    import onnxruntime as ort

    name, files = job
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    out = {}
    if name == "dfine":
        net = ort.InferenceSession(str(MODELS / "dfine_m" / "model.onnx"), opt)
        config = json.loads((MODELS / "dfine_m" / "config.json").read_text())
        labels = list(config["id2label"].values())
        columns = [[labels.index(n) for n in YCB[i][1]] for i in IDS]
        for f in files:
            im = Image.open(f).convert("RGB")
            x = np.asarray(im.resize((640, 640), Image.Resampling.BILINEAR), np.float32) / 255
            lo, box = net.run(
                ["logits", "pred_boxes"], {"pixel_values": x.transpose(2, 0, 1)[None]}
            )
            out[f.stem] = rows(lo[0], box[0], im.size, columns, LOWEST[name])
        return name, out
    from tokenizers import Tokenizer

    net = ort.InferenceSession(str(MODELS / "owlvit" / "model.onnx"), opt)
    tok = Tokenizer.from_file(str(MODELS / "owlvit" / "tokenizer.json"))
    ids = np.zeros((len(IDS), 16), np.int64)
    mask = np.zeros_like(ids)
    for k, i in enumerate(IDS):
        t = tok.encode(f"a photo of a {YCB[i][0]}").ids[:16]
        ids[k, : len(t)], mask[k, : len(t)] = t, 1
    mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
    for f in files:
        im = Image.open(f).convert("RGB")
        x = np.asarray(im.resize((768, 768), Image.Resampling.BICUBIC), np.float32) / 255
        x = ((x - mean) / std).transpose(2, 0, 1)[None]
        feed = {"input_ids": ids, "attention_mask": mask, "pixel_values": x}
        lo, box = net.run(["logits", "pred_boxes"], feed)
        out[f.stem] = rows(lo[0], box[0], im.size, [[k] for k in range(len(IDS))], LOWEST[name])
    return name, out


def main() -> None:
    d = DATA / f"scene{int(sys.argv[1])}"
    files = sorted((d / "rgb").glob("*.png"))
    jobs = [("dfine", files)] + [("owlvit", files[k::3]) for k in range(3)]
    got: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(4) as pool:
        for name, out in pool.map(work, jobs):
            got |= {f"{name}/{k}": v for k, v in out.items()}
    np.savez_compressed(d / "detections.npz", **got)
    print(f"{d.name}: {len(files)} pictures, {sum(map(len, got.values()))} boxes")


if __name__ == "__main__":
    main()
