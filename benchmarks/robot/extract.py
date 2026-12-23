"""Two pictures per second with depth, camera matrix and camera position in the map. No labels.

python -m benchmarks.robot.extract 3
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.robot.bag import camera_matrix, image, messages, stamp, transforms

DATA = Path("benchmarks/data/obchange")
EVERY_S, SAME_S = 0.5, 0.05


def matrix(v: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(v[3:]) / np.linalg.norm(v[3:])
    m = np.eye(4)
    m[:3, 3] = v[:3]
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return m


def between(a: np.ndarray, t: float) -> tuple[np.ndarray, float]:
    """Transform at time t from rows (time, 7 numbers), and how far t is outside of them."""
    if len(a) == 1:
        return matrix(a[0, 1:]), abs(a[0, 0] - t)
    j = int(np.clip(np.searchsorted(a[:, 0], t), 1, len(a) - 1))
    p, q = a[j - 1], a[j].copy()
    if p[4:] @ q[4:] < 0:
        q[4:] = -q[4:]
    u = np.clip((t - p[0]) / max(q[0] - p[0], 1e-9), 0, 1)
    return matrix((1 - u) * p[1:] + u * q[1:]), max(0.0, p[0] - t, t - q[0])


def main() -> None:
    from PIL import Image

    scene = f"scene{int(sys.argv[1])}"
    out = DATA / scene
    (out / "rgb").mkdir(parents=True, exist_ok=True)
    rgb: list[tuple[float, bytes]] = []
    depth: list[tuple[float, bytes]] = []
    cam, moving, static = None, defaultdict(list), {}
    for topic, raw in messages(DATA / f"{scene}.bag"):
        if topic.endswith("rgb/image_raw"):
            if not rgb or stamp(raw) >= rgb[-1][0] + EVERY_S - 0.001:
                rgb.append((stamp(raw), raw))
        elif topic.endswith("depth_registered/image_raw"):
            depth.append((stamp(raw), raw))
            if len(depth) > 40 and rgb:  # keep the memory small
                new = depth[-1][0] - 0.7
                used = [t for t, _ in rgb]
                depth = [
                    d for d in depth if d[0] > new or min(abs(d[0] - t) for t in used) < SAME_S
                ]
        elif topic.endswith("camera_info") and cam is None:
            cam = camera_matrix(raw)
        elif topic in ("/tf", "/tf_static"):
            for t, parent, child, v in transforms(raw):
                if topic == "/tf":
                    moving[child, parent].append((t, *v))
                else:
                    static[child] = (parent, matrix(np.array(v)))
    rows = {k: np.array(sorted(v)) for k, v in moving.items()}
    parent_of = {c: p for c, p in rows} | {c: p for c, (p, _) in static.items()}
    poses, depths, times, late = [], [], [], 0.0
    for t, raw in rgb:
        t_depth, raw_depth = min(depth, key=lambda d: abs(d[0] - t))
        if abs(t_depth - t) > SAME_S:
            continue
        frame, picture = image(raw)
        pose, at = np.eye(4), frame
        while at in parent_of:
            if at in static:
                step = static[at][1]
            else:
                step, gap = between(rows[at, parent_of[at]], t)
                late = max(late, gap)
            pose, at = step @ pose, parent_of[at]
        if at != "map":
            raise ValueError(f"the camera hangs on {at}, not on the map")
        Image.fromarray(picture).save(out / "rgb" / f"{len(poses):04d}.png")
        poses.append(pose)
        depths.append(image(raw_depth)[1])
        times.append(t)
    np.savez_compressed(out / "frames.npz", pose=poses, depth=depths, K=cam, t=times)
    print(
        f"{scene}: {len(rgb)} pictures, {len(poses)} with depth, position at most {late:.3f} s old"
    )


if __name__ == "__main__":
    main()
