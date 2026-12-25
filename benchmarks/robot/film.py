# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The percentages in the demo film: what Vestige believed about the red mug, look by look.

Feeds the five recorded visits (500 frames) to `vestige.ros.ObjectMemory`, with the settings of the
ROS 2 node, and keeps every change of belief of more than one point.

    python -m benchmarks.robot.film DATA        writes benchmarks/results/demo_film.json
"""

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from vestige.ros.core import ObjectMemory

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks" / "results" / "demo_film.json"
FRAMES = 100  # per visit
NAME = "red mug"


def replay() -> dict:
    """Load ros/replay.py for its reader, which needs no ROS although the file imports it."""
    for package in (
        "rclpy",
        "builtin_interfaces",
        "geometry_msgs",
        "sensor_msgs",
        "std_msgs",
        "tf2_msgs",
        "vision_msgs",
    ):
        for module in (package, f"{package}.msg", f"{package}.node", f"{package}.qos"):
            sys.modules.setdefault(module, MagicMock())
    sys.modules["rclpy.node"].Node = object
    return runpy.run_path(str(ROOT / "ros" / "replay.py"))


def main(data: Path) -> None:
    source = replay()
    memory = ObjectMemory(source["LOWER"], source["UPPER"])
    places: list[dict] = []
    for i, (t, things, depth, k, pose) in enumerate(source["recorded"](data)):
        seen = [(name, (pose @ np.append(point, 1.0))[:3]) for name, _, point in things]
        memory.see(round(t * 1e9) // 1_000_000, seen, depth, k, pose)
        for place in memory.everything():
            if place.name != NAME:
                continue
            xyz = [round(float(v), 3) for v in place.xyz]
            known = next((p for p in places if np.allclose(p["xyz"], xyz, atol=0.05)), None)
            if known is None:
                known = {"xyz": xyz, "changes": []}
                places.append(known)
            last = known["changes"][-1]["belief"] if known["changes"] else 0.0
            if abs(place.belief - last) > 0.01:
                known["changes"].append(
                    {
                        "visit": i // FRAMES + 1,
                        "frame": i % FRAMES,
                        "belief": round(place.belief, 3),
                    }
                )
    result = {
        "source": "ObChange kitchen, Toyota HSR, five visits, recorded and replayed",
        "detector": "OWL-ViT; its detections were computed before the replay",
        "name": NAME,
        "shown in the film": "visits 1 to 3",
        "not shown": "in visits 4 and 5 the detector also takes a red bowl for the mug",
        "places": places,
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for p in places:
        print(p["xyz"], [(c["visit"], c["frame"], c["belief"]) for c in p["changes"]])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
