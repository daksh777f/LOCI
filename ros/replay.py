# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Send recorded camera frames through the running ROS 2 node and check its answers.

    python3 ros/replay.py                      a drawn room, needs no data (CI)
    python3 ros/replay.py DATA --out FILE      the recordings of a real robot (ObChange)

Each frame waits until the node has used the one before. In the end the node must believe the same
as the library called directly in this process. That checks messages, transforms and timing.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from vestige.ros.core import ObjectMemory

LOWER, UPPER = [-10.0, -10.0, -1.0], [10.0, 10.0, 3.0]  # the defaults of the node
MIN_SCORE = 0.3  # the default of the node

Frame = tuple[float, list[tuple[str, float, np.ndarray]], np.ndarray, np.ndarray, np.ndarray]


def drawn_room() -> Iterator[Frame]:
    """A cup is seen for a while, then it is gone."""
    k = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    wall = np.full((480, 640), 2.5, np.float32)
    pose = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 1], [0, 0, 0, 1]], float)
    for i in range(20):
        cup = [("cup", 0.9, np.array([0.1, 0.0, 2.0]))] if i < 10 else []
        yield 1000.0 + 6 * i, cup, wall, k, pose


def recorded(data: Path, detector: str = "owlvit") -> Iterator[Frame]:
    """Five visits of a Toyota HSR to one kitchen. The detections were made before, off line."""
    from benchmarks.robot.names import YCB

    for scene in range(2, 7):
        folder = data / f"scene{scene}"
        with np.load(folder / "frames.npz") as z:
            poses, depths, k, times = z["pose"], z["depth"], z["K"], z["t"]
        with np.load(folder / "detections.npz") as found:
            for i, t in enumerate(times):
                things = []
                for number, score, x0, y0, x1, y1 in found[f"{detector}/{i:04d}"]:
                    if score < MIN_SCORE:
                        continue
                    u, v, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
                    a, b = max(round(u - w / 4), 0), max(round(u + w / 4), 0)
                    c, d = max(round(v - h / 4), 0), max(round(v + h / 4), 0)
                    z_m = depths[i][c : d + 1, a : b + 1]
                    z_m = z_m[z_m > 0.2]
                    if len(z_m) >= 5:
                        q = float(np.median(z_m))
                        ray = np.array([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], 1.0])
                        things.append((YCB[int(number)][0], float(score), ray * q))
                yield float(t), things, depths[i], k, poses[i]


def quaternion(m: np.ndarray) -> np.ndarray:
    """x, y, z, w of a rotation matrix."""
    a, b, c = m[0], m[1], m[2]
    k = np.array(
        [
            [a[0] - b[1] - c[2], b[0] + a[1], c[0] + a[2], c[1] - b[2]],
            [b[0] + a[1], b[1] - a[0] - c[2], c[1] + b[2], a[2] - c[0]],
            [c[0] + a[2], c[1] + b[2], c[2] - a[0] - b[1], b[0] - a[1]],
            [c[1] - b[2], a[2] - c[0], b[0] - a[1], a[0] + b[1] + c[2]],
        ]
    )
    return np.linalg.eigh(k)[1][:, -1]


class Player(Node):
    def __init__(self) -> None:
        super().__init__("replay")
        q = QoSProfile(depth=10)
        self.tf = self.create_publisher(TFMessage, "/tf", 100)
        self.info = self.create_publisher(CameraInfo, "camera_info", q)
        self.depth = self.create_publisher(Image, "depth", q)
        self.found = self.create_publisher(Detection3DArray, "detections", q)
        self.ask = self.create_publisher(String, "/vestige/ask", 10)
        self.reply: dict | None = None
        self.asked = ""
        self.create_subscription(String, "/vestige/answer", self.on_answer, 10)

    def on_answer(self, msg: String) -> None:
        reply = json.loads(msg.data)
        if reply["name"] == self.asked:  # on a slow machine, older answers still arrive
            self.reply = reply

    def question(self, name: str, wait_s: float = 1.0) -> dict | None:
        self.reply, self.asked = None, name
        self.ask.publish(String(data=name))
        end = time.monotonic() + wait_s
        while self.reply is None and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)
        return self.reply

    def send(self, frame: Frame) -> None:
        t, things, depth, k, pose = frame
        ns = round(t * 1e9)
        stamp = Time(sec=ns // 10**9, nanosec=ns % 10**9)
        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, "map", "camera"
        p, r = tf.transform.translation, tf.transform.rotation
        p.x, p.y, p.z = map(float, pose[:3, 3])
        r.x, r.y, r.z, r.w = map(float, quaternion(pose[:3, :3]))
        self.tf.publish(TFMessage(transforms=[tf]))
        info = CameraInfo(k=[float(v) for v in k.ravel()])
        info.header.stamp, info.header.frame_id = stamp, "camera"
        self.info.publish(info)
        h, w = depth.shape
        image = Image(height=h, width=w, encoding="32FC1", step=4 * w)
        image.header = info.header
        image.data = depth.astype("<f4").tobytes()
        self.depth.publish(image)
        out = Detection3DArray(header=info.header)
        for name, score, at in things:
            guess = ObjectHypothesisWithPose()
            guess.hypothesis.class_id, guess.hypothesis.score = name, score
            c = guess.pose.pose.position
            c.x, c.y, c.z = map(float, at)
            thing = Detection3D(header=info.header, results=[guess])
            thing.bbox.center = guess.pose.pose
            out.detections.append(thing)
        self.found.publish(out)


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("data", nargs="?", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    rclpy.init()
    player = Player()
    for _ in range(60):
        topics = (player.tf, player.info, player.depth, player.found, player.ask)
        ready = all(p.get_subscription_count() for p in topics)
        if ready and player.question("nothing"):
            break
        time.sleep(0.5)
    else:
        raise SystemExit("the node does not answer")
    direct = ObjectMemory(LOWER, UPPER)
    took, sent, detections, names = [], 0, 0, set()
    for frame in recorded(args.data) if args.data else drawn_room():
        t, things, depth, k, pose = frame
        sent, detections = sent + 1, detections + len(things)
        names |= {n for n, _, _ in things}
        start = time.perf_counter()
        player.send(frame)
        end = time.monotonic() + 10
        while (reply := player.question("nothing")) is None or reply["frames"] < sent:
            if time.monotonic() > end:
                raise SystemExit(f"frame {sent} was lost, the node has used {reply}")
        took.append(1000 * (time.perf_counter() - start))
        on_map = [(n, (pose @ np.append(p, 1.0))[:3]) for n, _, p in things]
        direct.see(round(t * 1e9) // 1_000_000, on_map, depth, k, pose)
    worst_m = worst_belief = 0.0
    places = 0
    for name in sorted(names):
        ours = sorted(direct.where(name), key=lambda p: p.xyz)
        node = sorted(player.question(name, 5.0)["places"], key=lambda p: p["xyz"])
        if len(ours) != len(node):
            raise SystemExit(f"{name}: {len(node)} places in the node, {len(ours)} directly")
        places += len(ours)
        for a, b in zip(ours, node, strict=True):
            worst_m = max(worst_m, float(np.abs(np.array(a.xyz) - b["xyz"]).max()))
            worst_belief = max(worst_belief, abs(a.belief - b["belief"]))
    result = {
        "source": "ObChange kitchen, Toyota HSR, visits 2 to 6" if args.data else "drawn room",
        "ros": "Jazzy, node and replay in one container",
        "frames": sent,
        "detections": detections,
        "names": len(names),
        "places": places,
        "worst difference to the library, metres": round(worst_m, 4),
        "worst difference to the library, belief": round(worst_belief, 6),
        "ms from sending a frame to an answer that includes it": {
            "median": round(float(np.median(took)), 1),
            "95 %": round(float(np.percentile(took, 95)), 1),
        },
    }
    print(json.dumps(result, indent=1))
    if worst_m > 0.002 or worst_belief > 1e-6:
        raise SystemExit("the node and the library disagree")
    if not args.data and not 0 < player.question("cup")["places"][0]["belief"] < 0.5:
        raise SystemExit("the cup is gone, but the node still believes in it")
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
