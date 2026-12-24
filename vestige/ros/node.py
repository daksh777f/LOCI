# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""The ROS 2 node. It uses standard messages only, so there is no workspace to build.

    python3 -m vestige.ros.node --ros-args -r detections:=/my_detector/detections_3d

In:   detections   vision_msgs/Detection3DArray, one per picture, also when it is empty
      depth        sensor_msgs/Image, 32FC1 (metres) or 16UC1 (millimetres), same camera
      camera_info  sensor_msgs/CameraInfo
      /tf          from the camera to the map
Out:  ~/objects    vision_msgs/Detection3DArray in the map; the score is the belief
      ~/answer     std_msgs/String, JSON, for every name that arrives on ~/ask (std_msgs/String)
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import message_filters
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from vestige.presence import Rates
from vestige.ros.core import ObjectMemory


def picture(msg: Image) -> np.ndarray:
    """Depth in metres."""
    kinds = {"32FC1": ("f4", 1.0), "16UC1": ("u2", 0.001), "mono16": ("u2", 0.001)}
    if msg.encoding not in kinds:
        raise ValueError(f"depth has the encoding {msg.encoding}, it must be one of {list(kinds)}")
    kind, unit = kinds[msg.encoding]
    order = ">" if msg.is_bigendian else "<"
    rows = np.frombuffer(msg.data, np.dtype(order + kind)).reshape(msg.height, -1)
    return rows[:, : msg.width].astype(np.float32) * unit


def matrix(transform) -> np.ndarray:
    """4 x 4 matrix of a geometry_msgs/Transform."""
    q, p = transform.rotation, transform.translation
    x, y, z, w = np.array([q.x, q.y, q.z, q.w]) / np.linalg.norm([q.x, q.y, q.z, q.w])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), p.x],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), p.y],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), p.z],
            [0, 0, 0, 1],
        ]
    )


class VestigeNode(Node):
    def __init__(self) -> None:
        super().__init__("vestige")
        value = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.map = value("map_frame", "map")
        self.min_score = value("min_score", 0.3)
        self.patience = Duration(seconds=value("tf_patience_s", 2.0))
        log = value("log", "")
        self.memory = ObjectMemory(
            value("lower", [-10.0, -10.0, -1.0]),
            value("upper", [10.0, 10.0, 3.0]),
            same_m=value("same_m", 0.25),
            look_every_s=value("look_every_s", 10.0),
            rates=Rates(miss=value("miss", Rates.miss)),
            log=Path(log).expanduser() if log else None,
        )
        self.camera: np.ndarray | None = None
        self.waiting: deque = deque(maxlen=100)
        self.frames = self.dropped = 0
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.objects = self.create_publisher(Detection3DArray, "~/objects", 1)
        self.answers = self.create_publisher(String, "~/answer", 10)
        self.create_subscription(String, "~/ask", self.on_ask, 10)
        self.create_subscription(CameraInfo, "camera_info", self.on_camera, qos_profile_sensor_data)
        # A depth picture is about 1 MB. Sent best effort between two processes, all of them were
        # lost in my test. Turn this off only for a camera driver that offers nothing else.
        quality = 10 if value("reliable_depth", True) else qos_profile_sensor_data
        pair = [
            message_filters.Subscriber(self, Detection3DArray, "detections"),
            message_filters.Subscriber(self, Image, "depth", qos_profile=quality),
        ]
        self.pair = message_filters.ApproximateTimeSynchronizer(pair, 30, 0.05)
        self.pair.registerCallback(lambda *m: self.waiting.append(m))
        self.create_timer(0.02, self.work)
        self.create_timer(value("publish_every_s", 1.0), self.publish)

    def on_camera(self, msg: CameraInfo) -> None:
        self.camera = np.array(msg.k).reshape(3, 3)

    def work(self) -> None:
        """Frames wait here until their transform has arrived. They are used in order."""
        while self.waiting and self.camera is not None:
            found, depth = self.waiting[0]
            at = Time.from_msg(found.header.stamp)
            if not self.tf.can_transform(self.map, found.header.frame_id, at):
                newest = Time.from_msg(self.waiting[-1][0].header.stamp)
                if newest - at < self.patience:
                    return
                self.waiting.popleft()
                self.dropped += 1
                self.get_logger().warning("no transform for a frame, dropped", once=True)
                continue
            self.waiting.popleft()
            pose = matrix(self.tf.lookup_transform(self.map, found.header.frame_id, at).transform)
            things = []
            for d in found.detections:
                best = max(d.results, key=lambda r: r.hypothesis.score, default=None)
                if best is not None and best.hypothesis.score >= self.min_score:
                    p = d.bbox.center.position
                    things.append((best.hypothesis.class_id, (pose @ [p.x, p.y, p.z, 1.0])[:3]))
            self.memory.see(at.nanoseconds // 1_000_000, things, picture(depth), self.camera, pose)
            self.frames += 1

    def publish(self) -> None:
        out = Detection3DArray()
        out.header.frame_id = self.map
        out.header.stamp = self.get_clock().now().to_msg()
        for place in self.memory.everything():
            guess = ObjectHypothesisWithPose()
            guess.hypothesis.class_id, guess.hypothesis.score = place.name, place.belief
            p = guess.pose.pose.position
            p.x, p.y, p.z = place.xyz
            thing = Detection3D(header=out.header, results=[guess])
            thing.bbox.center = guess.pose.pose
            out.detections.append(thing)
        self.objects.publish(out)

    def on_ask(self, msg: String) -> None:
        places = [
            {"xyz": [round(v, 3) for v in p.xyz], "belief": p.belief, "seen_ms": p.seen_ms}
            for p in self.memory.where(msg.data)
        ]
        answer = {"name": msg.data, "frames": self.frames, "places": places}
        self.answers.publish(String(data=json.dumps(answer)))


def main() -> None:
    rclpy.init()
    node = VestigeNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.memory.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
