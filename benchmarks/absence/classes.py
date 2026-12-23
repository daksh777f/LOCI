"""What is asked about, and which detections are stored."""

from __future__ import annotations

HZ = 2.0  # stored frames per second
MAX_S = 60.0  # the first minute of every recording: keeps the whole study under the download cap

# Dataset label -> class asked about. Cabinet and shelf are one class for detector A.
CLASSES = [
    "cabinet_shelf", "refrigerator", "stove", "bed", "sink", "washer", "toilet", "bathtub",
    "oven", "dishwasher", "stool", "chair", "table", "tv_monitor", "sofa",
]  # fmt: skip
LABELS = {c: c for c in CLASSES} | {"cabinet": "cabinet_shelf", "shelf": "cabinet_shelf"}
# Detections are stored from these scores up; most are far too low to count as a detection.
KEEP_SCORE = {"dfine": 0.10, "owlvit": 0.03}
