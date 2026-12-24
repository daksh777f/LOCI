# Vestige on a ROS 2 robot

The node remembers where each object was seen, notices when the robot had a clear view of that place and did not
detect the object, and publishes how likely it is that the object is still there.

**Status:** tested in ROS 2 Jazzy with recorded frames of a real robot. It has not yet run on a moving robot.

## Install

In the Python environment of your ROS 2 installation (Jazzy, Ubuntu 24.04):

```bash
sudo apt install ros-jazzy-vision-msgs ros-jazzy-tf2-ros-py ros-jazzy-message-filters python3-pip
pip install --break-system-packages "numpy<2" vestige-robotics
```

`numpy<2` keeps the NumPy version that the ROS packages were built with. Or use the image:

```bash
docker build -f ros/Dockerfile -t vestige-ros .
docker run --rm --net host vestige-ros
```

There is no workspace to build, because the node uses standard messages only.

## Topics

| | Topic | Type | |
|:--|:--|:--|:--|
| in | `detections` | `vision_msgs/Detection3DArray` | One message per picture, **also when nothing was detected**. An empty message is how the memory learns that something is missing. Centres in the camera frame. |
| in | `depth` | `sensor_msgs/Image` | `32FC1` in metres or `16UC1` in millimetres, same camera and time (within 0.05 s) |
| in | `camera_info` | `sensor_msgs/CameraInfo` | of the depth picture |
| in | `/tf` | | from the camera to the map |
| out | `/vestige/objects` | `vision_msgs/Detection3DArray` | every remembered object in the map; the score is the belief |
| in | `/vestige/ask` | `std_msgs/String` | a name, for example `cup` |
| out | `/vestige/answer` | `std_msgs/String` | JSON with all places of that name, the most believed first |

## Parameters

| Name | Default | Meaning |
|:--|:--|:--|
| `lower`, `upper` | `[-10, -10, -1]`, `[10, 10, 3]` | corners of the mapped space in metres; things outside are ignored |
| `min_score` | 0.3 | weaker detections are ignored |
| `same_m` | 0.25 | a detection this close to a known object of the same name is that object |
| `look_every_s` | 10 | a place gets at most one look in this time |
| `miss` | 0.42 | how often one look misses a thing that is there; measure this for your detector |
| `log` | empty | a file for the memory, read again at the start |
| `map_frame` | `map` | |
| `reliable_depth` | true | turn off only when your camera driver offers nothing but best effort |
| `tf_patience_s`, `publish_every_s` | 2, 1 | |

## How it decides that a look counts

A missing detection counts against an object only when the camera could have seen it: the place is inside the
picture, the depth camera has a reading there, and nothing stands in front of it. A blocked view changes nothing.

A fast camera must not turn one mistake into thirty. Detectors miss the same thing again in the next frame
([ABSENCE_RESULTS.md](ABSENCE_RESULTS.md)), so a place gets one look per 10 seconds, and a detection in a later frame of the
same pass repairs the look.

## What was measured

I sent 500 frames (five visits of a Toyota HSR to one kitchen, [ObChange](https://researchdata.tuwien.ac.at/records/y3ggy-hxp10), 442 detections of 21 names)
through the running node, and called the library directly with the same frames.

| | |
|:--|:--|
| frames used by the node | 500 of 500 |
| largest difference in belief to the library | 0 |
| largest difference in position | 0.5 mm (the answer is rounded to 1 mm) |
| time from sending a frame to an answer that includes it | 34 ms median, 52 ms for 95 % |

[`ros2_robot_replay.json`](../benchmarks/results/ros2_robot_replay.json), made by `ros/replay.py`. The detections were
computed beforehand, so the time does not include a detector. The node and the replay ran in one container on a laptop.
The test shows that the connection works. It says nothing about how often the beliefs are right on this robot; an
earlier rule for "gone" failed its limit there ([ROBOT_RESULTS.md](ROBOT_RESULTS.md)).

**Large pictures and "best effort".** In my first test every depth picture sent best effort from one process to another
was lost, and all 20 of 20 arrived with reliable delivery. That is why reliable is the default.

## Limits

* Two things with the same name within `same_m` become one.
* A thing that is carried to another place is remembered at both, until looks at the old place lower the belief.
* The memory file only grows. For a robot that runs for months, start a new file now and then.
* `Presence` reads all sightings and looks of a name, so it slows down as they grow.
