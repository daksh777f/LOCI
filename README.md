<p align="center">
  <img src="https://raw.githubusercontent.com/daksh777f/Vestige/main/docs/assets/vestige-banner.png" alt="Vestige: spatial memory for Physical AI" width="100%">
</p>

<p align="center">
  <b>Spatial memory for Physical AI.</b><br>
  Robots, drones and world models remember <i>what</i> they saw, <i>where</i> and <i>when</i>, and notice what's new.
</p>

<p align="center">
  <a href="https://pypi.org/project/vestige-robotics/"><img src="https://img.shields.io/pypi/v/vestige-robotics?label=PyPI&color=3775A9&logo=pypi&logoColor=white" alt="Vestige on PyPI"></a>
  <a href="https://pypi.org/project/vestige-robotics/"><img src="https://img.shields.io/pypi/pyversions/vestige-robotics?logo=python&logoColor=white" alt="Python versions"></a>
  <a href="https://github.com/daksh777f/Vestige/actions/workflows/ci.yml"><img src="https://github.com/daksh777f/Vestige/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green.svg" alt="License: Apache 2.0"></a>
  <a href="docs/MCP_SERVER.md"><img src="https://img.shields.io/badge/MCP-server-8A2BE2" alt="MCP server"></a>
  <a href="https://github.com/daksh777f/Vestige/stargazers"><img src="https://img.shields.io/github/stars/daksh777f/Vestige?style=social" alt="GitHub stars"></a>
</p>

<p align="center">
  <code>pip install vestige-robotics</code>
</p>

<p align="center">
  <a href="https://pypi.org/project/vestige-robotics/"><b>Get it on PyPI</b></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#run-the-demo">Demo</a> ·
  <a href="#mcp-server-spatial-memory-for-agents">MCP server</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="ARCHITECTURE.md">Architecture</a> ·
  <a href="ROADMAP.md">Roadmap</a>
</p>

<p align="center">
  <a href="https://youtu.be/K1w0uPXJW4c"><img src="docs/assets/vestige-film.jpg" alt="Watch the film: where is the red mug?" width="100%"></a>
  <br>
  <sub><b><a href="https://youtu.be/K1w0uPXJW4c">Watch the film</a></b> (58 seconds, with sound). Someone moves a red mug twice, and Vestige becomes less sure of the old places. It replays <a href="benchmarks/results/demo_film.json">real robot recordings</a>, visits 1 to 3 of 5. In visits 4 and 5 the detector also takes a red bowl for the mug. Footage: <a href="https://researchdata.tuwien.ac.at/records/y3ggy-hxp10">ObChange</a>, E. Langer et al., TU Wien, CC BY 4.0, cropped, enlarged, cleaned and partly sped up.</sub>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/daksh777f/Vestige/main/docs/assets/vestige-demo.gif" alt="A simulated warehouse robot builds spatial memory while it patrols, then answers place-and-time and similarity queries" width="100%">
  <br>
  <sub>A warehouse robot builds memory as it patrols, then answers <i>"what happened in this aisle?"</i> and <i>"where have I seen this before?"</i> Runs locally in about 30 seconds: <a href="#run-the-demo">run the demo</a>.</sub>
</p>

---

**A plain robot memory stores what was detected. Vestige also stores where the robot looked and found
nothing, and tells you how sure it still is.** That matters because detectors miss things, and people move them.

## Why this is worth your time

| | What I found or built | Measured |
|:--|:--|:--|
| **1** | **Looking many times does not make a robot as sure as a common formula says.** Multiplying the chance of a miss over the frames is badly overconfident. | It predicts **0.6 %** missed objects. The real figure was **7.6 %** (D-FINE, 40 real room scans, plan registered first). [Report](docs/ABSENCE_RESULTS.md) |
| **2** | **Vestige knows how sure it can be.** I even gave every rival rule a correction learned from data. | Its belief error stayed **9 to 19 % lower** than the best corrected rival (two real kitchens, simulated robot, miss rates of two real detectors; exploratory). [Report](docs/MEMORY_TEST_RESULTS.md) |
| **3** | **A ROS 2 node that needs no workspace.** It checks the depth picture, so a blocked view never counts as "not there". | **500 frames of a real Toyota HSR** replayed through ROS 2: same beliefs as the library, **34 ms** median from frame to answer. [Guide](docs/ROS2.md) |
| **4** | **Exact answers for "what was here, then?"** Place and time are part of the search, not a filter afterwards. | **100 %** agreement with brute force. A vector search with a filter afterwards: 1.2 to 66.8 % (synthetic). [Result](benchmarks/results/spatiotemporal_accuracy.md) |
| **5** | **Works offline, syncs what matters.** Every robot keeps its own searchable memory. | **14.7 %** of the bytes sent, every event kept (synthetic). [Guide](docs/EDGE_PLATFORM.md) |

![Predicted and observed misses](benchmarks/results/absence_misses.svg)

## Quick start

No server, no Docker, no GPU:

```bash
pip install vestige-robotics
```

```python
import time
import numpy as np
from vestige import LocalVestigeClient, WorldState

rng = np.random.default_rng(0)
memory = LocalVestigeClient(vector_size=64)  # in-process: no server, no Docker

# A robot drives down a corridor. Each step it stores WHAT it sees
# (any embedding: CLIP, DINOv2, V-JEPA 2, ...), WHERE, and WHEN.
t0 = int(time.time() * 1000)
mug = rng.normal(size=64)
for step in range(100):
    seen = mug if step == 42 else rng.normal(size=64)  # passes a mug at step 42
    memory.insert(WorldState(
        x=step / 100, y=0.5, z=0.0,          # where (normalised to [0, 1])
        timestamp_ms=t0 + step * 100,         # when
        vector=seen.tolist(),                 # what
        scene_id="corridor",
        metadata={"step": step},
    ))

# "Where did I see this mug?"
hit = memory.query(vector=mug.tolist(), limit=1)[0]
print(f"mug seen at x={hit.x:.2f}, step {hit.metadata['step']}")   # x=0.42, step 42

# "What did I see in this part of the corridor, in the first 5 seconds?"
region = {"x_min": 0.3, "x_max": 0.5, "y_min": 0, "y_max": 1, "z_min": 0, "z_max": 1}
recent = memory.query(vector=mug.tolist(), spatial_bounds=region,
                      time_window_ms=(t0, t0 + 5_000), limit=3)

# "Is this new?" Novelty is 0 for familiar scenes and close to 1 for unseen ones.
for name, view in [("the mug", mug), ("something new", rng.normal(size=64))]:
    r = memory.predict_and_retrieve(context_vector=view.tolist(), predictor_fn=lambda v: v,
                                    current_position=(0.42, 0.5, 0.0))
    print(f"{name}: novelty={r.prediction_novelty:.2f}")   # the mug: 0.00, something new: 0.69
```

Swap `LocalVestigeClient` for `VestigeClient("http://localhost:6333", ...)` to use
the same code on a persistent [Qdrant](https://qdrant.tech) backend (see
[docs/PRODUCTION.md](docs/PRODUCTION.md)).

### Remember what was not there

```python
from vestige import LocalVestigeClient, Presence, WorldState

cup, now = [1.0, 0.0, 0.0, 0.0], 1_700_000_000_000
memory = Presence(LocalVestigeClient(vector_size=4), LocalVestigeClient(vector_size=4))
memory.saw(WorldState(x=0.2, y=0.5, z=0.1, timestamp_ms=now, vector=cup))
memory.looked(0.2, 0.5, 0.1, now + 60_000, vector_size=4)  # looked again, no cup
print(memory.where(cup)[0].belief)  # lower than before the look
memory.gone(0.2, 0.5, 0.1, now + 120_000, cup)  # somebody took it
print(memory.where(cup))  # []
```

## Use it on a ROS 2 robot

Standard messages only: 3D detections, depth, camera info and tf go in, objects with a belief come out.

```bash
pip install vestige-robotics      # in the Python environment of your ROS 2 installation
vestige-ros --ros-args -r detections:=/my_detector/detections_3d -r depth:=/camera/depth/image \
                       -r camera_info:=/camera/depth/camera_info -p log:=~/robot_memory.jsonl

ros2 topic echo /vestige/objects
ros2 topic pub --once /vestige/ask std_msgs/String "data: cup"
```

The memory survives a restart. Topics, settings and limits: [docs/ROS2.md](docs/ROS2.md).

## Run the demo

The warehouse robot from the GIF above. Everything runs in-process, with no
API keys needed:

```bash
git clone https://github.com/daksh777f/Vestige.git && cd Vestige
pip install -e . fastapi "uvicorn[standard]"
uvicorn demo.app.main:app
# open http://localhost:8000 and click through the five guided steps
```

There is also a **spatial memory assistant** in [`demo_spatial/`](demo_spatial/):
point your phone camera around a room, then ask out loud *"where did I leave my
keys?"* It uses a VLM for object detection and Vestige for the where and when.

## MCP server: spatial memory for agents

Vestige ships a [Model Context Protocol](https://modelcontextprotocol.io) server,
so Claude Desktop, Claude Code, or any MCP client gets five tools:
`remember`, `recall`, `novelty`, `trajectory`, and `memory_stats`.

```bash
pip install "vestige-robotics[mcp]"
claude mcp add vestige-memory --env VESTIGE_MCP_MODE=local -- vestige-mcp
```

Backends: `local` (in-memory), `qdrant` (persistent), or `cloud`. See
[docs/MCP_SERVER.md](docs/MCP_SERVER.md) for Claude Desktop config, the env
table, the tool reference, and agent recipes.

## What you can build

- **Robot fleets and warehouses**: shared memory of where things are, plus
  *"what changed since the last patrol?"*
- **Drones and inspection**: geo-temporal recall of defects and anomalies
  across flights.
- **Autonomous vehicles and mobile robots**: retrieve scenes by place and time
  for replay, debugging, and edge-case mining.
- **AR and assistive tech**: *"where did I leave my keys?"* (see
  [`demo_spatial/`](demo_spatial/)).
- **World models** (V-JEPA 2, DreamerV3, ...): predict-then-retrieve memory for
  imagination rollouts, with a novelty signal for safety monitors and
  exploration.
- **LLM agents with a body**: give Claude or any MCP client a spatial memory.

## Vestige next to other projects

These are good projects, and they solve different problems. This table is from their own documentation,
read on 25 December 2026. I did not run them against Vestige.

| Project | What it is | Choose it when |
|:--|:--|:--|
| [ReMEmbR](https://github.com/NVIDIA-AI-IOT/remembr) (NVIDIA) | Captions of a robot's video with time and pose in a Milvus database, questioned by a language model | you want to ask questions about a long patrol in plain language |
| [Khronos](https://github.com/MIT-SPARK/Khronos) (MIT) | SLAM that builds a 3D map and reasons about moving things and long-term changes | you need the map itself, and can build a ROS workspace |
| [DynaMem](https://github.com/hello-robot/stretch_ai/blob/main/docs/dynamem.md) (Hello Robot) | A 3D semantic memory that is updated when the scene changes, for Stretch robots | you run a Stretch and want it to find and fetch things |
| [DimOS](https://github.com/dimensionalOS/dimos) | A complete operating system for robots, with a spatial memory and MCP | you want the whole robot stack from one project |
| **Vestige** | **A small memory library: exact place and time search, recorded looks, a belief for every object, offline sync** | **you have a robot and a detector, and want a memory you can install with pip and trust to say "I am not sure"** |

The idea that a place was seen empty is not mine: Khronos and ECROM published it before. New here are the
measurements, and a small library that makes the idea easy to use. More: [docs/NOVELTY.md](docs/NOVELTY.md).

## The evidence

Plans for the main studies were pushed before the test data was used, each test ran once, and bad results are
published too. Every number comes from a file in [`benchmarks/results/`](benchmarks/results).

| Question | Answer |
|:--|:--|
| Does a memory help a robot? | **Yes.** In seven real kitchens a simulated robot found 90.7 % of the things in time with its memory and 72.0 % without it (p = 0.016). This replay used plain arrays, not Vestige. A later check, with untouched things left in place, gave 18.5 points. [Report](docs/KITCHEN_RESULTS.md) |
| Does Vestige know how sure it can be? | **Better than every simple rule, for realistic eyes.** With fresh misses, and when half of them repeat, its error was lower than that of the best rival in 7 of 7 kitchens. With perfect eyes, or when all misses repeat, a simpler rule was better. [Report](docs/MEMORY_TEST_RESULTS.md) |
| Does it find more things than the best simple rule? | **No, about the same.** [Report](docs/MEMORY_TEST_RESULTS.md) |
| Do real detectors miss the same thing again? | **Yes.** About 40 % of misses last when the camera looks again from the same side. [Report](docs/NEW_VIEW.md) |
| Does its "gone" rule hold on a real robot's recordings? | **No.** In 2 of 15 and 4 of 12 checks (two detectors) a thing that was there was called gone. I allowed 10 %. So the ROS 2 node reports a belief and never decides for you. [Report](docs/ROBOT_RESULTS.md) |
| Has it driven a real robot? | **Not yet.** Real recordings, replayed. If you have a robot, [open an issue](https://github.com/daksh777f/Vestige/issues). |

All details and limits: [docs/EVIDENCE.md](docs/EVIDENCE.md).

## How it works

Vestige is a memory layer on top of [Qdrant](https://qdrant.tech), with an
in-process backend for zero-infra use. Three primitives make space and time
first-class:

### 1. Exact boxes in space and time

Position and time are indexed payload fields. A box and a time window become range conditions inside
the vector search, so the search only visits memories that match, and nothing at the border of a box
is lost.

```
    query(vector, box, window)
        → x_min ≤ x ≤ x_max, y …, z …, t_start ≤ t ≤ t_end   (indexed ranges)
        → nearest vectors among exactly those memories
```

Vestige started with a 4D Hilbert curve for this step. I measured it against plain ranges and it was
slower at every size, at the same recall ([docs/FILTER_STRATEGIES.md](docs/FILTER_STRATEGIES.md)), so
ranges are now the default. `spatial_index="hilbert"` still selects the curve.

### 2. Bounded storage that ages like memory

All raw states live in one **`loci_data`** collection and consolidated
summaries in one **`loci_summary`** collection, so the collection count stays
fixed however long you ingest. Epochs (default 5 s) are **logical**: the unit
of consolidation. Time-windowed queries use an
indexed `timestamp_ms` range filter. With a `ConsolidationPolicy`, old
episodes fold into per-scene summaries instead of being deleted: recent memory
stays sharp, old memory becomes gist, and storage stays bounded.

### 3. Predict-then-retrieve with novelty detection

One atomic call composes your world model with memory search and returns
analogs plus a **novelty score**:

```python
result = client.predict_and_retrieve(
    context_vector=current_embedding,
    predictor_fn=my_world_model,
    future_horizon_ms=2000,
    current_position=(0.5, 0.3, 0.8),
)
print(f"Novelty: {result.prediction_novelty:.2f}")
# 0.0 = "I've seen this before"
# 1.0 = "This is new territory"
```

By default this searches stored history for analogs of the predicted future.
Pass `search_time_window_ms=(start, end)` to restrict retrieval to an absolute
time range.

### Architecture

```
┌───────────────────────────────────────────────┐
│              Application Layer                │
│  VestigeClient / AsyncVestigeClient /         │
│  LocalVestigeClient                           │
│  insert · query · predict_and_retrieve        │
│  REST server · MCP server · CLI               │
├───────────────────────────────────────────────┤
│              Retrieval Layer                  │
│  predict.py : predict-then-retrieve + novelty │
│  funnel.py  : multi-scale coarse→fine search  │
├───────────────────────────────────────────────┤
│           Indexing & Routing Layer            │
│  spatial/  : box ranges, optional Hilbert     │
│  temporal/ : logical epochs: consolidation,   │
│              retention, decay scoring         │
├───────────────────────────────────────────────┤
│              Adapters Layer                   │
│  V-JEPA 2 · DreamerV3 · Generic numpy/torch   │
├───────────────────────────────────────────────┤
│              Storage Layer                    │
│  Qdrant : two bounded collections per tenant: │
│    loci_data (raw) + loci_summary (aged)      │
│  MemoryStore (in-process, no infra needed)    │
└───────────────────────────────────────────────┘
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design.

## Go further

| | |
|:--|:--|
| **Production** with Docker, REST and Qdrant, async client, world-model adapters | [docs/PRODUCTION.md](docs/PRODUCTION.md) |
| **Fleet of robots** that work offline and sync | [docs/EDGE_PLATFORM.md](docs/EDGE_PLATFORM.md) |
| **ROS 2** | [docs/ROS2.md](docs/ROS2.md) |
| **MCP server** for agents | [docs/MCP_SERVER.md](docs/MCP_SERVER.md) |
| **World models** (V-JEPA 2, DreamerV3) | [docs/WORLD_MODEL_INTEGRATION.md](docs/WORLD_MODEL_INTEGRATION.md) |
| **Speed**, and where Vestige is slow | [docs/PERFORMANCE.md](docs/PERFORMANCE.md) |
| **System design** | [ARCHITECTURE.md](ARCHITECTURE.md) |
| **Repeat the benchmarks** | [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md) |

## Contributing

The most useful things right now:

- a run on a **real robot**, with any detector
- your own memory rule in the [open memory test](benchmarks/memory_test/systems.py): four methods, then it meets the others
- a **LeRobot** dataset loader, and **Isaac Sim** or **Habitat** examples

```bash
git clone https://github.com/daksh777f/Vestige.git && cd Vestige
pip install -e ".[dev]"
pytest tests/ -v
ruff check vestige/ tests/ && ruff format --check vestige/ tests/ && mypy vestige/
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [ROADMAP.md](ROADMAP.md).

## The name

> A **vestige** is a trace that something leaves behind.

Vestige keeps such traces for machines. Every memory has a place and a time, and that is how you find it again.

<details>
<summary><b>Do you have code from when it was called LOCI?</b> It still works.</summary>

<br>

The first name came from the [method of loci](https://en.wikipedia.org/wiki/Method_of_loci), a 2,500-year-old way
to remember things by place.

| Old name | Today |
|:--|:--|
| `import loci` | still works |
| the command `loci` | still works |
| settings such as `LOCI_API_KEY` | still work |
| stored collections `loci_data` and `loci_summary` | keep their names, so old memories open as before |

</details>

## Cite it

Used Vestige in research? Please cite it. The **Cite this repository** button on GitHub gives you the same entry.

```bibtex
@software{vestige2026,
  title  = {Vestige: Spatial Memory for Physical AI},
  author = {Goel, Daksh},
  year   = {2026},
  url    = {https://github.com/daksh777f/Vestige}
}
```

## License

**Apache 2.0.** Copyright 2026 Daksh Goel.

| You want to | What to do |
|:--|:--|
| **Use it**, also in a commercial product | Go ahead. |
| **Share it**, or something built from it | Keep [LICENSE](LICENSE), [NOTICE](NOTICE) and the copyright lines at the top of the files. Say which files you changed. |
| **Show the credit** | Put the line below where your users find your other third-party notices. |

```text
Includes Vestige by Daksh Goel (https://github.com/daksh777f/Vestige), Apache License 2.0.
```

---

<p align="center">
  <b>Building for the physical world?</b><br>
  ⭐ Star the repo to follow along. It helps other robot builders find Vestige.
</p>
