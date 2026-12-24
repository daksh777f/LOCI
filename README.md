<p align="center">
  <img src="https://raw.githubusercontent.com/daksh777f/Vestige/main/docs/assets/vestige-banner.png" alt="Vestige: spatial memory for Physical AI" width="100%">
</p>

<p align="center">
  <b>Spatial memory for Physical AI.</b><br>
  Robots, drones and world models remember <i>what</i> they saw, <i>where</i> and <i>when</i>, and notice what's new.
</p>

<p align="center">
  <a href="https://github.com/daksh777f/Vestige/actions/workflows/ci.yml"><img src="https://github.com/daksh777f/Vestige/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green.svg" alt="License: Apache 2.0"></a>
  <a href="docs/MCP_SERVER.md"><img src="https://img.shields.io/badge/MCP-server-8A2BE2" alt="MCP server"></a>
  <a href="https://github.com/daksh777f/Vestige/stargazers"><img src="https://img.shields.io/github/stars/daksh777f/Vestige?style=social" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#run-the-demo">Demo</a> ·
  <a href="#mcp-server-spatial-memory-for-agents">MCP server</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="ARCHITECTURE.md">Architecture</a> ·
  <a href="ROADMAP.md">Roadmap</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/daksh777f/Vestige/main/docs/assets/vestige-demo.gif" alt="A simulated warehouse robot builds spatial memory while it patrols, then answers place-and-time and similarity queries" width="100%">
  <br>
  <sub>A warehouse robot builds memory as it patrols, then answers <i>"what happened in this aisle?"</i> and <i>"where have I seen this before?"</i> Runs locally in about 30 seconds: <a href="#run-the-demo">run the demo</a>.</sub>
</p>

---

## New: Vestige Edge, an offline-first memory and intelligence platform (Qdrant Edge)

> **A robot's memory is a place and a moment, so deciding what to send, what is a duplicate and
> what is a conflict are geometric questions. Only surprise crosses the wire.**

Every robot keeps its own searchable [Qdrant Edge](https://qdrant.tech/edge/) shards, works fully
offline, decides on the device what is worth syncing, and gets fleet knowledge pushed back down.
Devices run as **separate processes** (or machines) syncing over HTTP to a cloud that can be a
**Qdrant Server**. A live inspector shows every Qdrant call the fleet makes.

<p align="center">
  <img src="docs/assets/edge-mission-control.png" alt="Mission control: fleet with process devices, map, Qdrant Edge inspector" width="95%">
</p>

```bash
make setup     # no Docker, no Qdrant Server, no API key
make fleet     # mission control + 2 edge-device processes at http://127.0.0.1:8765
make verify    # 12 checks on synthetic ground truth, fails loudly
make eval      # public human-labelled datasets (STS-B, MSRP, SICK), SHA-256 pinned
make eval-real     # same, with all-MiniLM-L6-v2 (downloads the model)
make eval-spatial  # spatiotemporal accuracy vs brute force (synthetic, minutes)
```

| Measured | Result | Data |
|:--|:--|:--|
| **Spatiotemporal correctness.** Top-10 recall vs brute force for "memories inside this 3D box and time window" (8 seeds, 20,000 states each, 9 box and window sizes) | **100%** top-10 recall, **100%** set recall and precision. Class precision@10 **88.5 ± 1.9%**, equal to the exact oracle. A plain vector search with a post-filter reaches 1.2% (k=10) to 66.8% (k=1000). Chance: 8.3%. [result](benchmarks/results/spatiotemporal_accuracy.md) | synthetic, brute-force ground truth |
| Text paraphrase retrieval on Qdrant Edge: 495 queries among 9,225 unique sentences from the STS-B, MSRP and SICK test sets (5 query samples) | all-MiniLM-L6-v2: dense recall@1 0.911 ± 0.015, recall@10 0.994 ± 0.006. BM25 alone: 0.894 ± 0.007 and 0.971 ± 0.011. Hybrid: 0.908 ± 0.010 and 0.994 ± 0.004. [result](benchmarks/results/edge_real_eval.md) | public, human-labelled, real embedder (STS-B Spearman 0.82) |
| Answer gate: answerable vs unanswerable questions (same data) | ROC-AUC 0.966 ± 0.005; at threshold 0.5 answers 13.4% of unanswerable questions (reported, not hidden) | public, human-labelled, real embedder |
| Bytes sent vs sending everything / events kept | **14.7%** / **100%** (place-blind dedupe: 88%) | synthetic ground truth |
| Device process crash (`kill -9`) mid-outage | restart, backlog delivered, nothing lost | end-to-end test |
| Conflict engine on labelled pairs | 80 / 80 | synthetic ground truth |

**What these numbers do and do not show.**

* The text rows measure paraphrase retrieval on text. They say nothing about place or time.
* Fusion does not beat the dense model alone: hybrid and dense are within noise at recall@1 and
  recall@10 (their 95% intervals overlap). Hybrid beats
  BM25 by +0.013 ± 0.009 at recall@1 and +0.022 ± 0.012 at recall@10. Its median latency is 3.37 ms, against 1.81 ms for dense (first query sample).
* BM25 alone already reaches recall@10 0.971. Keyword search is a strong baseline on this data.
* The spatiotemporal row is a controlled test on synthetic trajectories. It shows the index returns exactly
  what a brute-force scan returns. It does not show accuracy on a real robot or real video.
* The earlier "recall@10 0.988" figure came from a lexical hashed stand-in embedder, not a language model.
  That run is kept as `edge_real_eval_standin.md` and is labelled as a keyword baseline.
* Methods, baselines, seeds and limitations: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Read the [platform guide](docs/EDGE_PLATFORM.md) (goal-by-goal mapping, Qdrant features,
data honesty, **known limitations**), the [demo script](docs/DEMO_SCRIPT.md), or watch the
[2-minute recording](docs/assets/edge-demo.webm).

The rest of this README covers the underlying Vestige spatiotemporal memory engine.

---

## Does a memory help a robot? A test on seven real kitchens

I replayed 32 hours of real people working in seven kitchens (HD-EPIC) with a simulated robot. It was
told what the person needs 12 seconds ahead. **With its memory it found 90.7 % of the things in time.
With that memory taken away, and nothing else changed, it found 72.0 %** (averages over the kitchens,
10,122 pick-ups in all). Memory helped in all seven kitchens (p = 0.016, plan registered first, one run).

What did not work is in the report too: a learned rule for looking around was not clearly better than a
simple clock, and knowing habits added little to the last place seen.

**The next step fixed the robot. Learning then had a small lead, not yet confirmed.** A robot that breaks off idle walks,
watches the person and opens each place once found 96.2 % instead of 90.0 %. With only 4 seconds of notice,
a policy that learned where the next need will be found 57.5 % and a simple rule chosen in advance 56.6 %.
The policy was ahead in all seven kitchens, but the lead depends on which simple rule it meets, and this is a
second use of the same kitchens. New homes must confirm it. **A later check made that lead weaker:** things that
nobody moved had vanished from the replay, and with them left in place the lead is 0.7 points, in six of seven
kitchens (p = 0.062). The gains of the memory (18.5 points) and of the better robot (6.0) stay. The replays use plain arrays, not Vestige:
[docs/AHEAD_RESULTS.md](docs/AHEAD_RESULTS.md).

The robot, its travel and its perfect eyes are simulated. All numbers and limits of the first study:
[docs/KITCHEN_RESULTS.md](docs/KITCHEN_RESULTS.md).

**What if the eyes make mistakes?** Vestige can now store "I looked, and it was not there":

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

I gave this and other memories the same day, robot and faulty eyes. With 12 % of things missed at random, storing looks
and "somebody took it" together found 1.7 points more in time than the old Vestige (6 of 7 kitchens). With perfect
eyes, or when the same misses always repeat, it found slightly fewer (0.2 to 0.6 points). It is **not** better at
finding things than the best simple rule. The robot and its eyes are simulated:
[docs/MEMORY_TEST_RESULTS.md](docs/MEMORY_TEST_RESULTS.md).

How often do real misses repeat? I measured two detectors in 70 scanned rooms: about 40 % of the misses last when the
camera looks again from the same side a few seconds later. Whether another angle helps is not settled:
[docs/NEW_VIEW.md](docs/NEW_VIEW.md).

## When may a memory say "it was not there"?

A memory that detected no chair may have seen an empty corner, may never have looked there, or may have
missed the chair. I tested on 40 real room scans (ARKitScenes, recorded by hand, not by a robot) with
two object detectors. The plan was [registered](docs/ABSENCE_PREREGISTRATION.md) before the test rooms
were downloaded, and the test ran once.

![Predicted and observed misses](benchmarks/results/absence_misses.svg)

* **Many looks do not multiply.** Take the objects that D-FINE should almost never miss, judged by
  multiplying the misses per frame. The product predicts 0.6 % missed; 7.6 % were. Forgiving every
  misplaced or neighbouring box still leaves 3.0 %. OWL-ViT: 1.0 % predicted, 12.0 % and 5.7 % missed.
* **How much was seen decides.** Of the places with the object, D-FINE had no detection for it in 40.8 %
  when it saw 5 to 25 % of the place, and in 0.9 % when it saw at least 75 % (computed after the
  registered test).
* **My own rule is not measurably better than a published idea** (ECROM's evidence term) that also knows
  how common each class is, so the library uses a simpler form of that one.

`vestige.spatial.absence` answers *yes*, *no* or *cannot say*, with a threshold that keeps wrong Nos below a
target on average over rooms (of the places with the object, the share that get a No). The average does
not protect each class: all results and limits are in
[docs/ABSENCE_RESULTS.md](docs/ABSENCE_RESULTS.md).

I then tested the simplest rule from that study on recordings of a real robot, with the limit fixed
before. It failed: [docs/ROBOT_RESULTS.md](docs/ROBOT_RESULTS.md).

```python
from vestige.spatial.absence import AbsenceRule, LowScoreEvidence, choose_threshold

# Labelled places: class, best detector score there, share seen, was it there, floor area in m2
evidence = LowScoreEvidence.fit(label, top_score, seen, present, area)
# Other labelled rooms, not the ones above
s = evidence(label2, top_score2, seen2, area2)
rule = AbsenceRule(evidence, choose_threshold(s, present2, room2, target=0.1), detection=0.4)

rule.answer("chair", top_score=0.05, seen_fraction=0.8, area_m2=1.0)  # Answer.NO or CANNOT_SAY
```

## Why Vestige?

Physical AI runs on memory. A robot that forgets where it saw the pallet, a
drone that can't tell what changed since yesterday's flight, a world model with
no record of the futures it has already lived through: each of them needs to
remember **what** it perceived, **where**, and **when**.

Vector databases store the *what*. Vestige stores all three, indexes them
together, and answers the questions embodied systems actually ask:

| The question | The Vestige call |
|:--|:--|
| *"Where did I last see the red toolbox?"* | `query(vector)` returns the matching memory with its `(x, y, z, t)` |
| *"What happened in aisle 3 in the last 10 minutes?"* | `query(vector, spatial_bounds=..., time_window_ms=...)` |
| *"Is what I'm about to see new?"* | `predict_and_retrieve(...)`, which returns a **novelty score** in `[0, 1]` |
| *"How did I get here?"* | `get_trajectory(...)` / `get_causal_context(...)` |

|  | Plain vector DB | LLM agent memory | **Vestige** |
|:--|:--|:--|:--|
| Built for | any embedding | chat and text facts | **sensor and world-model embeddings in space and time** |
| `(x, y, z, t)` as a first-class index | payload filters you wire up yourself | not applicable | **indexed ranges inside the vector search** |
| Space + time + similarity in one call | DIY | not applicable | **one `query(...)`** |
| "Is this new?" | not built in | not built in | **novelty score** (1 − best similarity) |
| Trajectories and causal links | not built in | not built in | **built in** |
| Memory that ages gracefully | TTL / delete | varies | **episodic → summary consolidation, bounded storage** |
| Infra needed to try it | a server | varies | **none** (in-process), or Qdrant for production |

## Quick start

No server, no Docker, no GPU:

```bash
pip install git+https://github.com/daksh777f/Vestige.git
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
[Production setup](#production-setup)).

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

## MCP server: spatial memory for agents

Vestige ships a [Model Context Protocol](https://modelcontextprotocol.io) server,
so Claude Desktop, Claude Code, or any MCP client gets five tools:
`remember`, `recall`, `novelty`, `trajectory`, and `memory_stats`.

```bash
pip install "vestige-robotics[mcp] @ git+https://github.com/daksh777f/Vestige.git"
claude mcp add vestige-memory --env VESTIGE_MCP_MODE=local -- vestige-mcp
```

Backends: `local` (in-memory), `qdrant` (persistent), or `cloud`. See
[docs/MCP_SERVER.md](docs/MCP_SERVER.md) for Claude Desktop config, the env
table, the tool reference, and agent recipes.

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
│  VestigeClient / AsyncVestigeClient / LocalVestigeClient│
│  insert · query · predict_and_retrieve        │
│  REST server · MCP server · CLI               │
├───────────────────────────────────────────────┤
│              Retrieval Layer                  │
│  predict.py — predict-then-retrieve + novelty │
│  funnel.py  — multi-scale coarse→fine search  │
├───────────────────────────────────────────────┤
│           Indexing & Routing Layer            │
│  spatial/  — box ranges, optional Hilbert     │
│  temporal/ — logical epochs: consolidation,   │
│              retention, decay scoring         │
├───────────────────────────────────────────────┤
│              Adapters Layer                   │
│  V-JEPA 2 · DreamerV3 · Generic numpy/torch  │
├───────────────────────────────────────────────┤
│              Storage Layer                    │
│  Qdrant — two bounded collections per tenant: │
│    loci_data (raw) + loci_summary (aged)      │
│  MemoryStore (in-process, no infra needed)    │
└───────────────────────────────────────────────┘
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design.

## Production setup

### Docker (REST API + Qdrant)

```bash
docker compose up
```

This starts the Vestige REST API on `http://localhost:8000` (interactive docs at
`/docs`) and Qdrant on `http://localhost:6333`, with Qdrant data persisted in
a named volume.

```bash
# Health check
curl http://localhost:8000/health

# Insert a world state. The vector length must match the server's
# VESTIGE_VECTOR_SIZE (512 in docker-compose.yml). Wrong-length vectors are
# rejected with HTTP 422, so the payload is generated rather than hand-typed:
python3 -c 'import json; print(json.dumps({
    "x": 0.5, "y": 0.3, "z": 0.8,
    "timestamp_ms": 1700000000000,
    "vector": [0.1] * 512,
    "scene_id": "s1"}))' \
  | curl -X POST http://localhost:8000/insert \
      -H 'Content-Type: application/json' -d @-

# Query by vector similarity. Spatial bounds and the time window are optional;
# omit them to search everything:
python3 -c 'import json; print(json.dumps({
    "vector": [0.1] * 512,
    "x_min": 0.0, "x_max": 1.0, "y_min": 0.0, "y_max": 1.0,
    "z_min": 0.0, "z_max": 1.0,
    "limit": 10}))' \
  | curl -X POST http://localhost:8000/query \
      -H 'Content-Type: application/json' -d @-
```

### Python client on Qdrant

```bash
pip install git+https://github.com/daksh777f/Vestige.git
docker run -p 6333:6333 qdrant/qdrant
```

```python
from vestige import VestigeClient, WorldState

client = VestigeClient(
    "http://localhost:6333",
    vector_size=512,
    epoch_size_ms=5000,
    distance="cosine",
)

# Insert world states
state = WorldState(
    x=0.5, y=0.3, z=0.8,
    timestamp_ms=1700000000000,
    vector=[0.1] * 512,
    scene_id="warehouse_sim",
    scale_level="patch",
)
state_id = client.insert(state)

# Batch insert (one bulk Qdrant upsert)
ids = client.insert_batch(states)

# Spatiotemporal query with overlap factor
results = client.query(
    vector=query_embedding,
    spatial_bounds={"x_min": 0.2, "x_max": 0.8,
                    "y_min": 0.0, "y_max": 1.0,
                    "z_min": 0.0, "z_max": 1.0},
    time_window_ms=(start_ms, end_ms),
    limit=10,
    overlap_factor=1.2,  # 20% expanded search for boundary recall
)

# Predict-then-retrieve with novelty scoring
result = client.predict_and_retrieve(
    context_vector=current_embedding,
    predictor_fn=my_world_model,
    future_horizon_ms=2000,
    current_position=(0.5, 0.3, 0.8),
)

# Trajectory reconstruction via scroll API
trajectory = client.get_trajectory(state_id, steps_back=20, steps_forward=20)

# Episodic context window
context = client.get_causal_context(state_id, window_ms=5000)
```

Upgrading a deployment created before the bounded two-collection layout? Run
`vestige migrate-layout --qdrant-url http://localhost:6333` once (see
[CHANGELOG.md](CHANGELOG.md); this was a breaking storage-layout change).

### Async API (concurrent data + summary searches)

```python
from vestige import AsyncVestigeClient

async with AsyncVestigeClient(
    "http://localhost:6333",
    vector_size=512,
    distance="cosine",
) as client:
    await client.insert(state)
    results = await client.query(vector=query_embedding, limit=10)
```

### World-model adapters

```python
from vestige.adapters.vjepa2 import VJEPA2Adapter
from vestige.adapters.dreamer import DreamerV3Adapter
from vestige.adapters.generic import GenericAdapter

# V-JEPA 2
adapter = VJEPA2Adapter()
states = adapter.batch_clip_to_states(clip_output, ts, scene_id)

# DreamerV3
adapter = DreamerV3Adapter()
ws = adapter.rssm_to_world_state(h_t, z_t, position, ts, scene_id)

# Generic numpy/torch
adapter = GenericAdapter(expected_dim=512)
ws = adapter.from_numpy(embedding, position, ts, scene_id)
```

See [docs/WORLD_MODEL_INTEGRATION.md](docs/WORLD_MODEL_INTEGRATION.md) for
integration guides.

## Performance

I publish what I measure, including where Vestige loses.

**The table below describes the engine before the 0.4.0 repairs**, which changed box search, inserts
and recency ranking. Old and new code, measured side by side:
[docs/ENGINE_REPAIR.md](docs/ENGINE_REPAIR.md). The numbers in the table come
straight from `benchmarks/results/retrieval_latest.json` (in-memory
`LocalVestigeClient` backend, 128-dim vectors, 500 queries per scenario, seed 42,
Apple Silicon / arm64, Python 3.14). Latency depends heavily on query type:
**label-filtered retrieval (a `scene_id` keyword filter with no spatial or
temporal bounds, the demo path) runs at ~78µs p50 at N=100**, while spatial
bounding-box queries are dominated by the exact geometric post-filter and take
tens to hundreds of milliseconds at these dataset sizes.

| N objects | Query type | P50 | P99 |
|--:|:--|--:|--:|
| 100 | Label-filtered (`scene_id` keyword, no spatial/temporal bounds) | 78µs | 101µs |
| 100 | Vector-only ANN | 195µs | 252µs |
| 100 | Spatial + temporal window | 40.0ms | 43.6ms |
| 100 | Spatial bounding box | 97.5ms | 108.0ms |
| 1,000 | Label-filtered | 479µs | 524µs |
| 1,000 | Vector-only ANN | 1.67ms | 1.92ms |
| 1,000 | Spatial + temporal window | 297ms | 309ms |
| 1,000 | Spatial bounding box | 580ms | 636ms |

Adding a temporal window to a spatial query roughly halves its cost through
indexed time-range filtering (40.0ms vs 97.5ms p50 at N=100), but the exact
spatial post-filter dominates spatial query time in the pure-Python in-memory
backend. Accelerating that path is the motivation for the optional native Rust
primitives in `vestige-core/`.

Insert throughput: **~60,000-67,000 states/s** (in-memory backend, 128-dim vectors).

```bash
python benchmarks/benchmark_retrieval.py          # retrieval benchmark on your hardware
python benchmarks/world_model_harness.py --quick  # world-model proof harness
python benchmarks/vs_naive_qdrant.py              # Vestige vs naive Qdrant (in-memory)
QDRANT_URL=http://localhost:6333 python benchmarks/vs_naive_qdrant.py  # against a live server
```

Results are written to `benchmarks/results/` and printed as markdown tables.
See [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md) for the
replication guide and [RFC-0001](docs/RFC-0001-memory-for-world-models.md) for
the design.

<details>
<summary><b>How does Vestige compare to SpatCode and TANNS?</b></summary>

**SpatCode** (WWW 2026, arXiv 2601.09530) encodes coordinates into the
embedding space for soft/fuzzy retrieval via RoPE-style positional encoding.
Vestige uses indexed ranges for **exact geometric range queries** with
deterministic behavior. Use SpatCode when semantic proximity matters (e.g.
"find images taken near this location"). Use Vestige when physical boundaries
matter (e.g. "find all observations within this 3D bounding box in the last 5
seconds").

**TANNS** (ICDE 2025) builds a single graph managing all timestamps internally
with a Timestamp Graph structure. Vestige uses payload-indexed time filtering over
a bounded raw + summary collection pair, with episodic-to-semantic
consolidation as data ages. Use TANNS for single-session temporal ANN where all
data fits in one graph. Use Vestige when you need cross-session persistence,
multi-agent memory sharing, bounded-storage memory aging, or
predict-then-retrieve.

More in [docs/NOVELTY.md](docs/NOVELTY.md).
</details>

## Roadmap and contributing

Vestige is young, and the most useful contributions right now are **integrations
with the tools physical-AI builders already use**:

- a **ROS 2** node that turns odometry + camera embeddings into Vestige memories
- a **LeRobot** dataset loader and policy-memory example
- **NVIDIA Isaac Sim** and **Habitat** examples with real embeddings
- a **world-model memory benchmark** ([RFC-0001](docs/RFC-0001-memory-for-world-models.md) R3)

Pick one up, open an issue to discuss it, or see
[CONTRIBUTING.md](CONTRIBUTING.md) and [ROADMAP.md](ROADMAP.md).

```bash
git clone https://github.com/daksh777f/Vestige.git
cd Vestige
pip install -e ".[dev]"
pytest tests/ -v

# Linting & formatting (must pass in CI)
ruff check vestige/ tests/
ruff format --check vestige/ tests/
mypy vestige/
```

## Why "Vestige"?

A vestige is a trace that something leaves behind. That is what this project
keeps for machines: every memory has a place and a time, and that address is how
you find it again.

The project started under the name LOCI, after the
[method of loci](https://en.wikipedia.org/wiki/Method_of_loci), the 2,500-year-old
memory-palace technique. Code written for that name keeps working: `import loci`, the
command `loci` and settings such as `LOCI_API_KEY` still do what they did. The names of
stored collections (`loci_data`, `loci_summary`) stay, so existing memories open as before.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): system design
- [docs/MCP_SERVER.md](docs/MCP_SERVER.md): MCP server reference
- [docs/WORLD_MODEL_INTEGRATION.md](docs/WORLD_MODEL_INTEGRATION.md): world-model integration guides
- [docs/NOVELTY.md](docs/NOVELTY.md): Vestige next to related work
- [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md): benchmark replication guide
- [docs/RFC-0001-memory-for-world-models.md](docs/RFC-0001-memory-for-world-models.md): strategic direction

## Citation

If Vestige helps your research, please cite it (GitHub's **"Cite this
repository"** button uses [CITATION.cff](CITATION.cff)):

```bibtex
@software{vestige2026,
  title  = {Vestige: Spatial Memory for Physical AI},
  author = {Goel, Daksh},
  year   = {2026},
  url    = {https://github.com/daksh777f/Vestige}
}
```

## License

Apache 2.0, Copyright 2026 Daksh Goel. If you redistribute Vestige or something built from it, the
license asks you to keep its copyright notices and the attribution in [NOTICE](NOTICE). If you use it
in research, please cite it as above.

**Using Vestige in your project?** Keep `LICENSE`, `NOTICE` and the copyright lines at the top of the
files, and show the credit where your users find your other third-party notices:

> Includes Vestige by Daksh Goel (https://github.com/daksh777f/Vestige), Apache License 2.0.

If you're building for the physical world, **⭐ star the repo** to follow
along. It genuinely helps other robotics and world-model builders find Vestige.
