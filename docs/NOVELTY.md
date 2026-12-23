# Vestige next to related work

This page compares what the projects describe in their papers and documentation. A ✗ means "not part
of that project's published description", not "impossible with it". Where I say I did not find
something, that is the result of a limited search, not proof that it does not exist. Speed and
accuracy statements refer to result files in `benchmarks/results/`.

## Comparison Table

| Capability | Vestige | SpatCode | TANNS | WorldMem | RA-DT |
|---|:---:|:---:|:---:|:---:|:---:|
| 4D Hilbert spatial bucketing | ✓ | ✗ | ✗ | ✗ | ✗ |
| Multi-resolution overlap | ✓ | soft | ✗ | ✗ | ✗ |
| Bounded temporal aging (raw → summary) | ✓ | ✗ | partial | ✗ | ✗ |
| Predict-then-retrieve | ✓ | ✗ | ✗ | ✗ | ✗ |
| Novelty detection score | ✓ | ✗ | ✗ | ✗ | ✗ |
| World model adapters | ✓ | ✗ | ✗ | ✗ | ✗ |
| Cross-session persistence | ✓ | ✗ | ✗ | ✗ | ✗ |

## Part by part

### 1. 4D Hilbert Spatial Bucketing

**What exists:** Traditional vector databases use independent float-range filters for each spatial dimension (x, y, z, t). This requires 3-4 separate filter conditions ANDed together, each traversing a separate index.

**What Vestige adds:** A single 4D Hilbert space-filling curve maps (x, y, z, t_normalized) to a single integer. Spatial queries become a single `MatchAny` filter on one indexed integer field instead of 3-4 independent range filters.

**Why it matters (measured):** The single-integer filter replaces O(n_dims) index traversals with one set-membership test — but this does **not** translate into a raw spatial speedup at the scales measured so far. On the checked-in benchmark (`benchmarks/results/latest.json`, N=1,000-10,000 against a live Qdrant, 512-dim), naive float-range filtering is 3.7-4.9x *faster* on pure tight-spatial queries (scenario A). Where the Hilbert pre-filter pays off is in combination with temporal filtering: on tight spatial + temporal queries (scenario C), Vestige is ~2x faster than naive Qdrant at N=10,000 (22.6ms vs 44.9ms p50) at 0.99 recall@10. The honest value proposition is the combined spatiotemporal query path — plus predict-then-retrieve and the zero-infrastructure in-memory mode — not spatial filtering in isolation.

### 2. Multi-Resolution Overlap

**What exists:** SpatCode (WWW 2026) uses RoPE-style soft encoding that embeds coordinates directly into the embedding space for fuzzy/semantic spatial matching. Hard-filtering approaches (including naive Hilbert bucketing) suffer from boundary recall degradation.

**What Vestige adds:** Points are encoded at three Hilbert resolutions (p=4, 8, 12). Queries use an integer Hilbert pre-filter with overlap_factor (default 1.2 = 20% expansion), then apply exact coordinate post-filtering. The default query path starts at the coarsest resolution, while `adaptive=True` can promote denser regions to finer stored resolutions.

**Why it matters:** The exact filter decides, so results respect the box you asked for. SpatCode makes a different trade: soft matching instead of exact boundaries. On Qdrant Edge the integer filter gave no speed benefit over plain range filters at the same recall ([FILTER_STRATEGIES.md](FILTER_STRATEGIES.md)), so the Edge store does not use it.

### 3. Bounded Temporal Storage with Episodic-to-Semantic Aging

**What exists:** TANNS (ICDE 2025) manages timestamps within a single graph structure with internal filtering. Standard vector databases use a single collection with timestamp range filters and no memory-aging semantics.

**What Vestige adds:** All raw states live in one payload-indexed `loci_data` collection; time-windowed queries use an indexed `timestamp_ms` range filter. Epochs are a logical unit of aging: when a raw epoch leaves the configured raw window, consolidation folds it into per-scene centroid summaries in a companion `loci_summary` collection, and retention purges expired raw points with cutoff-based deletes. Queries search raw and summary data together (concurrently in the async client), so old data stays findable at reduced fidelity while storage stays bounded.

**Why it matters:** Enables a fixed storage budget over unbounded ingest (the flight-recorder property), cross-session persistence, and multi-agent memory sharing. TANNS addresses a different problem: fast search under time filters.

### 4. Predict-Then-Retrieve

**What exists:** HyDE (ACL 2023) generates hypothetical documents for retrieval. I did not find a memory layer that offers the same step for world-model states.

**What Vestige adds:** An atomic pipeline: (1) call user's world model predictor to generate a predicted future-state embedding, (2) retrieve historical states matching that prediction, optionally constrained by spatial bounds or an explicit time window, (3) compute a combined similarity score, (4) return a prediction_novelty score.

**Why it matters:** A robot can ask "Have I seen a situation like what I'm about to encounter?" before acting. Whether this improves a robot's decisions is not yet measured.

### 5. Novelty Detection Score

**What exists:** Distance to the nearest stored example is a standard novelty measure. Any vector database returns the similarity it can be computed from.

**What Vestige adds:** `prediction_novelty ∈ [0, 1]` returned with every predict-then-retrieve call: 1 minus the best cosine similarity. 0.0 = "I've seen this before" (strong historical match). 1.0 = "This is new territory" (no historical analog).

**Why it matters:** An agent can treat familiar and unfamiliar situations differently. The number is not calibrated: it is not a probability, and a useful cut-off depends on the embedding model.

### 6. World Model Adapters

**What exists:** World models ship their own data formats. Connecting one to a database is left to the user.

**What Vestige adds:** Adapters for V-JEPA 2 (Meta FAIR), DreamerV3 (Hafner et al.), and generic numpy/torch models. Each adapter handles the specific output format and maps it to Vestige's WorldState schema.

**Why it matters:** Less glue code to write for these models.

### 7. Cross-Session Persistence

**What exists:** WorldMem and RA-DT operate within single episodes. TANNS maintains a single temporal graph.

**What Vestige adds:** A shared persistent store where data from different sessions, agents, or time periods coexists, partitioned logically by `scene_id` and indexed time rather than physically. Causal chains (prev_state_id / next_state_id) link within sessions; cross-session queries retrieve across the whole store with indexed time-range filters.

**Why it matters:** Enables multi-agent systems where agents share a common spatial memory. A fleet of robots can contribute to and query from the same Vestige instance.
