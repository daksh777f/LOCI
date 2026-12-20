# Pre-registration: filter strategies for spatiotemporal robot memory

Registered: 2026-12-20, before any of the experiments below were run. The git commit that adds this
file is the registration timestamp. Any change after that commit is listed in the deviation log at
the end, with the date and the reason. Context and motivation: [RESEARCH_DIRECTION.md](RESEARCH_DIRECTION.md).

## 1. Question

For a query "top-10 memories nearest to vector q, inside 3D box B, inside time window W", how many
of the true top-10 does each retrieval strategy return, and how fast? The true top-10 is computed by
brute force.

## 2. Data

| Id | Source | Size | Vectors | Label in every result |
|---|---|---|---|---|
| D1 | Synthetic robot trajectories from `benchmarks/spatiotemporal_accuracy.py` (landmark map, class vector plus noise) | N = 20,000, 200,000, 1,000,000 | 384-dim | synthetic |
| D2 | TUM RGB-D, Freiburg 2 Pioneer robot sequences `pioneer_360`, `pioneer_slam`, `pioneer_slam2`, `pioneer_slam3` (CC BY 4.0) | every RGB frame with a ground-truth pose within 20 ms (about 13,700 frames) | CLIP ViT-B/32 image embeddings, 512-dim (fastembed ONNX) | real robot data |

D2 uses each frame's ground-truth position (x, y, z) and its recorded timestamp. The four sequences
keep their real timestamps, so they form four sessions in one environment. Every 50th frame is held
out of the index and used only as an image query.

Images are deleted after embedding. Only the embeddings, poses and timestamps are kept.

## 3. Queries

Each query is a vector, a box and a time window.

* **Vector.** On D1, a landmark-class vector plus noise, as in the existing benchmark. On D2, half
  the queries use a held-out frame's image embedding. The other half use the CLIP text embedding of
  one phrase from this fixed list, chosen uniformly: "a chair", "a desk", "a door", "a person",
  "a computer monitor", "a cardboard box", "a window", "a plant", "a table", "a shelf",
  "a trash can", "a bag", "a whiteboard", "a corridor", "a wall", "a cable on the floor",
  "a robot", "a lamp", "stairs", "a poster".
* **Box.** Centred on the position of a memory drawn uniformly at random. Horizontal half-width
  drawn from {0.25, 0.5, 1, 2, 4} m on D2 and from the existing small/medium/large sizes on D1.
  The box spans the full z range.
* **Window.** Centred on that memory's timestamp. Width drawn from {10 s, 60 s, one session, all
  data} on D2 and from the existing short/medium/long widths on D1.
* 1,000 queries per seed. Queries whose box and window contain no memory are counted and excluded
  from recall. Queries with fewer than 10 matching memories are scored against all of them.

Every query records its selectivity: the fraction of memories inside B and W. Results are reported
in selectivity buckets: below 0.1%, 0.1 to 1%, 1 to 5%, 5 to 20%, above 20%.

## 4. Strategies

All strategies except S0 run on the same Qdrant Edge shard, with the same HNSW settings and the same
vectors, in one process.

| Id | Strategy | What it stands for |
|---|---|---|
| S0 | Brute force: exact filter, then exact distances (NumPy) | ground truth |
| S1 | LOCI as shipped: Hilbert-bucket `MatchAny` plus x, y, z, t range conditions inside the Qdrant filter, exact check, widen-and-retry | the current engine |
| S2 | Range only: x, y, z, t `Range` conditions on indexed payload fields | strongest database baseline |
| S3 | Hilbert only: bucket `MatchAny`, exact check on the client, widen-and-retry | ablation of S1 |
| S4 | Post-filter: unfiltered vector top-K, then the exact box and window filter. K in {10, 100, 1000} | the eMEM pattern |
| S5 | Per-axis union: top-k by vector, plus the k memories nearest the box centre, plus the k memories nearest the window centre. Keep those inside B and W, rank by vector score. k in {5, 50} | the ReMEmbR, RAVEN and STAR pattern, with a perfect combiner |

S5 is generous to per-axis systems. It assumes the combining LLM keeps every relevant candidate and
ranks it perfectly. A real agent can only do worse with the same retrieval calls.

## 5. Measurements

* **Primary:** recall@10 against S0.
* **Secondary:** median and 95th-percentile query latency (warm, after 50 untimed queries), ingest
  throughput, store size on disk, peak process memory.
* Every result file records the git commit, seeds, Python and package versions (`qdrant-edge-py`,
  `numpy`, `fastembed`), CPU model, RAM, OS and embedder.

## 6. Hypotheses

| Id | Statement | Data | Supported if | Falsified if |
|---|---|---|---|---|
| H1 | Per-axis retrieval misses most correct memories on selective compound queries | D2 | S5 (k=5) mean recall@10 < 0.50 for queries with selectivity ≤ 5% | ≥ 0.50 |
| H2 | Post-filtering with a 10x over-fetch misses correct memories on selective queries | D2 | S4 (K=100) mean recall@10 < 0.90 for selectivity ≤ 5% | ≥ 0.90 |
| H3 | S1 and S2 return the true top-10 | D1, D2 | mean recall@10 ≥ 0.99 in every selectivity bucket, for both | < 0.99 in any bucket |
| H4 | No predicted winner between S1 and S2 on latency | D1 at each N, D2 | reported as the S1/S2 ratio of median latency with a 95% interval | (two-sided; no direction) |
| H5 | Hilbert buckets add speed on top of native range filters | D1 at each N | the H4 interval lies entirely below 1 at some N | the interval includes or exceeds 1 at every N |

**Commitment on H5.** If H5 is falsified, LOCI will route spatial queries through range filters by
default, and the README will say that Hilbert bucketing gave no measured speed benefit on Qdrant
Edge.

## 7. Analysis

* Seeds 0 to 4 are test seeds. Each seed draws new D1 data and new queries; on D2 each seed draws
  new queries.
* The statistics are the mean and a 95% Student-t interval with the seed as the unit (n = 5).
  Comparisons between strategies use paired differences per seed.
* Engineering parameters are fixed now and not changed after test results are seen: Hilbert
  resolutions as in `loci/`, over-fetch 3x growing 4x per retry, store-default HNSW settings, k = 10.
  Seeds 100 to 102 are a development set, used only to debug the harness.
* Any parameter change after test results are seen is reported as exploratory and re-run on new
  seeds 200 to 204.

## 8. Reporting

* Every strategy, scale and hypothesis is reported, including the ones that fail.
* A scale that does not fit on the test machine (7.7 GB RAM, 40 GB disk floor) is reported as
  "not measured" with the reason. It is not dropped silently.
* D1 results are labelled synthetic. D2 results are labelled real robot data, retrieval only: they
  are not a question-answering result.

## 9. Deviation log

| Date | Change | Reason |
|---|---|---|
| 2026-12-20 | D2 holds 8,659 frames with a pose (1,225 + 2,872 + 2,074 + 2,488), not "about 13,700". 144 frames had no ground-truth pose within 20 ms and were dropped. Archive hashes and counts: `benchmarks/results/tum_embed_manifest.json`. | The archives store RGB at about 17 Hz, not 30 Hz as assumed when registering. Recorded after embedding and before any retrieval experiment ran. |
