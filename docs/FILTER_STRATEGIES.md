# Filter strategies: pre-registered results

This page reports the experiments registered in `docs/PREREGISTRATION.md`. Every number here is
copied from a result file in `benchmarks/results/`, produced by `benchmarks/filter_strategies.py`
at commit `2f13fb2` (200k: `6384cc0`, see Caveats). Seeds 0 to 4 (the registered test seeds); 1,000 queries per seed; mean ± 95%
interval over seeds; recall@10 is measured against brute force.

| Data | Label | Result file |
|---|---|---|
| D2: TUM RGB-D Pioneer, 8,485 stored frames, CLIP ViT-B/32 | real robot data, retrieval only (not question answering) | [`filter_strategies_real.md`](../benchmarks/results/filter_strategies_real.md) |
| D1 at N = 20,000 | synthetic | [`filter_strategies_synthetic_20k.md`](../benchmarks/results/filter_strategies_synthetic_20k.md) |
| D1 at N = 200,000 | synthetic | [`filter_strategies_synthetic_200k.md`](../benchmarks/results/filter_strategies_synthetic_200k.md) |
| D1 at N = 1,000,000 | synthetic | not attempted: see below |

## Verdicts

| Hypothesis | D2 (real) | D1, 20k (synthetic) | D1, 200k (synthetic) | Verdict |
|---|---|---|---|---|
| H1: per-axis union (S5, k = 5) recall@10 < 0.50 at selectivity ≤ 5% | 0.051 ± 0.004 | 0.301 ± 0.007 | 0.269 ± 0.002 | supported on all three |
| H2: post-filter (S4, K = 100) recall@10 < 0.90 at selectivity ≤ 5% | 0.090 ± 0.017 | 0.039 ± 0.002 | 0.028 ± 0.002 | supported on all three |
| H3: S1 and S2 recall@10 ≥ 0.99 in every selectivity bucket | lowest bucket 0.9788 for both (> 20% bucket: 0.979 ± 0.011) | 1.0 for both | lowest bucket 0.9836 for both (1-5% bucket: 0.984 ± 0.005) | **falsified on D2 and at 200k** |
| H4: S1/S2 ratio of median latency (two-sided) | 25.046 ± 2.487 | 17.590 ± 1.493 | 17.637 ± 1.840 | S1 slower on all three |
| H5: Hilbert buckets add speed (H4 interval below 1 at some N) | n/a (D1 only) | interval above 1 | interval above 1 | **falsified at every measured N** |

### H3 is falsified on real data and at 200k

On D2, both S1 (Vestige as shipped) and S2 (range filters only) return 0.979 ± 0.011 of the true top-10
when more than 20% of the stored frames match the box and window. The registered threshold is 0.99,
so H3 fails. Interpretation, not tested here: S1 and S2 score exactly the same, which points at the
shared vector search rather than at the filter. With a broad filter Qdrant searches the HNSW graph,
which is approximate; with a narrow filter it can score the matching points exactly. Consecutive
frames at about 17 Hz are near-duplicates, so some misses may be near ties. A tie-tolerant check on
the exploratory seeds 200 to 204 would separate the two; it has not been run. At 200k the same
pattern appears one bucket lower: S1 and S2 both return 0.984 ± 0.005 when 1 to 5% of the points match.

### H5: the Hilbert path is slower, not faster

On all three S1 is slower than S2 at the same recall: median 17.612 ± 3.388 ms against
0.702 ± 0.095 ms on D2, 8.648 ± 2.646 ms against 0.487 ± 0.107 ms at 20k, and 12.383 ± 4.491 ms
against 0.706 ± 0.282 ms at 200k. S1's time includes computing the Hilbert buckets in
Python and sending them as a `MatchAny` list, which is how the engine ships. H5 is therefore falsified at every measured N, and the registered commitment
applies: route spatial queries through native range filters. That code change was made later, in
0.4.0: ranges are the default in every client. This page describes the engine before it.

### What the pattern used by other robot memory systems costs

The per-axis union (S5) stands for systems that retrieve by vector, position and time separately
and combine the lists. Even with a perfect combiner and k = 50 per axis, it returns 0.439 ± 0.013 of
the true top-10 on D2, 0.719 ± 0.013 at 20k and 0.636 ± 0.011 at 200k.
Post-filtering an unfiltered top-1000 (S4) returns 0.682 ± 0.007 on D2, 0.197 ± 0.014 at 20k and
0.135 ± 0.018 at 200k. A filtered search (S1, S2) returns 0.997 ± 0.002 on D2, 1.000 ± 0.000 at 20k and 0.998 ± 0.001 at 200k.

### Caveats

* Some buckets hold a single query: the D2 bucket below 0.1% (n = 1) and the 20k bucket 5 to 20%
  (n = 1). Their cells have no interval and carry little weight.
* The 200k run shared the machine with tests and linters during seed 0, so that seed's latencies may
  be inflated. The S1/S2 ratio is computed within each seed.
* The 200k run started at commit `6384cc0`. Commit `698d3a6`, which only adds type annotations to
  `vestige/spatial/sightline.py`, was made while it ran and is the one its result file records.
* S5 finds position and time neighbours with a NumPy scan, so its latency is not comparable.
* All latencies are from one laptop (Intel64 Family 6 Model 140, 8 logical CPUs, 8.3 GB RAM, Windows 11); see each result file.
* The harness's "uncommitted changes" check ran `git status` with paths relative to the wrong
  directory, so it could not detect changes. The code was unchanged from `2f13fb2` during these runs;
  the check is fixed in a later commit of this pull request.

### Why 1,000,000 was not attempted

The registered generator builds the vectors as float64: 1,000,000 × 384 × 8 bytes is about 3.1 GB,
plus a 1.5 GB float32 copy, plus Qdrant's own copy and HNSW graph, on a machine with 7.7 GB of RAM.
Memory pressure earlier grew the Windows page file, which takes disk space the run cannot give back,
against the 40 GB disk floor. Section 8 of the pre-registration allows a scale that does not fit to
be reported as not measured; this one was not attempted rather than measured to fail.
