# Filter strategies: pre-registered results

This page reports the experiments registered in `docs/PREREGISTRATION.md`. Every number here is
copied from a result file in `benchmarks/results/`, produced by `benchmarks/filter_strategies.py`
at commit `2f13fb2`. Seeds 0 to 4 (the registered test seeds); 1,000 queries per seed; mean ± 95%
interval over seeds; recall@10 is measured against brute force.

| Data | Label | Result file |
|---|---|---|
| D2: TUM RGB-D Pioneer, 8,485 stored frames, CLIP ViT-B/32 | real robot data, retrieval only (not question answering) | [`filter_strategies_real.md`](../benchmarks/results/filter_strategies_real.md) |
| D1 at N = 20,000 | synthetic | [`filter_strategies_synthetic_20k.md`](../benchmarks/results/filter_strategies_synthetic_20k.md) |
| D1 at N = 200,000 | synthetic | not yet measured (run stopped before the first seed finished; to be re-run) |
| D1 at N = 1,000,000 | synthetic | not attempted: see below |

## Verdicts

| Hypothesis | D2 (real) | D1, 20k (synthetic) | Verdict so far |
|---|---|---|---|
| H1: per-axis union (S5, k = 5) recall@10 < 0.50 at selectivity ≤ 5% | 0.051 ± 0.004 | 0.301 ± 0.007 | supported on both |
| H2: post-filter (S4, K = 100) recall@10 < 0.90 at selectivity ≤ 5% | 0.090 ± 0.017 | 0.039 ± 0.002 | supported on both |
| H3: S1 and S2 recall@10 ≥ 0.99 in every selectivity bucket | lowest bucket 0.9788 for both (> 20% bucket: 0.979 ± 0.011) | 1.0 for both | **falsified on D2** |
| H4: S1/S2 ratio of median latency (two-sided) | 25.046 ± 2.487 | 17.590 ± 1.493 | S1 slower on both |
| H5: Hilbert buckets add speed (H4 interval below 1 at some N) | n/a (D1 only) | interval above 1 | not supported at 20k; final verdict waits for 200k |

### H3 is falsified on real data

On D2, both S1 (LOCI as shipped) and S2 (range filters only) return 0.979 ± 0.011 of the true top-10
when more than 20% of the stored frames match the box and window. The registered threshold is 0.99,
so H3 fails. Interpretation, not tested here: S1 and S2 score exactly the same, which points at the
shared vector search rather than at the filter. With a broad filter Qdrant searches the HNSW graph,
which is approximate; with a narrow filter it can score the matching points exactly. Consecutive
frames at about 17 Hz are near-duplicates, so some misses may be near ties. A tie-tolerant check on
the exploratory seeds 200 to 204 would separate the two; it has not been run.

### H5: the Hilbert path is slower, not faster

On both datasets S1 is slower than S2 at the same recall: median 17.612 ± 3.388 ms against
0.702 ± 0.095 ms on D2, and 8.648 ± 2.646 ms against 0.487 ± 0.107 ms at 20k. S1's time includes
computing the Hilbert buckets in Python and sending them as a `MatchAny` list, which is how the
engine ships. If the 200k run agrees, H5 is falsified at every measured N, and the registered
commitment applies: route spatial queries through native range filters.

### What the pattern used by other robot memory systems costs

The per-axis union (S5) stands for systems that retrieve by vector, position and time separately
and combine the lists. Even with a perfect combiner and k = 50 per axis, it returns 0.439 ± 0.013 of
the true top-10 on D2 and 0.719 ± 0.013 at 20k. Post-filtering an unfiltered top-1000 (S4) returns
0.682 ± 0.007 on D2 and 0.197 ± 0.014 at 20k. A filtered search (S1, S2) returns 0.997 ± 0.002 on
D2 and 1.000 ± 0.000 at 20k.

### Caveats

* Some buckets hold a single query: the D2 bucket below 0.1% (n = 1) and the 20k bucket 5 to 20%
  (n = 1). Their cells have no interval and carry little weight.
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
