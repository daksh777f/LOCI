# Benchmarks: what is measured, what is not

This page states every claim Vestige makes with numbers, how each number was produced, what it does not
show, and how to reproduce it. Every number links to a result file produced by a script in this repo.

## Summary of claims and their strength

| Claim | Evidence | Strength |
|:--|:--|:--|
| The 4D index returns exactly the memories inside a box and time window | Brute-force comparison, 8 seeds, 20,000 states each | Strong for synthetic trajectories. Not yet tested on real robot logs |
| Place and time filters help retrieval | Class precision@10 of 88.5% vs 1.2% to 66.8% for post-filtered vector search | Strong on synthetic data. Depends on the synthetic world's structure |
| Text retrieval works on real paraphrases | STS-B, MSRP, SICK test sets, all-MiniLM-L6-v2 | Moderate. Real embedder, public labels, but says nothing about place or time |
| Hybrid fusion improves on dense retrieval | Not supported: dense and hybrid intervals overlap | Negative result |
| Answer gate separates answerable from unanswerable | ROC-AUC 0.966 ± 0.005 | Moderate. One embedder, one dataset family |
| Edge sync sends little and loses nothing | `make verify` (12 checks) | Moderate. Synthetic ground truth, end-to-end crash test |
| Speed | `benchmark_retrieval.py` | Speed only. Random data, one machine. Not re-measured in this revision |

## 1. Spatiotemporal accuracy (`benchmarks/spatiotemporal_accuracy.py`)

**Question.** When a robot asks for "what I saw inside this 3D box during this time window", does Vestige
return the right memories?

**World.** 20 episodes of a robot walking a smooth path through the unit cube. A map has 120 landmarks,
each with one of 12 classes. At every 100 ms step the robot logs the class of its nearest landmark.

**Why it is not circular.** An observation vector is the class prototype plus Gaussian noise. It is never
computed from position or time. Place and time reach the data only through where the robot walked. Ground
truth is brute force over every stored state.

**Queries.** Each query anchors on a random stored state and builds a box (half-width 0.05, 0.10 or 0.25)
and a window (2 s, 12 s or 3 h). The target class is one actually seen inside that region, so the correct
answer set is never empty. Windows are tagged by whether they fit inside one 5-second epoch or cross epoch
boundaries, because a boundary is where bugs hide.

**Metrics.** (1) Set recall and precision: ask for every match, compare to the exact set; no vectors
involved. (2) Top-10 recall: overlap with the exact top 10 by cosine similarity. (3) Class precision@10:
fraction of the returned top 10 whose true class is the class asked for.

**Baselines.** `oracle` (exact filter then exact top 10, the ceiling), `post-filter k` (fetch the k nearest
vectors anywhere, then discard those outside the box or window, which is what a plain vector database
without a spatial index does), and `chance` (1 / 12).

**Statistics.** Eight seeds, each a new world. Intervals are 95% Student-t across seeds, because queries
inside one world are correlated.

**Result** ([table](../benchmarks/results/spatiotemporal_accuracy.md), [json](../benchmarks/results/spatiotemporal_accuracy.json)).
Set recall 100%, set precision 100%, top-10 recall 100%. Class precision@10 88.5 ± 1.9%, identical to the
oracle. Post-filtered vector search: 1.2 ± 0.2% (k=10), 10.5 ± 1.1% (k=100), 66.8 ± 1.5% (k=1000).

**Limits of this result.**
* The index matches the oracle by construction of the test: both use the same exact filter. The test shows
  the index loses nothing; it does not show the filter helps on real data.
* The post-filter baselines are weak: a real system would pair a vector database with indexed numeric
  payload fields on x, y, z and t. That stronger baseline is not yet measured.
* Latency in the same file is machine-dependent (this run: 32.7 ms mean top-10 on a Windows laptop).

**A bug this benchmark found.** `LocalVestigeClient.query` fetched 3 times the requested hits, then dropped
those outside the exact box. The Hilbert cover is a superset of the box, so the nearest hits were often
outside it, and about 1 query in 8 silently returned fewer than the true top 10 (patch author's before-fix
measurement: top-10 recall 92.8%). The fix widens a truncated, under-filled search. Regression test:
`tests/test_local_client.py::TestExactFilterRecall`. The before-fix result file is not committed here,
because it must be regenerated on the old code.

**Known gap.** `vestige/client.py` and `vestige/async_client.py` (the Qdrant Server clients) contain the same
fixed 3x over-fetch and are not yet fixed or tested against a live server.

## 2. Text retrieval (`benchmarks/edge_real_eval.py`)

**Data.** STS-B test (1,379 pairs), MSRP test (1,725), SICK test (4,927). Public, human-labelled, fetched
from pinned URLs and checked by SHA-256.

**Task.** Each human-confirmed paraphrase pair is a query and its one correct answer, hidden among every
other sentence in the three datasets (9,225 unique sentences). Half the queries have their answer removed,
to test the answer gate.

**Embedder.** `sentence-transformers/all-MiniLM-L6-v2` through fastembed. Sanity check passed: STS-B
Spearman 0.82 (published about 0.82), SICK 0.771.

**Result** ([md](../benchmarks/results/edge_real_eval.md), [json](../benchmarks/results/edge_real_eval.json)),
mean ± 95% interval over 5 query samples:

| mode | recall@1 | recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 (Qdrant Edge sparse) | 0.894 ± 0.007 | 0.971 ± 0.011 | 0.921 ± 0.007 |
| dense | 0.911 ± 0.015 | 0.994 ± 0.006 | 0.943 ± 0.011 |
| hybrid RRF | 0.908 ± 0.010 | 0.994 ± 0.004 | 0.941 ± 0.008 |

Hybrid minus BM25, paired by seed: recall@1 +0.013 ± 0.009, recall@10 +0.022 ± 0.012. Answer-gate ROC-AUC
0.966 ± 0.005; at threshold 0.5 the gate answers 13.4% of unanswerable questions. Median latency: BM25
1.27 ms, dense 1.81 ms, hybrid 3.37 ms (single run, one machine).

**Negative result.** Reciprocal-rank fusion does not improve on the dense model alone. The two are within
noise (overlapping 95% intervals), and fusion has the higher median latency (3.37 ms against 1.81 ms). BM25 alone reaches recall@10 0.971, so keyword search is
a strong baseline on this data. RRF weights were not tuned; if tuned, tune on a dev split of the queries
and report the test split once.

**Not shown.** Anything about place or time. The timestamps in this test are sequence numbers.

**Earlier stand-in run.** A hashed bag-of-words embedder gave hybrid recall@10 0.988 ± 0.007, BM25
0.971 ± 0.011, and hybrid recall@1 0.777 ± 0.025 against BM25 0.894 ± 0.007 (fusion loses 0.117 ± 0.023 at recall@1). That is a keyword-overlap baseline, kept as `edge_real_eval_standin.md` with a warning
banner. It is not a semantic result.

**Ambiguity.** SICK contains many near-identical sentences. A near-paraphrase that is not the labelled
answer counts as a miss, so recall is slightly understated.

**Platform note.** On Windows the disk-footprint figure is apparent file size, not allocated blocks (the stand-in run reports 515 MB for the same shard that
uses about 69 MB allocated on Linux), so footprint figures are not comparable across platforms.

## 3. Speed (`benchmarks/benchmark_retrieval.py`)

Random vectors and random positions, in-memory backend, one process, one machine. Latency only. The
README table was produced on a different machine than this revision; it has not been re-measured here.

## 4. Edge platform checks (`benchmarks/edge_verify.py`)

Twelve checks on synthetic ground truth: bytes sent, events kept, conflict detection, crash recovery.
`make verify` re-measures them and fails if any check fails.

## What would make the evidence publication-grade

1. A real-data spatiotemporal task with poses, timestamps and labels (for example nuScenes, KITTI or an
   egocentric video set). Embed with a public vision model. Define ground truth from dataset labels,
   never from the index.
2. A strong baseline: a vector database with indexed numeric payload fields x, y, z, t and range filters,
   compared at equal recall on latency, memory and build time at 20k, 200k and 1M states.
3. Stress tests and ablations: noise, class count, store size, revisit rate; remove the Hilbert cover,
   time filter and consolidation in turn.
4. Same over-fetch fix and tests for the Qdrant Server clients, run against a live server.
5. A pre-registration file committed before items 1 to 4 run. Publish negative results.

## Reproduce

```bash
make eval-spatial     # section 1, several minutes, synthetic
make eval-real        # section 2, downloads all-MiniLM-L6-v2
make eval             # section 2 with the stand-in embedder (labelled as such)
python benchmarks/benchmark_retrieval.py   # section 3
make verify           # section 4
```
