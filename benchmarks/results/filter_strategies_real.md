# Filter strategies: real, N = 8,485

**Real robot data, retrieval only (not a question-answering result).** TUM RGB-D Pioneer sequences, CLIP ViT-B/32 image embeddings.
Pre-registered in `docs/PREREGISTRATION.md`. Seeds [0, 1, 2, 3, 4]; 1000 queries per seed; mean ± 95% interval over seeds. Recall@10 is against brute force.
Index state: 8,485 of 8,485 vectors in HNSW (0 means Qdrant Edge searched by exact scan).

## Recall@10 by selectivity

| strategy | all | <0.1% | 0.1-1% | 1-5% | 5-20% | >20% |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 0.997 ± 0.002 | 1.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.979 ± 0.011 |
| S2 | 0.997 ± 0.002 | 1.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.979 ± 0.011 |
| S3 | 0.993 ± 0.002 | 1.000 | 1.000 ± 0.000 | 0.999 ± 0.000 | 0.990 ± 0.006 | 0.971 ± 0.011 |
| S4_K10 | 0.113 ± 0.007 | 0.000 | 0.007 ± 0.008 | 0.021 ± 0.010 | 0.114 ± 0.012 | 0.542 ± 0.034 |
| S4_K100 | 0.255 ± 0.009 | 0.000 | 0.031 ± 0.023 | 0.110 ± 0.017 | 0.364 ± 0.015 | 0.804 ± 0.038 |
| S4_K1000 | 0.682 ± 0.007 | 0.000 | 0.271 ± 0.032 | 0.597 ± 0.029 | 0.926 ± 0.016 | 1.000 ± 0.000 |
| S5_k5 | 0.086 ± 0.003 | 1.000 | 0.102 ± 0.007 | 0.034 ± 0.005 | 0.067 ± 0.005 | 0.278 ± 0.021 |
| S5_k50 | 0.439 ± 0.013 | 1.000 | 0.788 ± 0.025 | 0.294 ± 0.024 | 0.319 ± 0.018 | 0.744 ± 0.028 |

Queries per selectivity bucket (all seeds): <0.1%: 1, 0.1-1%: 773, 1-5%: 2329, 5-20%: 1209, >20%: 688. Empty queries excluded per seed: [0, 0, 0, 0, 0].

## Latency (ms, this machine)

| strategy | p50 | p95 |
|---|---:|---:|
| S1 | 17.612 ± 3.388 | 118.441 ± 42.427 |
| S2 | 0.702 ± 0.095 | 3.139 ± 2.763 |
| S3 | 24.575 ± 3.881 | 246.590 ± 51.037 |
| S4_K10 | 0.663 ± 0.064 | 2.474 ± 2.343 |
| S4_K100 | 0.655 ± 0.087 | 2.291 ± 1.795 |
| S4_K1000 | 3.030 ± 0.386 | 8.415 ± 6.991 |
| S5_k5 (position and time neighbours by NumPy scan; not comparable) | 1.272 ± 0.216 | 3.885 ± 3.213 |
| S5_k50 (position and time neighbours by NumPy scan; not comparable) | 1.294 ± 0.241 | 4.551 ± 4.474 |

## Pre-registered hypotheses

* H1 (S5 k=5 recall@10, selectivity ≤ 5%, supported if < 0.50): 0.051 ± 0.004
* H2 (S4 K=100 recall@10, selectivity ≤ 5%, supported if < 0.90): 0.090 ± 0.017
* H3 (lowest bucket mean recall@10, supported if ≥ 0.99 for both): S1 0.9788, S2 0.9788
* H4/H5 (S1/S2 median-latency ratio; H5 supported only if the interval lies below 1): 25.046 ± 2.487

## Build

| seed | points | ingest s | optimize s | indexed |
|---|---:|---:|---:|---:|
| 0 | 8,485 | 3.2 | 6.2 | 8,485 |
| 1 | 8,485 | 30.1 | 32.8 | 8,485 |
| 2 | 8,485 | 1.9 | 7.7 | 8,485 |
| 3 | 8,485 | 1.5 | 5.1 | 8,485 |
| 4 | 8,485 | 1.7 | 6.1 | 8,485 |

Provenance: commit `2f13fb28f4`, Python 3.12.7, qdrant-edge-py 0.9.0, NumPy 2.5.5, Intel64 Family 6 Model 140 Stepping 2, GenuineIntel, 8 logical CPUs, 8.3 GB RAM, Windows-11-10.0.26300-SP0.
