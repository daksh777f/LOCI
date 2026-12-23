# Filter strategies: synthetic, N = 200,000

**Synthetic data.** Simulated robot trajectories; vectors from landmark classes.
Pre-registered in `docs/PREREGISTRATION.md`. Seeds [0, 1, 2, 3, 4]; 1000 queries per seed; mean ± 95% interval over seeds. Recall@10 is against brute force.
Index state: 200,000 of 200,000 vectors in HNSW (0 means Qdrant Edge searched by exact scan).

## Recall@10 by selectivity

| strategy | all | <0.1% | 0.1-1% | 1-5% | 5-20% | >20% |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 0.998 ± 0.001 | 1.000 ± 0.000 | 0.997 ± 0.004 | 0.984 ± 0.005 | n/a | n/a |
| S2 | 0.998 ± 0.001 | 1.000 ± 0.000 | 0.997 ± 0.004 | 0.984 ± 0.005 | n/a | n/a |
| S3 | 0.990 ± 0.001 | 1.000 ± 0.000 | 0.967 ± 0.007 | 0.958 ± 0.011 | n/a | n/a |
| S4_K10 | 0.003 ± 0.000 | 0.000 ± 0.000 | 0.004 ± 0.001 | 0.018 ± 0.004 | n/a | n/a |
| S4_K100 | 0.028 ± 0.002 | 0.002 ± 0.001 | 0.037 ± 0.011 | 0.193 ± 0.016 | n/a | n/a |
| S4_K1000 | 0.135 ± 0.018 | 0.015 ± 0.002 | 0.274 ± 0.063 | 0.721 ± 0.052 | n/a | n/a |
| S5_k5 | 0.269 ± 0.002 | 0.368 ± 0.006 | 0.011 ± 0.004 | 0.008 ± 0.002 | n/a | n/a |
| S5_k50 | 0.636 ± 0.011 | 0.855 ± 0.007 | 0.050 ± 0.011 | 0.107 ± 0.007 | n/a | n/a |

Queries per selectivity bucket (all seeds): <0.1%: 3607, 0.1-1%: 862, 1-5%: 531, 5-20%: 0, >20%: 0. Empty queries excluded per seed: [0, 0, 0, 0, 0].

## Latency (ms, this machine)

| strategy | p50 | p95 |
|---|---:|---:|
| S1 | 12.383 ± 4.491 | 41.285 ± 19.595 |
| S2 | 0.706 ± 0.282 | 5.545 ± 2.755 |
| S3 | 284.314 ± 94.196 | 931.186 ± 308.083 |
| S4_K10 | 2.116 ± 0.360 | 5.178 ± 2.799 |
| S4_K100 | 1.980 ± 0.368 | 5.153 ± 2.939 |
| S4_K1000 | 10.864 ± 2.513 | 24.719 ± 13.282 |
| S5_k5 (position and time neighbours by NumPy scan; not comparable) | 18.479 ± 5.228 | 45.010 ± 24.978 |
| S5_k50 (position and time neighbours by NumPy scan; not comparable) | 18.980 ± 5.426 | 46.491 ± 26.277 |

## Pre-registered hypotheses

* H1 (S5 k=5 recall@10, selectivity ≤ 5%, supported if < 0.50): 0.269 ± 0.002
* H2 (S4 K=100 recall@10, selectivity ≤ 5%, supported if < 0.90): 0.028 ± 0.002
* H3 (lowest bucket mean recall@10, supported if ≥ 0.99 for both): S1 0.9836, S2 0.9836
* H4/H5 (S1/S2 median-latency ratio; H5 supported only if the interval lies below 1): 17.637 ± 1.840

## Build

| seed | points | ingest s | optimize s | indexed |
|---|---:|---:|---:|---:|
| 0 | 200,000 | 71.9 | 247.9 | 200,000 |
| 1 | 200,000 | 34.7 | 165.7 | 200,000 |
| 2 | 200,000 | 37.5 | 182.9 | 200,000 |
| 3 | 200,000 | 73.3 | 195.7 | 200,000 |
| 4 | 200,000 | 73.2 | 211.2 | 200,000 |

Provenance: commit `698d3a6bd8`, Python 3.12.7, qdrant-edge-py 0.9.0, NumPy 2.5.5, Intel64 Family 6 Model 140 Stepping 2, GenuineIntel, 8 logical CPUs, 8.3 GB RAM, Windows-11-10.0.26300-SP0.
