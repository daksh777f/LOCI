# Filter strategies: synthetic, N = 20,000

**Synthetic data.** Simulated robot trajectories; vectors from landmark classes.
Pre-registered in `docs/PREREGISTRATION.md`. Seeds [0, 1, 2, 3, 4]; 1000 queries per seed; mean ± 95% interval over seeds. Recall@10 is against brute force.
Index state: 20,000 of 20,000 vectors in HNSW (0 means Qdrant Edge searched by exact scan).

## Recall@10 by selectivity

| strategy | all | <0.1% | 0.1-1% | 1-5% | 5-20% | >20% |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 | n/a |
| S2 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 | n/a |
| S3 | 0.997 ± 0.002 | 0.999 ± 0.001 | 0.998 ± 0.002 | 0.987 ± 0.010 | 1.000 | n/a |
| S4_K10 | 0.004 ± 0.001 | 0.001 ± 0.001 | 0.002 ± 0.001 | 0.021 ± 0.005 | 0.100 | n/a |
| S4_K100 | 0.040 ± 0.002 | 0.007 ± 0.003 | 0.027 ± 0.004 | 0.205 ± 0.031 | 1.000 | n/a |
| S4_K1000 | 0.197 ± 0.014 | 0.058 ± 0.015 | 0.193 ± 0.027 | 0.695 ± 0.061 | 1.000 | n/a |
| S5_k5 | 0.301 ± 0.007 | 0.566 ± 0.017 | 0.142 ± 0.005 | 0.025 ± 0.005 | 0.100 | n/a |
| S5_k50 | 0.719 ± 0.013 | 0.953 ± 0.006 | 0.646 ± 0.014 | 0.198 ± 0.022 | 1.000 | n/a |

Queries per selectivity bucket (all seeds): <0.1%: 2041, 0.1-1%: 2370, 1-5%: 588, 5-20%: 1, >20%: 0. Empty queries excluded per seed: [0, 0, 0, 0, 0].

## Latency (ms, this machine)

| strategy | p50 | p95 |
|---|---:|---:|
| S1 | 8.648 ± 2.646 | 32.388 ± 11.197 |
| S2 | 0.487 ± 0.107 | 1.653 ± 1.188 |
| S3 | 22.084 ± 7.399 | 89.670 ± 31.432 |
| S4_K10 | 0.801 ± 0.163 | 2.640 ± 2.045 |
| S4_K100 | 0.743 ± 0.188 | 2.421 ± 1.478 |
| S4_K1000 | 2.378 ± 0.610 | 6.828 ± 3.546 |
| S5_k5 (position and time neighbours by NumPy scan; not comparable) | 1.901 ± 0.591 | 5.712 ± 3.413 |
| S5_k50 (position and time neighbours by NumPy scan; not comparable) | 1.958 ± 0.610 | 5.860 ± 3.567 |

## Pre-registered hypotheses

* H1 (S5 k=5 recall@10, selectivity ≤ 5%, supported if < 0.50): 0.301 ± 0.007
* H2 (S4 K=100 recall@10, selectivity ≤ 5%, supported if < 0.90): 0.039 ± 0.002
* H3 (lowest bucket mean recall@10, supported if ≥ 0.99 for both): S1 1.0, S2 1.0
* H4/H5 (S1/S2 median-latency ratio; H5 supported only if the interval lies below 1): 17.590 ± 1.493

## Build

| seed | points | ingest s | optimize s | indexed |
|---|---:|---:|---:|---:|
| 0 | 20,000 | 6.6 | 11.3 | 20,000 |
| 1 | 20,000 | 8.2 | 10.2 | 20,000 |
| 2 | 20,000 | 8.1 | 10.6 | 20,000 |
| 3 | 20,000 | 3.4 | 6.2 | 20,000 |
| 4 | 20,000 | 4.1 | 6.2 | 20,000 |

Provenance: commit `2f13fb28f4`, Python 3.12.7, qdrant-edge-py 0.9.0, NumPy 2.5.5, Intel64 Family 6 Model 140 Stepping 2, GenuineIntel, 8 logical CPUs, 8.3 GB RAM, Windows-11-10.0.26300-SP0.
