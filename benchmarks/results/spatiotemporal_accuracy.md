# Spatiotemporal accuracy (synthetic, brute-force ground truth)

8 seeds, 20,000 states per world, 25 queries per cell per seed, 12 classes, dim 64, observation noise 1.0.
Values are percent, mean ± 95 % Student-t interval across seeds.

| region | set recall | set precision | top-10 recall | class P@10 index | oracle | post-filter k=10 | k=100 | k=1000 | chance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| box=large,window=long | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |  94.8 ± 1.8 |  94.8 ± 1.8 |   2.8 ± 0.7 |  29.3 ± 4.0 |  90.0 ± 3.5 |   8.3 ± 0.0 |
| box=large,window=medium | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |  82.8 ± 5.9 |  82.8 ± 5.9 |   0.9 ± 0.5 |  10.2 ± 1.7 |  63.9 ± 6.2 |   8.3 ± 0.0 |
| box=large,window=short | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |  80.5 ± 3.7 |  80.5 ± 3.7 |   0.9 ± 0.4 |   5.5 ± 0.9 |  54.9 ± 2.7 |   8.3 ± 0.0 |
| box=medium,window=long | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |  89.7 ± 2.3 |  89.7 ± 2.3 |   1.4 ± 0.8 |  12.1 ± 4.8 |  77.0 ± 3.3 |   8.3 ± 0.0 |
| box=medium,window=medium | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |  86.8 ± 4.3 |  86.8 ± 4.3 |   0.9 ± 0.5 |   9.3 ± 2.1 |  67.5 ± 4.3 |   8.3 ± 0.0 |
| box=medium,window=short | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |  81.5 ± 4.9 |  81.5 ± 4.9 |   0.7 ± 0.4 |   5.0 ± 0.9 |  53.4 ± 4.4 |   8.3 ± 0.0 |
| box=small,window=long | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |  93.5 ± 3.0 |  93.5 ± 3.0 |   1.1 ± 0.6 |   8.8 ± 1.8 |  67.9 ± 5.8 |   8.3 ± 0.0 |
| box=small,window=medium | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |  92.8 ± 4.8 |  92.8 ± 4.8 |   1.0 ± 0.3 |   7.6 ± 1.5 |  65.0 ± 4.9 |   8.3 ± 0.0 |
| box=small,window=short | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |  94.2 ± 4.2 |  94.2 ± 4.2 |   0.9 ± 0.6 |   6.8 ± 1.0 |  61.4 ± 4.4 |   8.3 ± 0.0 |
| ALL queries | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |  88.5 ± 1.9 |  88.5 ± 1.9 |   1.2 ± 0.2 |  10.5 ± 1.1 |  66.8 ± 1.5 |   8.3 ± 0.0 |
| ALL queries, window inside one epoch | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |  86.0 ± 1.9 |  86.0 ± 1.9 |   0.7 ± 0.2 |   5.5 ± 0.9 |  56.8 ± 2.3 |   8.3 ± 0.0 |
| ALL queries, window spans several epochs | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |  89.1 ± 2.1 |  89.1 ± 2.1 |   1.3 ± 0.2 |  11.7 ± 1.2 |  69.3 ± 1.9 |   8.3 ± 0.0 |

## Top-10 query latency (ms, in-memory backend, one process)

| region | mean ± 95 % CI | candidates in region |
|---|---:|---:|
| box=large,window=long | 42.1 ± 6.1 | 189 |
| box=large,window=medium | 31.6 ± 6.3 | 41 |
| box=large,window=short | 28.7 ± 5.9 | 18 |
| box=medium,window=long | 42.8 ± 8.4 | 35 |
| box=medium,window=medium | 25.7 ± 4.9 | 21 |
| box=medium,window=short | 24.5 ± 4.6 | 13 |
| box=small,window=long | 48.4 ± 8.4 | 20 |
| box=small,window=medium | 28.0 ± 4.1 | 16 |
| box=small,window=short | 22.6 ± 3.3 | 13 |
| ALL queries | 32.7 ± 4.6 | 41 |
| ALL queries, window inside one epoch | 24.8 ± 4.4 | 15 |
| ALL queries, window spans several epochs | 34.7 ± 4.7 | 47 |

## Share of queries whose window crosses an epoch boundary

| region | share |
|---|---:|
| box=large,window=long | 100% |
| box=large,window=medium | 100% |
| box=large,window=short | 39% |
| box=medium,window=long | 100% |
| box=medium,window=medium | 100% |
| box=medium,window=short | 44% |
| box=small,window=long | 100% |
| box=small,window=medium | 100% |
| box=small,window=short | 33% |
| ALL queries | 80% |
| ALL queries, window inside one epoch | 0% |
| ALL queries, window spans several epochs | 100% |
