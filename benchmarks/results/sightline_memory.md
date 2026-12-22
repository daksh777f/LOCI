# Sightline memory: pioneer_slam2

**Real robot data, geometry only.** TUM RGB-D; ground truth is dense depth. Pre-registered in
`docs/SIGHTLINE_PREREGISTRATION.md`. 1,629 frames; seeds [0, 1, 2, 3, 4]; 500 queries per seed; mean ± 95% interval over query seeds.

| strategy | F1 | false-look rate | miss rate | seen-fraction error |
|---|---:|---:|---:|---:|
| V0 | 0.001 ± 0.001 | 0.030 ± 0.016 | 0.897 ± 0.023 | n/a |
| V1 | 0.236 ± 0.013 | 0.845 ± 0.032 | 0.000 ± 0.000 | n/a |
| V2 | 0.729 ± 0.016 | 0.361 ± 0.031 | 0.000 ± 0.000 | 0.211 ± 0.013 |
| V3 | 0.833 ± 0.019 | 0.082 ± 0.018 | 0.012 ± 0.004 | 0.071 ± 0.006 |

Queries that some frame looked at, per seed: [269, 281, 270, 258, 288] of 500.
Parameters from pioneer_360: R = 6.0 m, M = 5.0 m, percentile 75.0, tolerance 0.2 m.

* Paired F1 difference V3 - V2: 0.105 ± 0.006
* Paired false-look difference V2 - V3: 0.279 ± 0.027
* V-H1: supported
* V-H2: NOT supported
* V-H3: supported
* V-H4: NOT supported

Provenance: commit `74adc5138a`, Python 3.12.7, NumPy 2.5.5, Windows-11-10.0.26300-SP0.
