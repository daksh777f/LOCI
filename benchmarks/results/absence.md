# Absence study: all tables

Written by `python -m benchmarks.absence.report` from `absence.json` (commit `b8b5f0f`). 30 calibration rooms, 40 test rooms. 4,614 present and 24,999 empty queries at least 5 % seen; 5,575 present and 49,667 empty queries were hardly seen, where every rule answers Cannot say.

Intervals are 95 %, from resampling rooms. All numbers are percentages; differences are in percentage points.

## Ours (`soft_evidence`) minus each rival, mean of the two detectors

| Rival | Useful No at 5 % wrong No |  | Useful No at 10 % wrong No |  |
|---|---|---|---|---|
| `class_only` | +5.9 [+4.3, +13.0] | ours better | +4.0 [+2.5, +10.9] | ours better |
| `learned_coverage` | +3.0 [+0.7, +5.7] | ours better | +0.6 [-0.7, +2.4] | no difference shown |
| `score_times_opportunity` | +10.1 [+7.3, +13.9] | ours better | +11.0 [+8.6, +14.1] | ours better |
| `score_and_class` | +6.4 [+5.0, +9.8] | ours better | +3.4 [+1.8, +4.9] | ours better |
| `score_opportunity_and_class` | +1.0 [-0.9, +4.3] | no difference shown | +1.0 [-0.7, +2.3] | no difference shown |
| `coverage_veto` | +9.3 [+6.4, +14.3] | ours better | +16.6 [+12.7, +21.4] | ours better |
| `seen` | +14.9 [+11.3, +18.9] | ours better | +15.2 [+11.5, +18.2] | ours better |
| `looks` | +22.2 [+19.1, +27.7] | ours better | +19.1 [+16.6, +24.9] | ours better |
| `best_look` | +17.6 [+13.1, +21.9] | ours better | +14.1 [+11.0, +19.0] | ours better |
| `free` | +17.9 [+14.0, +22.2] | ours better | +17.7 [+13.7, +21.1] | ours better |
| `coverage_x_detector` | +13.4 [+9.1, +18.0] | ours better | +12.9 [+9.7, +17.1] | ours better |
| `independent_looks` | +11.3 [+8.4, +15.0] | ours better | +13.0 [+10.4, +15.6] | ours better |
| `dependent_looks` | +12.9 [+9.9, +16.3] | ours better | +13.5 [+11.3, +16.1] | ours better |
| `geometry_only` | +22.6 [+17.3, +28.3] | ours better | +26.2 [+21.8, +29.9] | ours better |
| `independent_x_geometry` | +8.3 [+5.4, +11.8] | ours better | +10.8 [+8.5, +13.1] | ours better |
| `dependent_x_geometry` | +9.6 [+6.5, +13.2] | ours better | +12.4 [+9.6, +14.5] | ours better |

## Useful No of every rule

### At 5 % wrong No

| Rule | D-FINE | OWL-ViT | Alternating |
|---|---|---|---|
| `soft_evidence` | 54.6 [49.2, 60.2] | 44.6 [38.9, 51.6] | 50.3 [44.2, 55.6] |
| `score_opportunity_and_class` | 52.5 [45.6, 58.4] | 44.8 [37.2, 50.6] | 50.2 [44.1, 55.3] |
| `learned_coverage` | 52.3 [45.9, 57.6] | 40.8 [35.6, 48.2] | 50.4 [43.6, 55.6] |
| `score_and_class` | 48.4 [41.0, 54.5] | 38.0 [31.5, 42.1] | 41.6 [37.1, 48.2] |
| `class_only` | 47.0 [34.8, 52.9] | 40.5 [31.0, 44.5] | 43.8 [35.6, 49.6] |
| `independent_x_geometry` | 46.1 [41.3, 51.3] | 36.5 [31.6, 41.2] |  |
| `dependent_x_geometry` | 45.8 [41.0, 50.4] | 34.2 [29.6, 39.5] |  |
| `coverage_veto` | 44.7 [40.9, 48.5] | 35.9 [31.1, 39.6] | 36.4 [32.8, 40.1] |
| `independent_looks` | 44.0 [39.2, 48.7] | 32.7 [28.0, 37.4] |  |
| `score_times_opportunity` | 43.8 [38.6, 48.3] | 35.1 [30.1, 41.0] | 40.2 [35.4, 45.1] |
| `coverage_x_detector` | 43.6 [37.0, 49.6] | 28.8 [24.2, 36.5] |  |
| `dependent_looks` | 43.3 [38.7, 48.4] | 30.2 [26.0, 36.0] |  |
| `best_look` | 40.4 [34.6, 46.9] | 23.5 [19.9, 31.1] |  |
| `seen` | 40.2 [35.4, 46.4] | 29.3 [24.1, 34.6] |  |
| `free` | 37.2 [31.7, 43.4] | 26.2 [21.6, 31.8] |  |
| `looks` | 31.3 [24.3, 37.4] | 23.4 [18.1, 28.3] |  |
| `geometry_only` | 27.7 [23.6, 31.6] | 26.3 [22.4, 31.0] |  |

### At 10 % wrong No

| Rule | D-FINE | OWL-ViT | Alternating |
|---|---|---|---|
| `soft_evidence` | 65.1 [60.7, 69.4] | 59.3 [54.1, 64.4] | 61.4 [56.8, 66.1] |
| `score_opportunity_and_class` | 64.8 [60.3, 69.6] | 57.5 [52.9, 63.2] | 62.5 [58.7, 67.1] |
| `learned_coverage` | 64.5 [60.6, 68.9] | 58.7 [51.8, 64.0] | 62.4 [58.5, 66.2] |
| `score_and_class` | 63.4 [58.3, 68.1] | 54.1 [49.8, 59.6] | 58.6 [54.6, 63.7] |
| `class_only` | 63.2 [51.2, 68.5] | 53.1 [43.4, 55.9] | 60.7 [48.5, 64.9] |
| `independent_x_geometry` | 57.3 [52.1, 61.4] | 45.6 [40.3, 51.8] |  |
| `independent_looks` | 56.1 [50.6, 61.0] | 42.3 [37.3, 48.0] |  |
| `score_times_opportunity` | 55.6 [50.0, 61.0] | 46.8 [40.2, 52.4] | 52.1 [47.2, 57.8] |
| `dependent_x_geometry` | 55.5 [51.0, 60.5] | 44.1 [39.1, 50.8] |  |
| `coverage_x_detector` | 55.5 [49.9, 60.9] | 43.1 [35.2, 49.5] |  |
| `dependent_looks` | 55.4 [50.1, 60.4] | 42.1 [36.5, 47.2] |  |
| `best_look` | 55.0 [49.4, 59.7] | 41.2 [31.2, 48.2] |  |
| `seen` | 53.3 [48.1, 58.1] | 40.8 [34.9, 48.5] |  |
| `free` | 50.4 [45.3, 55.8] | 38.5 [32.4, 46.5] |  |
| `coverage_veto` | 50.1 [46.1, 53.8] | 41.1 [36.5, 45.1] | 40.7 [36.7, 44.5] |
| `looks` | 47.1 [39.7, 54.2] | 39.0 [29.7, 42.7] |  |
| `geometry_only` | 37.4 [33.2, 42.2] | 34.7 [30.8, 39.1] |  |

## Predicted and observed misses of annotated objects in view

| Detector | Frames | Looks counted as | Cases judged ≤ 5 % | Predicted missed | Observed missed | Observed / predicted | Log loss, all |
|---|---|---|---|---|---|---|---|
| D-FINE | 2.0 Hz | independent | 1944 | 0.6 % | 7.6 % | 11.9 [7.4, 17.3] | 0.5489 |
| D-FINE | 2.0 Hz | dependent | 1027 | 2.2 % | 5.2 % | 2.4 [1.0, 4.1] | 0.3817 |
| D-FINE | 1.0 Hz | independent | 1267 | 1.2 % | 7.2 % | 6.2 [3.0, 10.5] | 0.4717 |
| D-FINE | 1.0 Hz | dependent | 571 | 2.5 % | 6.1 % | 2.4 [0.6, 4.6] | 0.4105 |
| D-FINE | 0.5 Hz | independent | 590 | 1.6 % | 6.1 % | 3.9 [1.1, 6.8] | 0.4846 |
| D-FINE | 0.5 Hz | dependent | 219 | 2.8 % | 7.3 % | 2.6 [0.2, 5.4] | 0.4673 |
| OWL-ViT | 2.0 Hz | independent | 1163 | 1.0 % | 12.0 % | 11.5 [5.9, 18.8] | 0.6227 |
| OWL-ViT | 2.0 Hz | dependent | 262 | 2.8 % | 6.1 % | 2.1 [0.5, 4.2] | 0.4891 |
| OWL-ViT | 1.0 Hz | independent | 566 | 1.5 % | 10.8 % | 7.1 [3.7, 11.1] | 0.5373 |
| OWL-ViT | 1.0 Hz | dependent | 100 | 3.1 % | 6.0 % | 1.9 [0.0, 4.2] | 0.505 |
| OWL-ViT | 0.5 Hz | independent | 188 | 1.8 % | 8.5 % | 4.7 [1.5, 8.1] | 0.5527 |
| OWL-ViT | 0.5 Hz | dependent | 24 | 3.1 % | 16.7 % | 5.4 [0.0, 13.2] | 0.5496 |

## Threshold chosen on calibration rooms, target 10.0 % wrong No

| Rule | Wrong No | Useful No | Redraws: wrong No | Redraws: useful No | Redraws above target |
|---|---|---|---|---|---|
| `dfine/learned_coverage` | 7.9 % | 60.7 % | 7.0 % | 58.1 % | 0.9 % |
| `dfine/score_times_opportunity` | 6.8 % | 48.3 % | 7.0 % | 48.5 % | 0.3 % |
| `dfine/score_and_class` | 7.6 % | 58.5 % | 7.0 % | 56.4 % | 0.6 % |
| `dfine/soft_evidence` | 7.6 % | 61.2 % | 7.0 % | 59.2 % | 1.3 % |
| `dfine/score_opportunity_and_class` | 7.8 % | 61.2 % | 7.0 % | 58.5 % | 0.7 % |
| `dfine/coverage_veto` | 6.9 % | 47.5 % | 7.0 % | 47.6 % | 1.0 % |
| `dfine/independent_looks` | 9.3 % | 54.7 % | 7.1 % | 50.6 % | 1.9 % |
| `owlvit/learned_coverage` | 7.7 % | 51.4 % | 7.0 % | 49.3 % | 1.4 % |
| `owlvit/score_times_opportunity` | 6.6 % | 39.0 % | 7.0 % | 39.9 % | 5.6 % |
| `owlvit/score_and_class` | 7.6 % | 47.5 % | 6.9 % | 45.0 % | 1.7 % |
| `owlvit/soft_evidence` | 6.5 % | 50.5 % | 7.0 % | 51.0 % | 3.1 % |
| `owlvit/score_opportunity_and_class` | 6.7 % | 50.6 % | 7.0 % | 49.8 % | 1.7 % |
| `owlvit/coverage_veto` | 6.7 % | 38.2 % | 7.0 % | 38.0 % | 3.1 % |
| `owlvit/independent_looks` | 8.6 % | 39.7 % | 7.0 % | 38.0 % | 3.8 % |
| `split/learned_coverage` | 7.5 % | 58.2 % | 7.0 % | 55.8 % | 0.3 % |
| `split/score_times_opportunity` | 7.3 % | 46.2 % | 7.0 % | 45.2 % | 1.1 % |
| `split/score_and_class` | 8.1 % | 54.0 % | 6.9 % | 50.9 % | 0.7 % |
| `split/soft_evidence` | 7.6 % | 56.9 % | 7.0 % | 54.5 % | 1.5 % |
| `split/score_opportunity_and_class` | 7.9 % | 58.5 % | 7.0 % | 55.6 % | 0.6 % |
| `split/coverage_veto` | 7.3 % | 39.6 % | 7.0 % | 38.2 % | 1.1 % |

## Parts of the queries: useful No at 5 % wrong No

### D-FINE

| Part | Present | Empty | `soft_evidence` | `learned_coverage` | `score_opportunity_and_class` | `score_and_class` | `score_times_opportunity` |
|---|---|---|---|---|---|---|---|
| window 5 s | 2,698 | 13,812 | 52.7 | 48.2 | 49.0 | 46.4 | 39.1 |
| window 15 s | 1,354 | 7,787 | 59.0 | 56.3 | 56.5 | 54.0 | 47.8 |
| whole recording | 562 | 3,400 | 52.2 | 52.2 | 52.2 | 52.2 | 52.2 |
| 1 m regions | 2,329 | 19,933 | 50.0 | 45.2 | 44.9 | 35.8 | 46.8 |
| 2 m regions | 2,285 | 5,066 | 31.2 | 27.9 | 33.0 | 26.2 | 30.7 |
| empty regions with furniture | 4,614 | 19,329 | 51.2 | 49.7 | 49.4 | 44.2 | 43.0 |
| empty regions without furniture | 4,614 | 5,670 | 64.5 | 59.0 | 61.4 | 61.0 | 44.5 |
| at least half seen | 1,746 | 10,691 | 64.0 | 64.0 | 64.0 | 64.0 | 64.0 |

### OWL-ViT

| Part | Present | Empty | `soft_evidence` | `learned_coverage` | `score_opportunity_and_class` | `score_and_class` | `score_times_opportunity` |
|---|---|---|---|---|---|---|---|
| window 5 s | 2,698 | 13,812 | 40.1 | 37.0 | 40.7 | 34.5 | 30.6 |
| window 15 s | 1,354 | 7,787 | 48.8 | 45.1 | 50.3 | 39.6 | 40.0 |
| whole recording | 562 | 3,400 | 55.1 | 54.8 | 51.9 | 53.0 | 49.3 |
| 1 m regions | 2,329 | 19,933 | 38.2 | 38.3 | 37.7 | 29.1 | 34.3 |
| 2 m regions | 2,285 | 5,066 | 29.0 | 26.9 | 30.4 | 26.1 | 26.5 |
| empty regions with furniture | 4,614 | 19,329 | 39.6 | 37.1 | 41.1 | 32.0 | 33.0 |
| empty regions without furniture | 4,614 | 5,670 | 59.8 | 49.8 | 55.4 | 57.5 | 41.0 |
| at least half seen | 1,746 | 10,691 | 60.7 | 56.7 | 56.8 | 57.5 | 52.3 |

## Classes at the calibrated threshold (`soft_evidence`)

| Class | Present | Empty | D-FINE wrong No | useful No | OWL-ViT wrong No | useful No |
|---|---|---|---|---|---|---|
| cabinet_shelf | 1531 | 3066 | 64 (4.2 %) | 45.1 % | 41 (2.7 %) | 32.1 % |
| refrigerator | 100 | 884 | 3 (3.0 %) | 74.4 % | 3 (3.0 %) | 44.8 % |
| stove | 152 | 2074 | 20 (13.2 %) | 82.4 % | 18 (11.8 %) | 66.7 % |
| bed | 144 | 688 | 12 (8.3 %) | 60.8 % | 13 (9.0 %) | 58.1 % |
| sink | 352 | 2065 | 57 (16.2 %) | 73.5 % | 32 (9.1 %) | 61.2 % |
| washer | 148 | 393 | 30 (20.3 %) | 82.7 % | 8 (5.4 %) | 46.3 % |
| toilet | 79 | 145 | 11 (13.9 %) | 69.7 % | 6 (7.6 %) | 45.5 % |
| bathtub | 104 | 100 | 4 (3.8 %) | 42.0 % | 8 (7.7 %) | 45.0 % |
| oven | 181 | 2398 | 34 (18.8 %) | 83.8 % | 22 (12.2 %) | 75.2 % |
| dishwasher | 0 | 94 | 0 (0.0 %) | 75.5 % | 0 (0.0 %) | 27.7 % |
| stool | 141 | 1145 | 19 (13.5 %) | 57.1 % | 20 (14.2 %) | 37.6 % |
| chair | 538 | 2714 | 39 (7.2 %) | 53.5 % | 60 (11.2 %) | 42.8 % |
| table | 585 | 3138 | 35 (6.0 %) | 42.0 % | 45 (7.7 %) | 37.6 % |
| tv_monitor | 220 | 3758 | 39 (17.7 %) | 74.2 % | 41 (18.6 %) | 80.7 % |
| sofa | 339 | 2337 | 2 (0.6 %) | 60.9 % | 4 (1.2 %) | 50.5 % |
