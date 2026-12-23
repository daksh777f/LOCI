# Sightline memory: pre-registered results

Plan: [SIGHTLINE_PREREGISTRATION.md](SIGHTLINE_PREREGISTRATION.md) (commit `3a3af20`). Parameters were
committed in `74adc51`, before the test sequence's depth was downloaded. Result file:
[`sightline_memory.md`](../benchmarks/results/sightline_memory.md). Real robot data (TUM RGB-D
`pioneer_slam2`, 1,629 frames), geometry only. Test run once.

| Strategy | Stored per memory | F1: which frames looked at the box | False-look rate |
|---|---|---:|---:|
| V0 | robot position, inside the box | 0.001 ± 0.001 | 0.030 ± 0.016 |
| V1 | robot position, within 6 m | 0.236 ± 0.013 | 0.845 ± 0.032 |
| V2 | position and orientation, no occlusion | 0.729 ± 0.016 | 0.361 ± 0.031 |
| V3 | position, orientation and 48 bytes of depth | 0.833 ± 0.019 | 0.082 ± 0.018 |

The false-look rate is how often a strategy says "I looked there" when no frame did.

## Verdicts

| Hypothesis | Verdict |
|---|---|
| V-H1: robot position alone has F1 < 0.50 | supported (0.236) |
| V-H2: 48 bytes reach F1 >= 0.90 | **not supported** (0.833) |
| V-H3: occlusion adds at least 0.05 F1 | supported (0.105 ± 0.006) |
| V-H4: V3 false-look rate <= 0.05, and lower than V2 | **not supported**: 0.082. It is lower than V2 by 0.279 ± 0.027, but misses the absolute bar |

## What this shows

* Knowing where the robot stood says little about what it looked at. The distance rule that scored best
  on development data claims to have looked in 0.845 of the cases where nothing had.
* Orientation does most of the work for F1. Coarse depth adds less to F1 but removes most of the
  remaining false claims, which is what matters for "I checked, and it was not there".
* The 48-byte grid is not yet good enough to certify absence: it is wrong in 0.082 of the cases where
  the robot never looked.

## Limits

* One test trajectory in one hall. Intervals cover the choice of queries only.
* 445 of the sequence's 2,074 posed frames have no depth image within 20 ms and were left out.
* V1's radius was chosen for F1, as registered. A smaller radius makes fewer false claims and finds
  fewer frames; the development table in `sightline_params.json` has the F1 of each radius.
* Systems that attach the robot's position to a frame are designed to answer "where was the robot?".
  This experiment asks a different question of them. It is not a benchmark of those systems.
* No object detector was involved. "Looked at" does not mean "would have recognised".

## Related work found after registration: the query is not new

**Correction, 23 December 2026.** The registration called a retrospective, occlusion-aware,
time-windowed coverage query the candidate contribution. A wider search shows that others published
the idea first. We have not compared this index with any of the systems below.

* Khronos ([arXiv 2402.13817](https://arxiv.org/abs/2402.13817)) checks a point against rays from past
  views in a time window and returns present, absent or unobserved, with occlusion handled. Its rays
  are inferred from when each background surface was first and last seen.
* ECROM ([arXiv 2610.00330](https://arxiv.org/abs/2610.00330)) stores how much of each surface patch
  every past pass could observe, so that a miss counts only as far as there was a chance to see.
* PBD-AG ([arXiv 2608.10449](https://arxiv.org/abs/2608.10449)) counts a missed detection only when the
  object was in view, unoccluded and large enough in the image.
* BAMOS ([arXiv 2611.15689](https://arxiv.org/abs/2611.15689)) predicts detection from visibility and
  image area while a simulated robot searches.

What remains here is a measurement: how far 48 bytes of depth per frame go on one real trajectory.

## Next, on data not used here

Tolerance and percentile were chosen for F1, which favours over-claiming. An index meant to certify
absence should be tuned for the false-look rate. That is a new hypothesis and needs a new
registration and an untouched sequence (`pioneer_slam` or `pioneer_slam3`).
