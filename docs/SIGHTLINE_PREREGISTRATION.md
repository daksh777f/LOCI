# Pre-registration: sightline memory

> On 23 December 2026, after the test, I changed "we" to "I" on this page. The text as it was registered
> is in commit [`3a3af20`](https://github.com/daksh777f/LOCI/commit/3a3af20).

Registered 2026-12-23, before any depth image was downloaded and before any code was run.
Results go to `docs/SIGHTLINE_RESULTS.md`, including the ones that fail.

## 1. The question

Robot memories that attach a position to a stored frame usually attach the *robot's* position. The
question people ask is about the *place that was looked at*: "did anything stand in this corner
between 9:00 and 9:15?" Those are different places. A memory that only knows where the robot stood
cannot tell two very different answers apart:

* **Looked, and nothing matched.** Evidence of absence.
* **Never looked.** No evidence at all.

I test whether a few dozen bytes per memory are enough to answer "which memories saw this box in
this time window, and how much of the box was seen?"

## 2. What is already known, and not claimed here

* Indexing a camera's field of view instead of its position: Ay, Zimmermann and Kim, *Viewable scene
  modeling for geospatial video search* (ACM Multimedia 2008). Their model is a 2D sector.
* Absence detection from robot memory: [arXiv 2611.07493](https://arxiv.org/abs/2611.07493). It
  returns "absent" when no retrieved frame passes a detector.
* Yes / No / Abstain decisions with a coverage feature during active exploration: SafeVantage,
  [arXiv 2609.36906](https://arxiv.org/abs/2609.36906). It lists temporal change as future work.
* Selecting past frames by view overlap for video generation:
  [arXiv 2506.03141](https://arxiv.org/abs/2506.03141).
* Free-space carving in occupancy mapping, which fuses views into one map.

The candidate contribution is narrower: a retrospective, occlusion-aware, time-windowed coverage
query as a retrieval operation of the memory store. I have not found it in the work above. That is
the result of a short search, not proof that it does not exist.

## 3. Data

TUM RGB-D Freiburg 2 (CC BY 4.0). Frames, poses and timestamps are those of
`benchmarks/tum_embed.py`; each frame is paired with the nearest depth image within 20 ms.

* **Development:** `pioneer_360`. Used for debugging and to choose parameters.
* **Test:** `pioneer_slam2`. Depth is downloaded only after the parameters are committed.

## 4. Ground truth

Each query is a cube B and a time window W. B is sampled at 5 x 5 x 5 points. A frame *sees* a point
if the point projects into the image, lies between 0.3 m and 5 m in depth, and is no more than 5 cm
behind the measured depth at that pixel (160 x 120 depth image). Pixels without a depth reading see
nothing. A frame *looked at* B if it sees at least 25% of the points.

Queries: centre uniform in the robot's x-y extent widened by 3 m on each side, z uniform in 0 to 2 m;
half-width from {0.25, 0.5, 1.0} m; window from {10 s, 60 s, whole session}, centred on a uniformly
drawn time. 500 queries per seed. Test seeds 0 to 4, development seeds 100 to 102.

## 5. Strategies

| Id | What is stored per memory | Rule |
|---|---|---|
| V0 | robot position | position inside B |
| V1 | robot position | position within radius R of the centre of B. R chosen on development data from {0.5, 1, 1.5, 2, 3, 4, 6} m |
| V2 | position and orientation | view frustum cut at range M, no occlusion. M from {2, 3, 4, 5} m |
| V3 | position, orientation and an 8 x 6 depth grid of one byte per cell (48 bytes) | as the ground truth, using the coarse grid. Cell value is a percentile from {25, 50, 75} of its valid pixels, tolerance from {0.05, 0.1, 0.2, 0.4} m |

V2 and V3 use the same sample points and the same 25% rule as the ground truth. Parameters are chosen
by mean F1 on development data.

## 6. Hypotheses

Statistics: mean and 95% Student-t interval over the five query seeds.

| Id | Claim | Supported if |
|---|---|---|
| V-H1 | Robot position alone does not find the frames that looked at a place | F1 of the better of V0 and V1 < 0.50 |
| V-H2 | 48 bytes are enough | F1 of V3 >= 0.90 |
| V-H3 | Occlusion matters | paired F1 difference V3 - V2 >= 0.05 and its interval is above 0 |
| V-H4 | V3 rarely claims it looked when it did not | V3 false-look rate <= 0.05, and the paired difference V2 - V3 has an interval above 0 |

F1 compares the returned frames with the frames that looked at B, averaged over queries for which at
least one frame did. The false-look rate is the share of queries that no frame looked at for which
the strategy returns a frame. I also report the miss rate and the mean absolute error of the seen
fraction of B.

## 7. Known limits, stated in advance

* One test trajectory in one hall. The intervals cover the choice of queries, not other buildings.
* The ground truth and V3 come from the same depth sensor, so V-H2 measures how little can be stored,
  not how accurate the sensor is.
* This tests geometry. It does not test whether an object detector would have recognised the object.

## Note added after the test, 23 December 2026

The text above is unchanged since registration. Section 2 calls the query a candidate contribution.
That did not hold: earlier systems already answer it. See "Related work found after registration" in
[SIGHTLINE_RESULTS.md](SIGHTLINE_RESULTS.md).
