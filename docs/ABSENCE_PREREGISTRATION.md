# Pre-registration: when may a robot's memory say "No, it was not there"?

> On 23 December 2026, after the test, I changed "we" to "I" on this page. The text as it was registered
> is in commit [`b2f1609`](https://github.com/daksh777f/LOCI/commit/b2f1609).

Registered 2026-12-23, before any image, depth map or box of a calibration or test room was
downloaded. Results go to `docs/ABSENCE_RESULTS.md` and `benchmarks/results/absence.json`, including
the ones that fail.

## 1. The question

A robot is asked: "Was there a chair in this corner between 9:00 and 9:15?" Its memory holds no
detection of a chair there. That silence can mean four things: there was no chair; the corner was
never in view; something stood in front; or the chair was in plain view and the detector missed it.
A memory that answers "No" in all four cases will send people and robots wrong.

The memory should answer **Yes**, **No** or **Cannot say**. This study compares rules for deciding
between the last two, on recordings of real rooms, and counts how often each one says No about an
object that was there.

## 2. What is already known, and not claimed here

* That "looked and saw nothing" differs from "never looked": Khronos
  ([arXiv 2402.13817](https://arxiv.org/abs/2402.13817)) and ECROM
  ([arXiv 2610.00330](https://arxiv.org/abs/2610.00330)).
* That a detector's low scores carry evidence, weighted by how much of the place was observed: ECROM.
  Its evidence term is one of the rivals below. ByteTrack
  ([arXiv 2110.06864](https://arxiv.org/abs/2110.06864)) uses low-score boxes for tracking.
* Yes / No / Abstain answers from support and coverage: SafeVantage
  ([arXiv 2609.36906](https://arxiv.org/abs/2609.36906)), evaluated mostly in simulation.
* Absence of an object from a whole scene: [arXiv 2611.07493](https://arxiv.org/abs/2611.07493), on
  ScanNet.
* Scoring a place by what the detector could have seen from the recorded views: BAMOS
  ([arXiv 2611.15689](https://arxiv.org/abs/2611.15689)).
* That a detector's errors are correlated between views: Velez et al.
  ([arXiv 1401.4612](https://arxiv.org/abs/1401.4612)); in simulation,
  [arXiv 2612.04232](https://arxiv.org/abs/2612.04232).
* Conformal risk control: [arXiv 2208.02814](https://arxiv.org/abs/2208.02814).

What I did not find in my search is a comparison of these evidence rules on real recordings, asked
about a place and a time, with regions known to be empty, and with a bound on the wrong Nos in rooms
the system has not seen. That is the result of a limited search, not proof that none exists.

## 3. Data

ARKitScenes 3DOD ([paper](https://arxiv.org/abs/2111.08897)): people walked through real homes with
an iPad that records colour, depth and pose; furniture is annotated with 3D boxes. These are real room
scans, **not robot recordings**. Colour (640 x 480), depth (256 x 192) and poses at 2 frames per
second, first 60 seconds of a recording. 15 classes (`benchmarks/absence/classes.py`).

Rooms come from one seeded draw, one recording per home visit, no visit in two parts
(`benchmarks/absence/rooms.json`):

* **Development, 30 rooms** (Training fold): every choice below was made here.
* **Calibration, 30 rooms** and **test, 40 rooms** (Validation fold): not touched before this
  document was pushed. Only file sizes were requested, to confirm that the files exist.
* **Reserve, 10 rooms**: a calibration or test recording with fewer than 20 usable frames is replaced
  by the next reserve room.

Typical class sizes come from the box annotations of 200 other Training rooms
(`class_sizes.json`).

## 4. Queries

A query is a class, a square region (1 m or 2 m side, on a fixed grid) and a time window (5 s, 15 s or
the whole recording). Regions never come from an object's box. Only classes annotated somewhere in the
room are asked about.

* **Present:** the centre of an annotated object of the class is in the region.
* **Empty:** no annotated object of the class overlaps the region.
* Anything between is dropped.

A query counts when the depth camera observed at least 5 % of the region's volume in the window.
Otherwise every rule answers Cannot say, and the number of such queries is reported.

## 5. Systems and rules

Detectors: D-FINE-M trained on Objects365 (OpenVINO 2026.5.1 on an Intel GPU, 32-bit) and OWL-ViT
B/32 (8-bit weights, onnxruntime 1.32.0 on the CPU). Both are used as published, not fine-tuned;
sources and checksums are in `benchmarks/absence/models.json`, and the script stops on any other file
and does not change the backend by itself. Each runs on every stored frame. A third system, `split`, runs D-FINE on the even frames and OWL-ViT
on the odd ones, so it costs the same number of detector passes.

In every system, a detection above the detector's threshold (D-FINE 0.40, OWL-ViT 0.20) in or next to
the region rules out a No. The rules then rank the remaining queries by their evidence for absence:

| Rule | Evidence |
|---|---|
| `seen`, `looks`, `best_look`, `free` | One number each: share of the region observed, distinct views of it, best single view, share seen to be free |
| `class_only` | How often an object of this class is there although nothing was detected |
| `coverage_x_detector` | Share observed times the detector's fitted hit rate |
| `independent_looks`, `dependent_looks` | Put a class-sized box at each place in the region and combine the chance of a miss over the frames that saw it, as if frames were independent, or with errors shared between frames |
| `geometry_only`, `independent_x_geometry`, `dependent_x_geometry` | The same, with places ruled out where depth rays pass through them |
| `score_times_opportunity` | ECROM's evidence term: likelihood ratio of the highest score, weighted by the share observed |
| `learned_coverage` | Logistic regression on everything about where the camera looked, and the class |
| `score_opportunity_and_class` | The same plus `class_only`, both as log-odds |
| `score_and_class` | Logistic regression on the highest score and the class, without where the camera looked |
| `coverage_veto` | `learned_coverage`, but never No where the detector gave even a weak score (a lower detection threshold) |
| **`soft_evidence`** | `learned_coverage` plus the highest score the detector gave the class there |

**Mine is `soft_evidence`.** It is a small model on known ingredients; what is tested is whether
putting them together answers more questions at the same error rate.

`score_times_opportunity` is my implementation of one term of ECROM, fitted on my development
rooms. It is not the whole ECROM system, and the authors did not check it. It does not know how common
a class is, and mine does. `score_opportunity_and_class` removes that difference.

Fitted parameters are in `benchmarks/absence/fitted.json` and `settings.json`. They come from the 30
development rooms and are not changed afterwards.

## 6. What development showed

* The rule this study was planned around **failed**. It let repeated looks count for less and used
  depth rays that pass through a place to rule objects out (`dependent_x_geometry`). On the first 12
  rooms it gave no consistent gain over simple coverage: worse with D-FINE, better with OWL-ViT. It
  stays in the tables.
* `soft_evidence` was then found on those 12 rooms. The model fitted there was scored on the 18 other
  development rooms. One has too few frames, so 17 count.
* **The first primary hypothesis did not hold there and was replaced.** It said that `soft_evidence`
  on `split` beats the best rival, which was `learned_coverage` on D-FINE. The gain was +0.021
  [-0.044, +0.073]. Alternating two detectors gave no gain over D-FINE alone
  (-0.012 [-0.062, +0.039]).
* After that look the comparison became the average over the two single detectors, and two rules were
  added: `score_and_class` and `score_opportunity_and_class`. The second one was added because
  `class_only`, which looks at no observation, already did better than ECROM's bare term. A win over
  the bare term would have shown little.
* Also tried on all 30 rooms and dropped, because nothing improved measurably: another object
  recognised in the region, the class recognised elsewhere, how many frames gave a weak score, scores
  just outside the region.
* The score that triggers `coverage_veto` (D-FINE 0.20, OWL-ViT 0.05) was chosen on the first 12 rooms.

Useful No, `soft_evidence` minus the rival, averaged over the two detectors, on the 17 rooms
(`benchmarks/results/absence_fresh_check.json`):

| Rival | at 5 % wrong No | at 10 % wrong No |
|---|---|---|
| `learned_coverage` | +0.034 [-0.006, +0.068] | +0.041 [-0.009, +0.076] |
| `coverage_veto` | +0.037 [+0.002, +0.108] | +0.116 [+0.065, +0.166] |
| `score_and_class` | +0.034 [+0.001, +0.116] | +0.037 [-0.009, +0.078] |
| `score_opportunity_and_class` | +0.018 [-0.037, +0.052] | +0.004 [-0.045, +0.029] |
| `score_times_opportunity` | +0.115 [+0.030, +0.184] | +0.086 [+0.018, +0.148] |
| `class_only` | +0.092 [+0.054, +0.161] | +0.078 [+0.011, +0.227] |
| `dependent_x_geometry` | +0.081 [+0.026, +0.137] | +0.097 [+0.050, +0.135] |
| `independent_looks` | +0.113 [+0.041, +0.168] | +0.113 [+0.053, +0.156] |
| `coverage_x_detector` | +0.165 [+0.073, +0.238] | +0.139 [+0.065, +0.201] |
| `seen` | +0.179 [+0.091, +0.244] | +0.166 [+0.090, +0.222] |

So I expect a small gain over `learned_coverage`, not established there, and **no** clear gain over
ECROM's term once it knows the class.

Misses when frames count as independent looks, on the same 17 rooms. One case is an annotated object
in view during one time window. It is missed when no detection of its class above the threshold lies
within half the class's typical length of its centre, or within 0.5 m if that is larger:

| Detector | Cases judged at most 5 % likely to be missed | Predicted missed | Observed missed | Observed / predicted |
|---|---|---|---|---|
| D-FINE | 919 | 0.7 % | 7.1 % | 10.1 [5.8, 15.9] |
| OWL-ViT | 550 | 1.1 % | 12.9 % | 12.0 [7.7, 17.8] |

## 7. Measures

Rooms count equally. **Wrong No** is the share of present queries answered No. **Useful No** is the
share of empty queries answered No.

* **Primary: useful No at 5 % wrong No**, over all queries that count, on the 40 test rooms. Each
  rule's threshold is set at 5 % on the test rooms themselves, so this compares how well rules rank
  queries, not how well a threshold carries over. Section 8, "the bound", covers that.
* Secondary: useful No at 10 % wrong No, and the area under the curve.
* Intervals: 95 %, bootstrap over rooms, 5,000 draws, the same rooms for both rules of a comparison.

## 8. Hypotheses

Differences are averaged over the two detectors: one number per comparison, and no choice of detector
after the fact. They are also reported per detector.

* **H1 (primary).** `soft_evidence` gives more useful Nos at 5 % wrong No than `learned_coverage`: the
  scores below the detection threshold add something that no knowledge of where the camera looked
  provides. Supported if the interval of the difference is above 0.
* **H2.** Counting frames as independent looks overstates the evidence. Take the cases (section 6)
  whose predicted chance of a miss is at most 5 %: the detector misses at least twice as many as
  predicted. Supported for a detector if the lower end of the interval of observed / predicted is
  above 2, at 2 frames per second. 1 and 0.5 per second are reported too.
* **S1 (secondary).** `soft_evidence` against `score_opportunity_and_class`, on the same measure. I
  do not predict a winner.

Reported without a hypothesis: ECROM's bare term, `coverage_veto`, `score_and_class`, the
single-number rules, `split`, and results per class, window, region size and share observed.

**The bound.** For every rule a threshold is chosen on the 30 calibration rooms by conformal risk
control with a target of 10 % wrong No. If rooms are exchangeable, the *average* wrong No in new rooms
is at most 10 % by mathematics, so this is not a hypothesis. I report the wrong and useful Nos on the
test rooms at that threshold, and over 1,000 redraws of 30 calibration and 40 test rooms from the 70:
the average, which checks the code, and how often a set of 40 rooms ends above 10 %, which shows how
much a single deployment can differ from the average.

**What would count against my rule.** If H1 fails, low scores add nothing measurable once coverage is
modelled. If S1 shows no difference, a published term plus class frequency is as good as my rule, and
I will say so. If `score_and_class` matches `soft_evidence`, then knowing where the camera looked
adds little for places that were at least partly seen. Each of these will be stated at the top of the
results.

## 9. Known limits, stated in advance

* An object that the annotators skipped, or one seen through a doorway, makes a region look empty when
  it is not. After the test run, a sample of supposedly empty regions with high detector scores is
  checked by eye and reported. The numbers are not changed.
* Queries in one room overlap. That is why rooms, not queries, are resampled.
* Handheld recordings of homes; two detectors; furniture-sized objects. Nothing here shows that the
  numbers carry over to a robot, to small objects or to other detectors.
* The bound is on the average over rooms like these, not on each room.

## 10. Rules of conduct

The test runs once: `evaluate.py test` refuses to run when a result exists or when the code has
uncommitted changes. A bug found afterwards is fixed, both results are published, and the change is
described.
