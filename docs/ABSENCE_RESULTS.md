# When may a memory say "it was not there"? Results

Plan: [ABSENCE_PREREGISTRATION.md](ABSENCE_PREREGISTRATION.md) (commit `b2f1609`, pushed before any
calibration or test room was downloaded). The test ran once, at commit `b8b5f0f`, on 40 rooms.
All tables: [`absence.md`](../benchmarks/results/absence.md).

Data: real room scans (ARKitScenes), recorded by hand with a tablet, not by a robot. 30 rooms set the
thresholds, 40 other rooms are the test, one recording per room, no visit in two parts. Two detectors:
D-FINE-M and OWL-ViT B/32. Intervals are 95 %, from resampling rooms.

Two numbers describe a rule. **Useful No**: of the places without the object, the share that get a No.
**Wrong No**: of the places *with* the object, the share that get a No. Wrong No is not the share of
the Nos that are wrong; that would also depend on how many places are empty.

## What speaks against my rule

1. **My rule is not shown to be better than a published idea.** ECROM's evidence term (arXiv
   2610.00330) weighs the detector's low scores by how much of the place was observed. Once it also
   knows how common each class is, my rule `soft_evidence` gains +1.0 points [-0.9, +4.3]. That is no
   measurable difference, and no proof that they are equal. The term is my own implementation on my
   features, not the authors' system.
2. **The gain from low scores is small.** See H1: 3.0 points at 5 % wrong No, and nothing measurable at
   10 %.
3. **The bound holds for the average, not for each class.** The threshold is set for at most 10 % wrong
   No. With D-FINE and my rule the average over rooms is 7.6 %, but washers get 20.3 %, ovens 18.8 % and
   monitors 17.7 %. Seven of the 14 classes that occur are above 10 %. These class rates pool overlapping
   queries, some from few rooms, and have no intervals. They were not computed for the library's rule.
4. **Some "empty" places are not empty.** See the check by eye below.
5. **Alternating two detectors gave no gain** over D-FINE alone.

## Registered hypotheses

| | Result | Verdict |
|---|---|---|
| **H1.** Low scores add to knowing where the camera looked (useful No at 5 % wrong No, mean of two detectors) | +3.0 points [+0.7, +5.7] | supported, small |
| **H2.** Counting frames as independent looks understates misses at least twofold | D-FINE 11.9 times [7.4, 17.3]; OWL-ViT 11.5 times [5.9, 18.8] | supported for both |
| **S1.** My rule against ECROM's term plus class frequency | +1.0 points [-0.9, +4.3] | no difference shown |

At 10 % wrong No the gain of H1 is +0.6 [-0.7, +2.4]. At the threshold that a user would set on the
calibration rooms, it is not visible either (last table of this section).

Per detector, useful No at 5 % wrong No:

| | D-FINE | OWL-ViT |
|---|---|---|
| H1: mine minus `learned_coverage` | +2.2 [+0.5, +5.4] | +3.9 [-0.4, +7.8] |
| S1: mine minus ECROM's term + class | +2.1 [+0.0, +5.2] | -0.1 [-3.0, +4.9] |

For OWL-ViT alone the interval of H1 includes 0. The area under the curve, the other registered
measure, moves by +0.2 [+0.0, +0.4] for H1.

| Rule at the calibrated threshold | D-FINE useful / wrong No | OWL-ViT useful / wrong No |
|---|---|---|
| `soft_evidence` (mine) | 61.2 % / 7.6 % | 50.5 % / 6.5 % |
| ECROM's term + class | 61.2 % / 7.8 % | 50.6 % / 6.7 % |
| `learned_coverage` (no scores) | 60.7 % / 7.9 % | 51.4 % / 7.7 % |
| ECROM's term alone | 48.3 % / 6.8 % | 39.0 % / 6.6 % |
| Every frame an independent look | 54.7 % / 9.3 % | 39.7 % / 8.6 % |

Numbers "at 5 % wrong No" compare rules at the point of their test curve where 5 % is reached. They
are for comparing rules, not a promise for a new room.

Over 1,000 redraws of calibration and test rooms the average wrong No is 7.0 %. With 30 rooms the
method allows an observed 7 % at most to promise 10 %, so this checks the code; it is not a merit of a
rule.

![Correct Nos gained over each other rule](../benchmarks/results/absence_gains.svg)

My rule does beat the simpler ones: ECROM's term alone by 10.1 points [7.3, 13.9], the share of the
place seen by 14.9 [11.3, 18.9] and independent looks by 11.3 [8.4, 15.0]. ECROM's term with class
frequency is at the same level as mine, so this is not an advantage of my rule in particular.

**Where the camera looked matters.** `score_and_class` knows the scores and the class but not how much of
the place was seen. My rule beats it by 6.4 points [5.0, 9.8], and with both detectors. The plan said
that a tie here would mean that coverage adds little; it adds a lot.

## The main finding: many looks do not multiply

A common way to turn "seen 30 times, never detected" into a probability is to multiply the chance of a
miss per frame. I fitted that chance on development rooms, from distance, visible size, the
share not blocked, the share inside the image, and class. Then I took the cases in the test rooms where the product says "at most 5 %
likely to be missed".

![Predicted and observed misses](../benchmarks/results/absence_misses.svg)

| At 2 frames per second | D-FINE | OWL-ViT |
|---|---|---|
| Cases judged at most 5 % likely to be missed | 1,944 | 1,163 |
| Predicted missed | 0.6 % | 1.0 % |
| Observed missed (registered definition) | 7.6 % | 12.0 % |
| Observed missed, and no confident box of the class touches the object | 3.0 % | 5.7 % |
| The same, observed / predicted | 4.7 [2.7, 7.5] | 5.5 [2.7, 9.0] |
| Frames with a detection in these cases, predicted | 55.2 % | 37.2 % |
| Frames with a detection in these cases, observed | 57.8 % | 40.7 % |

The last four rows were added after registration
([`absence_why_missed.json`](../benchmarks/results/absence_why_missed.json)).

* **On average the chance per frame is about right. Multiplying it is what fails.** Over all frames of
  these cases the detectors did slightly better than predicted, and still missed objects many times more
  often than the product says. That fits objects that are hard in one frame and stay hard in the next:
  the average can be right while it is wrong for each object.
* Some registered misses are detections placed more than half a metre off, or boxes of a neighbour. With
  all of those forgiven, the miss rate is still about five times the prediction. A detector may also have
  named the object as a similar class, such as a stool for a chair; that counts as a miss.
* Fewer frames per second make the product less wrong but do not repair it: 3.9 times [1.1, 6.8] at 0.5
  per second for D-FINE.
* A model in which looks at the same object depend on each other is less overconfident (D-FINE 2.4 times
  [1.0, 4.1]). It is not shown to be calibrated, and it does not rank the Nos better.

## A rule of thumb (exploratory)

The simplest rule answers No whenever nothing was detected. How many of the places *with* the object get
a No from it? Computed after the test
([`absence_plain_no.json`](../benchmarks/results/absence_plain_no.json)).

![Undetected objects by share of the place seen](../benchmarks/results/absence_plain_no.svg)

| Share of the place seen | D-FINE wrong No | OWL-ViT wrong No |
|---|---|---|
| 5 to 25 % | 40.8 % [36.4, 45.0] | 54.8 % [48.4, 61.1] |
| 25 to 50 % | 19.1 % [15.3, 23.1] | 31.4 % [25.6, 37.5] |
| 50 to 75 % | 6.3 % [3.9, 8.9] | 15.8 % [11.5, 20.2] |
| 75 to 100 % | 0.9 % [0.0, 2.3] | 5.5 % [1.7, 10.3] |

With D-FINE and at least half of the place seen, 4.8 % [3.0, 6.8] of the places with the object get a
wrong No from this rule. There the five main rules all give the same 64.0 % useful Nos at 5 %
wrong No: evidence rules matter for places that were seen in part. OWL-ViT misses more, and for it
they still help there.

This does not contradict the main finding. Here any confident detection of the class in the place or
just beside it counts; there one particular object must be found.

**Tested later on a robot, and it did not hold.** With small objects and four visits of one robot, 2 of 15
(D-FINE) and 4 of 12 (OWL-ViT) answers for places with the object were wrong; I had allowed 10 %. See
[ROBOT_RESULTS.md](ROBOT_RESULTS.md).

## What this suggests for a robot's memory

1. Store **how much of a place was seen**, not only that nothing was detected.
2. **Keep the low detector scores.** They help a little, and only if they were stored.
3. **Do not multiply misses over frames** and treat the result as a probability.
4. Set the threshold for No on **rooms that were not used for fitting**, and check it for each class that
   matters.
5. Have a third answer: **cannot say**.

`vestige.spatial.absence` does this with ECROM's term and class frequency, because S1 gives no reason to
ship something more complicated. It is a simpler form of the tested rule: 57.6 % useful at 7.3 % wrong
No with D-FINE and 49.4 % at 6.4 % with OWL-ViT, on the same test rooms
([`absence_library_check.json`](../benchmarks/results/absence_library_check.json)). Two things to know:

* This is a check of the code, not an independent test. A first version ignored the size of the place
  and reached 46.0 % and 32.8 %; its code is not in the history. The calibration rooms showed what was
  missing, and the correction was chosen on the development rooms.
* As in the benchmark, the check also refuses a No when a confident detection lies just outside the
  place. `AbsenceRule` sees one score per place, so the caller has to do that.

## Are the empty places empty?

D-FINE reported an object confidently at 928 places in the test rooms. 548 of them are more than 0.5 m
from any annotated object of the class. A random 48 of those were looked at
([`absence_audit.json`](../benchmarks/results/absence_audit.json)). The meaning of each verdict was
written down before any test picture was seen:

| What the picture shows | Me | AI model |
|---|---|---|
| Something else: a detector error | 22 | 20 |
| An object of the class that is not annotated as that class | 14 | 9 |
| An annotated object, placed wrongly | 2 | 2 |
| A mirror image | 4 | 2 |
| Cannot be settled from the picture | 6 | 15 |

So 14 of 48, and at most 20, are real objects that the ground truth calls absent. The AI model, which
judged first, found 9 and at most 24. I use my own verdicts.

* I judged the pictures myself; no independent person did. The form
  ([`judge.py`](../benchmarks/absence/judge.py)) did not show the model's verdicts or the detector's
  score. It showed more than the model saw: full-size pictures, a close-up, and the room about one
  second before and after.
* I said what is in the box. Whether an annotated object is there was settled by geometry: the
  form asked about it only at the 6 places where the drawing of one overlaps the detection. This test
  was added after the pictures had been seen. Rays through each detection give the same answer at all 48
  places.
* The two give the same verdict at 27 of the 48 places, and at 24 of the 30 where both settled on one.
* It was my second try. On the first form, 30 places were called annotated, and at 24 of them
  no annotated box was drawn at the detection. The form asked two things in one question. I replaced it and
  did not use those verdicts; the result file keeps them.
* The plan was to sample regions. I sampled detections instead, because one detection makes many
  overlapping regions look wrong.
* At these places no rule can say No, because a confident detection rules it out. So they lower the
  useful Nos of every rule and cannot create the gain in H1.
* Objects that are not annotated and got only weak scores were not checked. A No there counts as
  correct, so the useful Nos may be too high for all rules.

## Limits

* Handheld scans of homes, furniture-sized objects, two detectors, the first 60 seconds of each
  recording. Nothing here shows that the numbers carry over to a robot, to small objects or to other
  detectors.
* Only classes that are annotated somewhere in the room are asked about. Asking for a class that the
  room does not have is not covered, and it makes class frequency look more useful than it may be.
* Different recordings may come from the same home; the dataset tells visits apart, not homes.
* Hardly seen places (55,242 queries, 5,575 of them with the object) always get "cannot say" and are not
  part of the percentages.
* No result here shows that a robot does its task better with this memory.

## Related work

The parts are known. ECROM weighs low scores by observation; the dependence between looks at one object
was modelled for active object detection by Velez et al. (arXiv 1401.4612); the threshold is conformal
risk control (arXiv 2208.02814). In my search I did not find a comparison of these evidence rules on
real recordings with annotated empty places. Section 1 of the plan lists what I read.

## Reproduce

The ARKitScenes licence must be accepted first. `benchmarks/absence/process_rooms.py` downloads the
rooms and runs the detectors, `features.py` computes the evidence, `evaluate.py test` is the registered
run. `report.py`, `figure.py`, `why_missed.py`, `plain_no.py`, `audit.py`, `judge.py` and
`library_check.py` make the rest. Dataset images are not in this repository.

## Next steps from here

* [Test your own rule](../benchmarks/absence/README.md) on the same questions with one command.
* [Where to look again](SECOND_LOOK.md): what these recordings say about choosing the next place to check.
* [Can the memory tell what it never noticed?](SELF_AUDIT.md): an attempt to replace the annotated rooms, which did not hold up.
