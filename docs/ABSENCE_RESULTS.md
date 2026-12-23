# When may a memory say "it was not there"? Results

Plan: [ABSENCE_PREREGISTRATION.md](ABSENCE_PREREGISTRATION.md) (commit `b2f1609`, pushed before any
calibration or test room was downloaded). The test ran once, at commit `b8b5f0f`, on 40 rooms.
All tables: [`absence.md`](../benchmarks/results/absence.md).

Data: real room scans (ARKitScenes), recorded by hand with a tablet, not by a robot. 30 rooms set the
thresholds, 40 other rooms are the test, one recording per room, no visit in two parts. Two detectors:
D-FINE-M and OWL-ViT B/32. Intervals are 95 %, from resampling rooms.

A *useful No* is a correct No: the share of truly empty places where the memory says so. A *wrong No*
is the share of places with the object where the memory says No.

## What speaks against us

1. **Our rule is not shown to be better than a published idea.** ECROM's evidence term (arXiv
   2610.00330) weighs the detector's low scores by how much of the place was observed. Once it also
   knows how common each class is, our rule `soft_evidence` gains +1.0 points [-0.9, +4.3]. That is no
   measurable difference, and no proof that they are equal. The term is our own implementation on our
   features, not the authors' system.
2. **The gain from low scores is small.** See H1: 3.0 points at 5 % wrong No, and nothing measurable at
   10 %.
3. **The bound holds for the average, not for each class.** At the threshold set for at most 10 % wrong
   No, D-FINE with our rule is wrong in 7.6 % of the cases on average, but in 20.3 % for washers, 18.8 %
   for ovens and 17.7 % for monitors. Seven of its 14 classes that occur are above 10 %.
4. **Some "empty" places are not empty.** See the check by eye below.
5. **Alternating two detectors gave no gain** over D-FINE alone.

## Registered hypotheses

| | Result | Verdict |
|---|---|---|
| **H1.** Low scores add to knowing where the camera looked (useful No at 5 % wrong No, mean of two detectors) | +3.0 points [+0.7, +5.7] | supported, small |
| **H2.** Counting frames as independent looks understates misses at least twofold | D-FINE 11.9 times [7.4, 17.3]; OWL-ViT 11.5 times [5.9, 18.8] | supported for both |
| **S1.** Our rule against ECROM's term plus class frequency | +1.0 points [-0.9, +4.3] | no difference shown |

At 10 % wrong No the gain of H1 is +0.6 [-0.7, +2.4]. At the threshold that a user would set on the
calibration rooms, it is not visible either:

| Rule at the calibrated threshold | D-FINE useful / wrong No | OWL-ViT useful / wrong No |
|---|---|---|
| `soft_evidence` (ours) | 61.2 % / 7.6 % | 50.5 % / 6.5 % |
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

Our rule does beat the simpler ones: ECROM's term alone by 10.1 points [7.3, 13.9], the share of the
place seen by 14.9 [11.3, 18.9] and independent looks by 11.3 [8.4, 15.0]. ECROM's term with class
frequency is at the same level as ours, so this is not an advantage of our rule in particular.

## The main finding: many looks do not multiply

A common way to turn "seen 30 times, never detected" into a probability is to multiply the chance of a
miss per frame. We fitted that chance on development rooms, from distance, visible size, the
share not blocked, the share inside the image, and class. Then we took the cases in the test rooms where the product says "at most 5 %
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

* **The chance per frame is about right. Multiplying it is what fails.** The detectors did slightly
  better per frame than predicted, and still missed objects many times more often than the product says.
  An object that is hard to recognise in one frame stays hard in the next.
* Some registered misses are detections placed more than half a metre off, or boxes of a neighbour. With
  all of those forgiven, the miss rate is still about five times the prediction. A detector may also have
  named the object as a similar class, such as a stool for a chair; that counts as a miss.
* Fewer frames per second make the product less wrong but do not repair it: 3.9 times [1.1, 6.8] at 0.5
  per second for D-FINE.
* A model in which looks at the same object depend on each other is less overconfident (D-FINE 2.4 times
  [1.0, 4.1]). It is not shown to be calibrated, and it does not rank the Nos better.

## A rule of thumb (exploratory)

How wrong is the simplest answer, "not detected there, so No"? Computed after the test
([`absence_plain_no.json`](../benchmarks/results/absence_plain_no.json)).

![Wrong No by share of the place seen](../benchmarks/results/absence_plain_no.svg)

| Share of the place seen | D-FINE wrong No | OWL-ViT wrong No |
|---|---|---|
| 5 to 25 % | 40.8 % [36.4, 45.0] | 54.8 % [48.4, 61.1] |
| 25 to 50 % | 19.1 % [15.3, 23.1] | 31.4 % [25.6, 37.5] |
| 50 to 75 % | 6.3 % [3.9, 8.9] | 15.8 % [11.5, 20.2] |
| 75 to 100 % | 0.9 % [0.0, 2.3] | 5.5 % [1.7, 10.3] |

With D-FINE, once at least half of the place was seen, saying No whenever nothing was detected is wrong
in 4.8 % [3.0, 6.8] of the cases. There the five main rules all give the same 64.0 % useful Nos at 5 %
wrong No: evidence rules matter for places that were seen in part. OWL-ViT misses more, and for it
they still help there.

This does not contradict the main finding. Here any confident detection of the class in the place or
just beside it counts; there one particular object must be found.

## What this suggests for a robot's memory

1. Store **how much of a place was seen**, not only that nothing was detected.
2. **Keep the low detector scores.** They help a little, and only if they were stored.
3. **Do not multiply misses over frames** and treat the result as a probability.
4. Set the threshold for No on **rooms that were not used for fitting**, and check it for each class that
   matters.
5. Have a third answer: **cannot say**.

`loci.spatial.absence` does this with ECROM's term and class frequency, because S1 gives no reason to
ship something more complicated. It is a plainer form than the tested rule: 57.6 % useful at 7.3 %
wrong No with D-FINE and 49.4 % at 6.4 % with OWL-ViT, on the same test rooms. A first version that
ignored the size of the place reached 46.0 % and 32.8 %. It was corrected on the development rooms, so
this is a check of the code and not an independent test
([`absence_library_check.json`](../benchmarks/results/absence_library_check.json)).

## Are the empty places empty?

D-FINE reported an object confidently at 928 places in the test rooms. 548 of them are more than 0.5 m
from any annotated object of the class. A random 48 of those were looked at
([`absence_audit.json`](../benchmarks/results/absence_audit.json)), by rules written before any test
picture was seen:

| What the picture shows | Places |
|---|---|
| Something else: a detector error | 20 |
| An object of the class that is not annotated as that class | 9 |
| An annotated object, placed wrongly | 2 |
| A mirror image | 2 |
| Cannot be settled from the picture | 15 |

So 9 of 48, and at most 24, are real objects that the ground truth calls absent.

* The pictures were judged in one pass by an AI model, not by a person.
* The plan was to sample regions. We sampled detections instead, because one detection makes many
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
risk control (arXiv 2208.02814). In our search we did not find a comparison of these evidence rules on
real recordings with annotated empty places. Section 1 of the plan lists what we read.

## Reproduce

The ARKitScenes licence must be accepted first. `benchmarks/absence/process_rooms.py` downloads the
rooms and runs the detectors, `features.py` computes the evidence, `evaluate.py test` is the registered
run. `report.py`, `figure.py`, `why_missed.py`, `plain_no.py`, `audit.py` and `library_check.py` make
the rest. Dataset images are not in this repository.
