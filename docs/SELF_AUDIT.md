# Can a robot memory tell what it never noticed? A negative result

**Short answer: I could not show it.** The method looked right on the first 30 rooms and failed its one check on
30 others, where its answers were too uncertain to use. I stopped there.

Nothing on this page was registered in public. I wrote the pass rule in my notes before the first run. The
numbers come from [`selfaudit_development.json`](../benchmarks/results/selfaudit_development.json),
[`selfaudit_calibration.json`](../benchmarks/results/selfaudit_calibration.json) and
[`selfaudit_shared_misses.json`](../benchmarks/results/selfaudit_shared_misses.json).

## The question

A memory can only say "No, it was not there" if it knows how often it misses things. The
[absence study](ABSENCE_RESULTS.md) learned that from annotated rooms. A robot in a new place has no
annotations. It has only the objects it found, and an object it never found leaves no record.

People who count animals have the same problem. They estimate the animals they never saw from how often they
saw the others (capture-recapture). I carried that over: fit the miss model on the found objects only, and
divide the likelihood of each object by the chance that it was found at all. In a simulation where the model is
true and there are 1,500 objects, this recovers the hidden share
([test](../tests/test_selfaudit.py)).

## The test

I gave the method its best case: annotated objects from ARKitScenes (rooms scanned by hand, not by a robot),
perfect matching and no false detections. An object counts as in view if at least one depth ray reached it in at
least one frame. It counts as found if in at least one of those frames the detector reported its class with a score of
at least 0.4 (D-FINE) or 0.2 (OWL-ViT), within half the usual size of that class (at least 0.5 m) of its centre. So a
"miss" here depends on that score limit: some missed objects had a weaker detection of the right class.

I wrote and debugged the method on the 30 development rooms of the absence study, then checked it once on that study's 30
calibration rooms. Those are not new recordings: earlier work in this repository had used them, but this method had not.
The table shows the share of objects in view that the detector never reported, with 95 %
intervals from 200 resamples of whole visits.

| | D-FINE, first 30 rooms | OWL-ViT, first 30 rooms | D-FINE, check | OWL-ViT, check |
|---|---:|---:|---:|---:|
| **What the annotations say** | 6.8 % [3.9, 10.0] | 18.5 % [13.9, 24.8] | 4.0 % [0.6, 9.3] | 11.6 % [6.0, 17.7] |
| Fitted on the found objects, uncorrected | 4.5 % [2.9, 6.4] | 10.5 % [7.0, 16.4] | 4.5 % [1.7, 10.4] | 14.5 % [4.5, 47.8] |
| **Fitted on the found objects, corrected** | 6.3 % [3.9, 9.2] | 16.0 % [9.8, 28.5] | 5.1 % [2.0, 12.2] | 19.9 % [6.1, 61.2] |
| Missed among what the second detector found | 0.4 % [0.0, 1.2] | 12.9 % [8.4, 18.9] | 0.4 % [0.0, 1.4] | 8.3 % [4.2, 13.0] |
| Missed in one half of the recording, among what the other half found | 13.0 % [8.8, 18.0] | 22.2 % [16.5, 30.5] | 9.1 % [5.7, 14.2] | 23.9 % [16.2, 34.3] |
| Fitted on all objects of the same rooms (needs every label) | 7.2 % [4.9, 9.7] | 18.4 % [13.0, 25.9] | 4.3 % [1.9, 7.2] | 12.2 % [7.7, 17.1] |

There are 324 objects in the first rooms and 276 in the check. The last row is a ceiling, not a competitor: it is fitted and
scored on the same objects. The halves come out high, as expected with fewer looks. That row counts only
objects in view in both halves.

**Pass rule, for both detectors:** an error of at most 5 points and at most half of the uncorrected error, the truth
inside the interval, and a stable answer (settings of the hidden difficulty that fit about equally well must give shares
at most 10 points apart).

* **First 30 rooms: passed,** after I fixed a numerical fault ([see below](#one-correction-on-the-way)).
* **Check, D-FINE: failed one condition.** The estimate was only 1.1 points off, but the uncorrected one was 0.5 points off, so
  the correction did not help.
* **Check, OWL-ViT: failed two.** The error was 8.3 points, against 2.9 without the correction. The interval is so wide that
  the estimate says almost nothing.
* The truth is inside all four corrected intervals. So the check does not prove the method wrong. With 30 rooms it was
  not useful.
* I did not go on to memories built from raw detections, which are harder.

The survivor bias that I wanted to correct is not visible in the check either: there the uncorrected estimate was
above the truth, not below it. With 30 rooms the uncertainty is larger than the effect. Theory warns about
this too: different models of hidden difficulty can fit the found objects equally well and disagree about the
rest ([Link 2003](https://doi.org/10.1111/j.0006-341X.2003.00129.x)).

## A second detector is a poor witness for the first

The obvious alternative is a second detector: what share of its objects did the first one miss? D-FINE missed
33 objects in both sets of rooms together. OWL-ViT found 2 of them. In the other direction, D-FINE found 61 of
the 92 objects that OWL-ViT missed.

The views and the kinds of object explain a large part of this, because an object that is hardly visible is hard for both:

| Missed by both | Observed | Expected from views and class | Difference, 95 % |
|---|---:|---:|---:|
| First 30 rooms | 21 | 11.5 | [2.6, 17.3] |
| Check rooms | 10 | 6.8 | [-3.7, 14.1] |

"Expected" multiplies the two miss chances of the ceiling models, which know size in the image, blocking,
distance, class and number of looks. The interval does not include the error of fitting those models. It excludes zero in the
first rooms and not in the check, so I do not claim that the two detectors share a blind spot. This is one pair of detectors, and the second is the
weaker one.

At 21 of the 31 objects missed by both, at least one detector was sure of another class close by. That can be the
object under a wrong name or a neighbour; I did not check which.

## What I take from it

* **I would not let a robot grade its own memory** from what it found, with this much data.
* **A second detector was not independent proof of absence** for this pair. Test your own pair before you rely on it.
* To say No in a new place, use miss rates from annotated rooms, as in the [absence study](ABSENCE_RESULTS.md).

## What was known before

Capture-recapture, its corrections for unequal animals and their limits are standard in ecology. Studies of
driving sensors have estimated reliability without reference truth from redundant sensors, and found that the
answer depends on how the errors of the sensors are linked
([Berk et al. 2020](https://doi.org/10.1109/TITS.2019.2948394),
[Kryda et al. 2023](https://doi.org/10.4271/2023-01-5078)). I did not find this test done for a robot's object
memory, but I searched mostly open sources.

## One correction on the way

The first run used too coarse a grid for an integral, and the fit stopped at a point that was not the best one.
By the pass rule that run failed on D-FINE by a small margin. I found the fault because the fit had a lower
likelihood than its own profile, fixed the grid, and checked that three grids and two starting points give the same
answer. The rule did not change.

## Reproduce

```bash
pip install -r benchmarks/absence/requirements.txt
python -m benchmarks.selfaudit.gate development
python -m benchmarks.selfaudit.gate calibration
python -m benchmarks.selfaudit.shared
```

This needs the rooms of the absence study; see [its guide](../benchmarks/absence/README.md).
