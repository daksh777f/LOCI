# A detector missed a thing. Does another angle help? An exploratory result

**Short answer: I could not show it.** One detector gained from a new angle, the other did not. But the same
measurement answers a question that my [open memory test](MEMORY_TEST_RESULTS.md) had to leave open: with real detectors
about 40 % of the misses last, not all of them.

I fixed the rules on 30 rooms and pushed them (commit `ce0ed97`) before I ran the other 70 rooms once. It is still
exploratory: all 100 recordings were used before, in the [absence study](ABSENCE_RESULTS.md), for other questions.
Numbers: [`new_view_others.json`](../benchmarks/results/new_view_others.json) and
[`new_view_development.json`](../benchmarks/results/new_view_development.json).

## The question

In the open memory test no memory rule could repair a miss that always repeats. A robot could walk around the thing
and look again. Is that better than a second look from the same place?

The detections are real: D-FINE and OWL-ViT in room scans (ARKitScenes) that people recorded by hand. I take pairs of
frames, 3 to 20 seconds apart, that both show the same annotated piece of furniture well. In a "same view" pair the
direction from the thing to the camera turned by less than 10 degrees, in a "new view" pair by at least 25 degrees.

## A new angle

How often the detector finds the thing in the second frame, after it missed it in the first (%, 70 rooms, 95 % intervals
from resampling rooms):

| | D-FINE | OWL-ViT |
|:--|--:|--:|
| same view | 51 [36, 67] | 40 [31, 50] |
| new view | 56 [40, 72] | 56 [40, 72] |
| new minus same, beyond what the easier or harder frame explains | +5 [-13, +23] | **+18 [+3, +34]** |

My rule was: a new view helps when this interval is above zero for *both* detectors. It is not, so I did not build it into
Vestige or into the simulated robot. There is one more reason for care: on the first 30 rooms it looked the other way round,
+12 for D-FINE and -14 for OWL-ViT. The interval of D-FINE is wide, so a gain is not excluded either.

The harder case is a thing that was missed in three frames in a row from one side. Then D-FINE found it in 58 % of the later
frames from the same side and 44 % from a new one, OWL-ViT in 30 % and 46 %. This rests on 11 and 15 things with a new
view, and both differences are far from settled.

## How many misses last

Think of two kinds of misses. One kind lasts for every look from there, the other is drawn anew for each look. Then the
chance to miss twice in a row says how large the first kind is:

| | D-FINE | OWL-ViT |
|:--|--:|--:|
| missed in one frame, thing well in view | 14 % | 29 % |
| share of the misses that last, same view | 40 % [25, 56] | 44 % [33, 54] |
| share of the misses that last, new view | 35 % [20, 53] | 28 % [11, 46] |

So neither "every look is fresh" (0 %) nor "all misses repeat" (100 %) fits these detectors. "Half repeat" is the nearest
of the kinds of eyes in the open memory test.

## The memories again, with eyes like these

I gave the simulated eyes the measured rates and ran the replay again. This is a description on **two design kitchens**
(P01 and P08), because the seven test kitchens are used up. The robot and its eyes are simulated, and 5 % wrong names are still
an assumption. No rule was changed.

| memory | like D-FINE: found | error | like OWL-ViT: found | error |
|:--|--:|--:|--:|--:|
| believes the last look | 81.5 / 86.6 | 0.056 / 0.081 | 70.4 / 77.1 | 0.083 / 0.122 |
| newest sighting | 82.3 / 86.9 | 0.080 / 0.120 | 71.3 / 78.3 | 0.095 / 0.140 |
| three missed looks | 83.8 / 88.2 | 0.055 / 0.058 | 72.2 / 78.1 | 0.069 / 0.082 |
| doubt, every look fresh | 83.9 / 88.2 | 0.064 / 0.066 | 72.7 / 78.6 | 0.088 / 0.096 |
| Vestige before | 82.4 / 87.1 | 0.078 / 0.124 | 71.7 / 77.9 | 0.092 / 0.136 |
| **Vestige, looks fresh** (the default) | 83.9 / 88.2 | **0.041 / 0.050** | 72.8 / 78.8 | **0.058 / 0.072** |
| Vestige, looks depend | 83.0 / 88.6 | 0.081 / 0.085 | 71.0 / 80.4 | 0.123 / 0.124 |

Found in time in %, squared error of the belief, P01 / P08.
[`memory_test_measured.json`](../benchmarks/results/memory_test_measured.json).

* Against the old Vestige the default finds 0.9 to 1.5 points more, in both kitchens and with both kinds of eyes.
* It finds about as much as the best simple rule, not more.
* Its belief has the lowest error of all memories in all four cases.

The two cases in which the new Vestige finds slightly fewer things than the old one, perfect eyes and misses that all
repeat, are not what these detectors do.

## Limits

* Furniture in rooms, not cups in a kitchen. One recording per room, 3 to 20 seconds between the looks. Whether a miss lasts
  until the next visit is **not yet measured**. The simulated eyes hold a lasting miss for a whole session.
* A person held the camera. A robot that goes to a new place on purpose may choose better angles.
* After a first miss there are 37 things (D-FINE) and 55 things (OWL-ViT) with a new view. That is few.
* Two kinds of misses are a simple picture. A class that is always harder to see also counts as "lasting".
* What frames are expected to show comes from a miss model that I fitted on 30 of these 70 rooms. It changes the
  difference by at most 2 points.

## Reproduce

Get the data as described in [the benchmark guide](../benchmarks/absence/README.md), then:

```bash
python -m benchmarks.recheck.new_view development
python -m benchmarks.recheck.new_view others
python -m benchmarks.memory_test.measured
```
