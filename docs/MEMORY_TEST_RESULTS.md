# Open memory test: which memory helps a robot whose eyes make mistakes?

Four simple rules, the old Vestige, the new Vestige rule, a variant of it, and a robot without memory were given the
same day, the same simulated robot and the same simulated eyes. Only the memory was swapped. The people and their movements are real (HD-EPIC, seven kitchens). **The robot, its eyes and their mistakes are
simulated**, and the rates of the mistakes are partly assumptions.

**In short**

* Vestige can now store "I looked, and it was not there" and "somebody took it", in `vestige.Presence`. With 12 % fresh misses the robot
  found 1.7 points more in time than with the old Vestige (86.8 % against 85.0 %, 6 of 7 kitchens).
* **It does not always find more than the old Vestige.** With perfect eyes, or when all misses repeat, it finds slightly
  fewer things (0.2 to 0.6 points).
* **It is not better at finding things than the best simple rule.** It is level with it for four kinds of eyes. For
  the other two (half of the misses repeat, 30 % fresh) it is 0.7 and 0.5 points ahead, which is not settled.
* It knows better than the simple rules how sure it can be, except with perfect eyes and when all misses repeat. Then
  "believes the last look" is better.
* When all misses repeat, no memory helps much more than the last place seen.
* **Which kind of eyes is real?** Measured afterwards on two real detectors: about 40 % of the misses last, so "half repeat"
  is the nearest column, not "all repeat" ([NEW_VIEW.md](NEW_VIEW.md)).

Plan, pushed before the run: [MEMORY_TEST_PLAN.md](MEMORY_TEST_PLAN.md) (commit `cce8ecb`). One run. All numbers:
[`memory_test_test.json`](../benchmarks/results/memory_test_test.json).

## Against the old Vestige

| eyes | new, found | old, found | new minus old, points | kitchens where new finds more | new, error | old, error |
|:--|--:|--:|--:|--:|--:|--:|
| perfect | 95.7 | 96.0 | -0.3 | 2 of 7 | 0.044 | 0.108 |
| 12 % fresh | 86.8 | 85.0 | +1.7 | 6 of 7 | 0.041 | 0.094 |
| 12 % half repeat | 84.3 | 83.8 | +0.5 | 5 of 7 | 0.051 | 0.113 |
| 12 % all repeat | 82.0 | 82.2 | -0.2 | 1 of 7 | 0.071 | 0.145 |
| 30 % fresh | 75.9 | 73.9 | +2.1 | 7 of 7 | 0.052 | 0.099 |
| 30 % all repeat | 68.1 | 68.7 | -0.6 | 0 of 7 | 0.101 | 0.182 |

Only the row "12 % fresh" was a registered question; the others are a description. The old Vestige stores sightings only.
The new one also stores looks and things that were taken away, so the difference is the effect of both together.

## Against the best simple rival

The rival is the best of four simple rules, picked on these same kitchens, which favours the rival.

| eyes | best rival in finds | mine minus rival, points (90 % interval) | level within 1 point? | best rival in error | mine minus rival, error | kitchens where my error is lower |
|:--|:--|--:|:--|:--|--:|--:|
| perfect | newest sighting | -0.09 (-0.40 to +0.22) | yes | believes the last look | +0.012 | 0 of 7 |
| 12 % fresh | doubt, every look fresh | +0.22 (-0.33 to +0.76) | yes | three missed looks | -0.014 | 7 of 7 |
| 12 % half repeat | three missed looks | +0.65 (+0.27 to +1.04) | not settled | believes the last look | -0.014 | 7 of 7 |
| 12 % all repeat | believes the last look | -0.10 (-0.17 to -0.02) | yes | believes the last look | +0.007 | 0 of 7 |
| 30 % fresh | doubt, every look fresh | +0.48 (-0.11 to +1.07) | not settled | three missed looks | -0.013 | 7 of 7 |
| 30 % all repeat | believes the last look | -0.23 (-0.38 to -0.09) | yes | believes the last look | +0.012 | 0 of 7 |

"Level" was fixed in advance: the whole 90 % interval lies within 1 point. These comparisons were planned, but they are
not among the three registered questions.

## Things found in time (%)

| memory | perfect | 12 % fresh | 12 % half repeat | 12 % all repeat | 30 % fresh | 30 % all repeat |
|:--|--:|--:|--:|--:|--:|--:|
| no memory | 69.7 | 62.7 | 61.5 | 60.3 | 54.2 | 50.2 |
| believes the last look | 95.7 | 82.5 | 82.4 | 82.1 | 69.0 | 68.3 |
| newest sighting | 95.7 | 84.7 | 83.4 | 82.0 | 73.6 | 68.1 |
| three missed looks | 94.9 | 86.1 | 83.7 | 81.4 | 74.2 | 67.9 |
| doubt, every look fresh | 95.0 | 86.5 | 83.6 | 81.4 | 75.5 | 67.6 |
| Vestige before | 96.0 | 85.0 | 83.8 | 82.2 | 73.9 | 68.7 |
| **Vestige, looks fresh** | 95.7 | 86.8 | 84.3 | 82.0 | 75.9 | 68.1 |
| Vestige, looks depend | 95.7 | 86.4 | 84.3 | 81.9 | 74.1 | 67.8 |
| knows every true place | 98.8 | 95.4 | 90.5 | 85.9 | 88.5 | 71.9 |

Means over seven kitchens and three seeds.

## How well the belief fits the truth (squared error, lower is better)

| memory | perfect | 12 % fresh | 12 % half repeat | 12 % all repeat | 30 % fresh | 30 % all repeat |
|:--|--:|--:|--:|--:|--:|--:|
| believes the last look | 0.032 | 0.067 | 0.065 | 0.064 | 0.113 | 0.090 |
| newest sighting | 0.109 | 0.098 | 0.113 | 0.131 | 0.104 | 0.153 |
| three missed looks | 0.067 | 0.055 | 0.069 | 0.093 | 0.065 | 0.112 |
| doubt, every look fresh | 0.094 | 0.068 | 0.082 | 0.116 | 0.092 | 0.154 |
| Vestige before | 0.108 | 0.094 | 0.113 | 0.145 | 0.099 | 0.182 |
| **Vestige, looks fresh** | 0.044 | 0.041 | 0.051 | 0.071 | 0.052 | 0.101 |
| Vestige, looks depend | 0.044 | 0.082 | 0.079 | 0.081 | 0.137 | 0.120 |

### Is that only because nobody corrected the rivals?

A rule that can only say 0 or 1 loses on squared error for a cheap reason: nobody told it how often it is right. So
afterwards every memory, Vestige too, got a rising correction learned on one design kitchen and used on the other. The eyes
have the miss rates that I measured on two real detectors. This is exploratory: two kitchens, no plan registered first.

| memory, after the correction | D-FINE rates, P01 | P08 | OWL-ViT rates, P01 | P08 |
|:--|--:|--:|--:|--:|
| three missed looks (best rival) | 0.050 | 0.055 | 0.062 | 0.076 |
| doubt, every look fresh | 0.050 | 0.055 | 0.065 | 0.077 |
| **Vestige, looks fresh** | 0.040 | 0.048 | 0.056 | 0.069 |

The error of Vestige is 9 to 19 % lower than that of the best corrected rival in all four cases. The correction hardly
changes Vestige (0.041 to 0.040 in the first column), so its belief can be used as it is. All rows:
[`memory_test_calibrated.json`](../benchmarks/results/memory_test_calibrated.json), made by
`python -m benchmarks.memory_test.calibrated` (about six minutes).

## The three registered questions

| question | result | kitchens | p after Holm |
|:--|:--|--:|--:|
| 1. All of 12 % misses repeat: is my error lower than that of doubt? | yes, 0.071 against 0.116 | 7 of 7 | 0.047 |
| 2. 12 % fresh misses: do I find more than the old Vestige? | yes, +1.7 points | 6 of 7 | 0.047 |
| 3. 30 % misses: is the lead of doubt over the newest sighting smaller when they repeat? | yes, by 2.4 points | 7 of 7 | 0.047 |

The answer to question 3 is partly built in, because a thing that stays hidden cannot be found by anybody. As a share of the
room below the robot that knows every place, doubt takes 12 % when misses are fresh and -13 % when they repeat. So here it
does no good at all when misses repeat.

## What did not work

* **Taking looks of one visit as dependent.** My [detector study](ABSENCE_RESULTS.md) shows that real detectors miss the same thing
  again and again. I expected that a memory which knows this would do better. My simple version did not, on the design kitchens
  and again here. It assumes that half of the misses last for a visit, and it forgets that a thing that
  was just detected is not hidden. So I tried a better model after the test, on the two design kitchens only: it knows that,
  and it is even told how often misses repeat. **It did not help either.** Wherever misses repeat, its error was higher than
  that of the default rule in both kitchens, and it found at most 0.5 points fewer and 0.1 points more
  ([`memory_test_repeats.json`](../benchmarks/results/memory_test_repeats.json)). I stop here: with these simulated eyes,
  a memory rule does not repair misses that repeat. It stays in the library as an option (`Rates(blind=...)`) and is off by default.
* **Finding more than the simple rules.** A better belief did not turn into clearly more finds. One possible reason is that
  finding needs only the right order of the places, not the right certainty. A robot that can choose to look again or to ask might use the belief better. I have not tested that.

## Limits

* This is the third use of these seven kitchens, and the last one. New homes must confirm it.
* With perfect eyes the simple memories are about equal. Every larger difference depends on the simulated mistakes.
  The 5 % wrong names are an assumption and I did not vary them.
* Only things that somebody moved carry labels. Things without a label were left at their last known place.
* The rule is a simple relative of the persistence filter (Rosen, Mason and Leonard, ICRA 2016), not a new method.
* `gone` ends the belief completely, which is wrong for two alike things at one place.
* The replays use plain copies of the Vestige rules. On both design kitchens the engine itself gave the same end to every
  request ([`memory_test_engine.json`](../benchmarks/results/memory_test_engine.json)).

## Try your own memory

A memory needs four calls: `saw`, `took`, `looked` and `where` (`benchmarks/memory_test/systems.py`). Add it to
`entrants()` and run it on the two design kitchens:

```
python -m benchmarks.kitchen.fetch
python -m benchmarks.memory_test.study design
```

The annotations are by Perrett et al., *HD-EPIC: A Highly-Detailed Egocentric Video Dataset* (CC BY 4.0).
