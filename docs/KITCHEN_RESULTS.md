# Result: memory lets a robot find things in time

One registered run on seven real kitchens. The plan was pushed first: [KITCHEN_PLAN.md](KITCHEN_PLAN.md).
All numbers are in [`kitchen_test.json`](../benchmarks/results/kitchen_test.json).

**With its memory, the robot found 90.7 % of the things in time. Without it, the same robot found 72.0 %**
(averages over the seven kitchens).
Memory helped in all seven kitchens (p = 0.016, the smallest value seven kitchens can give).

The people, the things and their 10,122 pick-ups in 32 hours of recording are real
([HD-EPIC](https://hd-epic.github.io/)). **The robot is simulated**: its travel and its eyes are a model.

## Why this is a cause, not a correlation

The recording runs on whatever the robot does. So I replayed the same days with one part of the memory
taken away. Nothing else differs, so the change in the score comes from that part. A placebo, which takes
the memory away and puts an equal one back, changed 0 requests. No rubric and no judge are involved: a
thing was found before the person picked it up, or it was not.

## Found in time, in % of requests

| kitchen | requests | full memory | no memory | last place only | habits only | true place known | never looks around | learned rule |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| P02 | 1,537 | 93.4 | 77.6 | 93.0 | 89.7 | 95.6 | 91.8 | 93.2 |
| P03 | 2,153 | 88.2 | 59.8 | 87.3 | 79.5 | 93.5 | 86.5 | 88.5 |
| P04 | 1,334 | 93.6 | 83.5 | 94.8 | 92.1 | 98.4 | 95.2 | 95.2 |
| P05 | 1,056 | 79.0 | 44.8 | 77.1 | 68.7 | 84.7 | 79.7 | 80.7 |
| P06 | 1,310 | 93.7 | 85.5 | 93.8 | 92.9 | 97.9 | 94.2 | 94.8 |
| P07 | 1,016 | 91.5 | 68.1 | 90.2 | 89.2 | 94.8 | 90.6 | 93.0 |
| P09 | 1,716 | 95.5 | 84.8 | 94.6 | 93.5 | 97.9 | 93.2 | 94.9 |
| **mean** | 10,122 | **90.7** | **72.0** | **90.1** | **86.5** | **94.7** | **90.2** | **91.5** |

"No memory" is not a blind robot. It still searches in a good order, from habits in two other kitchens,
and it still knows when it last opened each closed place.

| comparison, in points | mean | range | above zero | p |
|:--|--:|:--|:--|--:|
| **Primary: full memory − no memory** | +18.7 | +8.2 to +34.2 | 7 of 7 | 0.016 |
| full memory − last place only | +0.6 | -1.1 to +1.9 | 5 of 7 | 0.156 |
| full memory − habits only | +4.2 | +0.8 to +10.3 | 7 of 7 | 0.016 |
| true place known − full memory | +3.9 | +2.1 to +5.7 | 7 of 7 | 0.016 |
| looking around − never doing so | +0.5 | -1.6 to +2.2 | 4 of 7 | 0.359 |
| learned rule − clock rule | +0.7 | -0.6 to +1.7 | 5 of 7 | 0.109 |
| primary with 8 s of notice | +17.3 | +7.6 to +28.6 | 7 of 7 | 0.016 |
| primary with 20 s of notice | +16.9 | +6.5 to +35.8 | 7 of 7 | 0.016 |

Only the primary comparison was registered as a test. The others are descriptive and not corrected for
their number.

For things that lay in a closed place, full memory found 73.4 %, no memory 25.3 %, and a robot
that never looks around when idle 59.8 %.

## What did not work

* **Learning did not clearly help.** The learned rule for looking around was 0.7 points better than a fixed
  20-minute clock, and this can be chance (p = 0.11). It was found by direct policy
  search. I also began to train a neural network, but stopped after one round, so this study says nothing
  about reinforcement learning with a network.
* **Habits add little to the last place seen**: 0.6 points (p = 0.16). The two overlap: over no
  memory, the last place alone gains 18.1 points and habits alone gain 14.5.
* **Looking around when idle did not help overall** (+0.5 points, p = 0.36). It helped for closed places and cost
  time elsewhere. In P04, P05 and P06 the robot did better without it.

## What is left

A robot that always knows the true place would find 94.7 %. That is 3.9 points more,
with the same planner. The 907 misses with full memory:

| the robot, when asked | misses | share |
|:--|--:|--:|
| memory included a right place, but the thing was not found in time | 414 | 46 % |
| had seen one before, but knew no place for it now | 222 | 24 % |
| had never seen one | 203 | 22 % |
| memory named a wrong place | 65 | 7 % |
| time ran out during the walk in which the request came | 3 | 0 % |

## Does this use Vestige?

The replays keep the robot's memory in plain arrays, for speed. On the two design kitchens I ran the same
replay with every sighting event stored in Vestige and recalled by a vector search. When each place was
last looked into stayed in an array. The vectors are a fixed random direction per kind of thing: a
stand-in, not a semantic result, so the search acts as an exact lookup. It gave the same result for every
request, with 3,750 and 3,097 memories
([`kitchen_design.json`](../benchmarks/results/kitchen_design.json)). I did not repeat this on the seven
test kitchens. The study shows what this kind of memory is worth, not that Vestige beats another store.

## Limits

* Seeing is perfect. A real detector misses things and confuses kinds.
* Only things that somebody moved are annotated. A real kitchen holds many more.
* Found later (24 December 2026): a thing that nobody moves in a session has no label there, so it vanished
  from my replay for that session. I replayed everything with such things left in place. Memory is then worth 18.5
  points and not 18.7, still in 7 of 7 kitchens (p = 0.016;
  [`kitchen_untouched_check.json`](../benchmarks/results/kitchen_untouched_check.json)).
* A stale memory costs time here, never a wrong delivery.
* Finding is counted, not grasping or handing over.
* Seven kitchens are few. The p value cannot be smaller than 0.016.
* I had seen totals for all nine kitchens before the plan, and chose everything on P01 and P08.

## Run it

```bash
python -m benchmarks.kitchen.fetch           # two annotation files, checked by hash
python -m benchmarks.kitchen.study design    # P01 and P08, with the engine check
python -m benchmarks.kitchen.study test      # the other seven
```

The annotations are by Perrett et al., *HD-EPIC: A Highly-Detailed Egocentric Video Dataset* (CC BY 4.0).
This repository does not contain them.
