# Where should a robot look again? An exploratory result

**Short answer: look first where you have seen least.** That simple order was as good as any rule we
tried, or nearly so. We had planned a registered test on new rooms to show that a better model of missed
objects chooses better places. The rooms we already had spoke against it, so we stopped before
downloading any.

Nothing on this page was registered, and all 100 recordings had been used before. All numbers come from
[`recheck.json`](../benchmarks/results/recheck.json); the full tables are in
[`recheck.md`](../benchmarks/results/recheck.md).

## The question

A robot has been through a room once. Its detector missed some objects. It has time to check a few places
again. Which ones?

We replayed this with real room scans (ARKitScenes, recorded by hand, not by a robot). The first half of
a recording is the memory and the second half is the second look. A room has about 11 places of
1 m x 1 m that the second half shows again. Each rule puts them in order. We count how many of the missed
objects come back, averaged over every number of places checked: 0.5 means an arbitrary order, and 0.88 to
0.89 was the best possible.

## What came out

| Order of the places | D-FINE (155 objects) | OWL-ViT (190 objects) |
|---|---:|---:|
| Arbitrary | 0.500 | 0.500 |
| Fewest frames with the robot within 2 m | 0.634 | 0.614 |
| Farthest from the robot's path | 0.680 | 0.659 |
| **Least seen first** | **0.723** | **0.702** |
| ECROM's term (share seen and best score) with class | 0.733 | 0.719 |
| Learned from viewing, class and scores | 0.735 | 0.701 |
| Chance of a miss, frames independent | 0.748 | 0.715 |
| Chance of a miss, frames linked | 0.748 | 0.715 |

1. **Remembering what was seen helps clearly over an arbitrary order:** +0.22 [0.18, 0.26] and
   +0.20 [0.16, 0.24].
2. **Against remembering only where the robot was, the gain is small.** It is clear over counting nearby
   frames (+0.09 for both detectors). It is not clear over the better position rule, the distance from the
   path: +0.04 [-0.00, 0.10] and +0.04 [-0.01, 0.11].
3. **No finer rule beat "least seen first" with both detectors.** The largest gain was +0.025
   [0.005, 0.045] with D-FINE; the same rule gave +0.013 [-0.012, 0.034] with OWL-ViT.
4. **Whether frames count as independent makes no difference to this order.** It does make a difference to
   the [probability itself](ABSENCE_RESULTS.md#the-main-finding-many-looks-do-not-multiply).

## Why, and why we stopped

Most missed objects had hardly been in view, so the task is mostly exploring and not checking again. Only
9 (D-FINE) and 39 (OWL-ViT) of the objects had been in view for at least 4 frames. Before we counted them
we had set a condition for a registered test: at least 40 such objects with each detector, and one rule
that beats "least seen first" with both. Neither part was met.

Among those few objects, the learned rule with detector scores looked better: +0.071 [0.002, 0.144] and
+0.062 [-0.003, 0.119]. This is a hint and no more. It rests on 9 and 39 objects and was one of many
comparisons. It was also clear in only 4 and 3 of 10 random splits of the rooms, and we would have
reported it as a finding had we looked at one lucky split.

## A budget for missed objects

We also let each rule skip places until its own numbers added up to a budget, for example 0.1 missed
objects per room, and counted the objects really lost (70 rooms). We expected the rule that treats every
frame as an independent look to skip too much. With a budget of 0.1 it lost 0.071 [0.014, 0.129] with
D-FINE and 0.157 [0.057, 0.271] with OWL-ViT. Both intervals include 0.1, so an overrun is not shown.

## What would answer the question

Recordings in which a robot comes back to places it had already seen well, with annotated objects that the
detector missed the first time. Our scans hold too few of those cases.

## Reproduce

Follow [the benchmark guide](../benchmarks/absence/README.md) for all four parts of the study, then:

```bash
python -m benchmarks.recheck.replay
python -m benchmarks.recheck.evaluate
```
