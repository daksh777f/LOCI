# Result: a better robot, and a small lead for learning, not yet confirmed

One registered run on seven real kitchens. The plan was pushed first: [AHEAD_PLAN.md](AHEAD_PLAN.md).
All numbers: [`kitchen_ahead_test.json`](../benchmarks/results/kitchen_ahead_test.json).

**This is a second use of the seven kitchens.** Each kitchen was scored with a policy learned from the
other eight, but I knew these kitchens from the [first study](KITCHEN_RESULTS.md). A confirmation needs
recordings from new homes. The people and their movements are real, **the robot is simulated**.

* With 12 s of notice the better robot found 96.2 % of the things in time, the first robot 90.0 %.
* With 4 s of notice, waiting where the person works found 56.6 %, waiting in the middle 35.2 %.
  The middle is a poor place in some kitchens. Against one fixed place in the busiest area the gain is 4.3 points.
* A learned policy for where to wait found 57.5 %: 0.9 points more than that rule, and more in all
  seven kitchens. The lead is small. On the two design kitchens there was none (69.1 % for both), and the plan
  expected none.

## The three registered questions

| question, in points | notice | mean | range | above zero | p (Holm) |
|:--|--:|--:|:--|:--|--:|
| 1. better robot (4) − first robot (1) | 12 s | +6.2 | +3.0 to +12.4 | 7 of 7 | 0.047 |
| 2. waits where the person works (5) − in the middle (4) | 4 s | +21.4 | +3.9 to +42.3 | 7 of 7 | 0.047 |
| 3. learned waiting − rule (5) | 4 s | +0.9 | +0.3 to +2.0 | 7 of 7 | 0.047 |

All three are supported at 0.05. With seven kitchens and three questions, 0.047 is the smallest value
that can come out, so p cannot show how strong each result is. The size does.

## Every step

Found in time, in %, as the mean over the seven kitchens. Metres walked in all and doors
opened when idle, for 12 s of notice.

| robot | 12 s | 4 s | metres / h | idle doors / h |
|:--|--:|--:|--:|--:|
| 1. first robot | 90.0 | 21.1 | 259 | — |
| 2. + breaks off idle walks, waits in the middle | 93.3 | 34.5 | 481 | 74 |
| 3. + watches the person | 95.7 | 34.9 | 479 | 76 |
| 4. + opens each place once | 96.2 | 35.2 | 427 | 63 |
| 5. + waits where the person works | 96.0 | 56.6 | 297 | 63 |
| **learned waiting** instead of 5 | 96.2 | 57.5 | 318 | 63 |
| follows the person | 95.8 | 50.7 | 446 | 62 |
| opens doors all the time | 95.9 | 33.7 | 572 | 297 |
| *knows where the next need is* | 96.6 | 63.7 | 325 | 63 |
| *all true places known* | 98.8 | 35.2 | 419 | 64 |

The first robot scores 90.0 % here and 90.7 % in the first study, because its habits now come from eight
kitchens and not from two. The last two rows use the future or the truth. With 4 s they are no upper limit: the planner does not walk
towards a thing that it cannot reach in time.

With 4 s of notice, for each kitchen:

| kitchen | first robot | in the middle (4) | where the person works (5) | learned | *knows the next need* |
|:--|--:|--:|--:|--:|--:|
| P02 | 42.2 | 36.1 | 47.0 | 48.4 | 55.0 |
| P03 | 14.7 | 6.5 | 48.8 | 50.8 | 57.0 |
| P04 | 46.8 | 66.6 | 72.4 | 73.4 | 76.9 |
| P05 | 23.1 | 6.4 | 39.2 | 39.6 | 40.6 |
| P06 | 6.8 | 48.8 | 67.2 | 68.5 | 75.0 |
| P07 | 5.7 | 15.5 | 51.2 | 51.4 | 62.8 |
| P09 | 8.6 | 66.5 | 70.4 | 70.7 | 78.7 |

## Where the gain came from

The first study asked why a learned policy did not win. The robot was the bottleneck. It could not break
off an idle walk, and it did not see what the person put away. With 12 s of notice, both repairs help without any
learning. With 4 s, robot 4 is worse than the first robot in P02, P03 and P05 (14.1 points better on average,
p = 0.27), because it waits in the middle.
Opening each closed place once in a session is then as good as opening doors all the time
(96.2 and 95.9 %), with 63 instead of 297 doors an hour.

Learning helps where something must be guessed: where the next need will be. The labels are free, because
every pick-up shows it. The policy is a conditional logit with 15 weights, learned from about 12,000
moments. Of the gap between the rule and a robot that knows the next need (7.1 points), it closes about
13 %.

## Checks made after the test

These were not registered ([`kitchen_ahead_check.json`](../benchmarks/results/kitchen_ahead_check.json)).

| rival of the learned policy, 4 s of notice | found | learned minus rival | above zero | p |
|:--|--:|--:|:--|--:|
| fade 5 s | 55.1 | +2.5 | 7 of 7 | 0.016 |
| fade 10 s | 55.6 | +2.0 | 7 of 7 | 0.016 |
| fade 20 s (the registered rule) | 56.6 | +0.9 | 7 of 7 | 0.016 |
| fade 40 s | 56.6 | +1.0 | 6 of 7 | 0.047 |
| fade 80 s | 56.9 | +0.6 | 6 of 7 | 0.172 |
| fade 200 s | 56.2 | +1.4 | 6 of 7 | 0.078 |
| fade 1000 s | 53.9 | +3.7 | 6 of 7 | 0.031 |
| no fade: one fixed place in the busiest area | 52.3 | +5.2 | 6 of 7 | 0.031 |
| fade tuned on the other eight kitchens | 56.7 | +0.9 | 7 of 7 | 0.016 |
| best fade of each kitchen, chosen with its own score | 57.2 | +0.4 | 6 of 7 | 0.266 |

* **The lead depends on the rival.** It holds against the registered rule and against a fade tuned on the
  other kitchens. Against the best single fade (80 s), seen afterwards, it can be chance.
* **The 21 points of question 2 flatter the rule.** The middle is a bad place in P03, P05 and P07. Against one
  fixed place in the busiest area, the rule gains 4.3 points (6 of 7 kitchens, p = 0.031).

* **Untouched things vanished from the replay.** A thing that nobody moves in a session has no label there. With
  such things left in place, the better robot gains 6.0 points (7 of 7), and waiting where the person works gains
  21.4 (7 of 7). The lead of the learned policy drops to 0.7 points, 6 of 7 kitchens, p = 0.062 before any
  correction ([`kitchen_untouched_check.json`](../benchmarks/results/kitchen_untouched_check.json)). So the
  lead for learning is weaker than the registered test says.

## Does this use Vestige?

No. These replays keep the robot's memory in plain arrays. The [first study](KITCHEN_RESULTS.md) checked on two
kitchens that Vestige gives the first robot the same result. I did not repeat that check for this robot.

## Limits

* All limits of the [first study](KITCHEN_RESULTS.md#limits) hold: seven kitchens, perfect seeing, only moved things.
* The seven policies share most of their training kitchens, so the seven differences are not fully
  independent and their p values are approximate.
* Watching is optimistic. The robot sees every thing the person puts down or takes, with no blind spot.
* The new robot walks more: 427 instead of 259 m an hour (robot 4 and robot 1, 12 s).
* With 12 s of notice, where the robot waits makes no clear difference, learned or not.
* The result depends on the speed (0.5 m/s) and the time for a look (2 s), which I did not vary.
* The policy is not reinforcement learning in the strict sense. It learns to predict the next need from
  recordings, and a planner acts on the prediction.

## Run it

```bash
python -m benchmarks.kitchen.fetch
python -m benchmarks.kitchen.study_ahead design
python -m benchmarks.kitchen.study_ahead test
python -m benchmarks.kitchen.check_ahead
```
