# Plan: a better robot, and can learning beat the best simple rule?

Registered on 2026-12-24. The commit that adds this file is the time stamp. No robot of this plan was
scored on the seven test kitchens before it. Changes after it are listed at the end.

## Why a second study

In the [first study](KITCHEN_RESULTS.md) a memory helped, but a learned policy did not clearly beat a
simple timer. I looked for the reason on the two design kitchens and found that the robot was the
bottleneck, not the policy:

* **It could not break off a walk.** With the true places known, a robot that stood still found 99.6 and
  99.4 %. The same robot with the timer found 97.8 and 98.1 %.
* **It saw only 1 m.** It missed what the person put away on the other side of the kitchen.
* **With 12 s of notice there is little left to learn.** With 4 s, the robot must already stand near the
  next thing, so it must guess where the next need will be.

## This is a second use of the test kitchens

The seven test kitchens were used once, in the first study, and I know their scores and why things were
missed there. I also trained trial versions of the learned policy on them, to score it on the design
kitchens. So this test can say "cross-validated, second use". It cannot say "confirmed in unseen homes".
That needs new recordings.

## The robots, each with one change more

1. **First robot**: as published, with the 20-minute timer.
2. **+ breaks off idle walks** when somebody asks. With nothing to do, it goes back to the middle of the
   kitchen. This holds for all robots below too.
3. **+ watches the person**: it sees each thing that is put down or taken, anywhere in the kitchen,
   also into and out of closed places. This is optimistic: nothing blocks its view.
4. **+ opens each place once** at the start of a session, instead of the timer.
5. **+ waits where the person works**, not in the middle: at the open place from which most of the recent
   activity (faded with 20 s) is within reach in the notice time.

**Learned waiting** replaces the 20 s rule of step 5 by a learned chance for each place, a conditional
logit over 15 features of what the robot saw and was told. The training label is where the next need
really was. For each kitchen, the policy, the habits and the customs are learned from the other eight.

For reference only: follow the person, open doors all the time, know where the next need is, know all
true places. The last two use the future or the truth. They are not upper limits: the planner does not
walk towards a thing that it cannot reach in time.

## Questions

Seven kitchens, one run, 4 s and 12 s of notice. Mean, range and exact two-sided sign-flip test as in the
first study. Three questions, p corrected with Holm's method, supported at 0.05 or less:

1. **Is the better robot better?** Robot 4 minus robot 1, 12 s.
2. **Does it help to wait where the person works?** Robot 5 minus robot 4, 4 s.
3. **Does learning help?** Learned waiting minus robot 5, 4 s.

All three are reported whatever they say. Everything else is descriptive.

## What I expect, and what I tried

On the design kitchens the answers are yes, yes with a few points, and no. All numbers of that run are in
[its file](../benchmarks/results/kitchen_ahead_design.json). Trials without a result file:

* An early version let robots 2 to 4 stop wherever their last walk ended. With 4 s of notice they got stuck
  in a corner, and robot 5 looked 40 points better than it is. The middle of the kitchen is the fair rival.
* A learned policy from one kitchen was 0.5 points ahead in a first prototype. This did not hold up.
* A rule that ranks places by the value of a look was worse than the timer.

## Limits known in advance

All limits of the first study hold. The robot is simulated and names every thing without error. Watching
has no blind spots. With 4 s of notice only open places up to about 1 m away can be reached, so the result depends
on the speed (0.5 m/s) and the time for a look (2 s).

## Changes after registration

None.
