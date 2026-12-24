# Plan: which memory makes a robot find things in time?

Registered on 2026-12-24, before any of the seven test kitchens was replayed. The commit that adds this
file is the time stamp. Changes after it are listed at the end.

## Question

A person will need a thing in 12 seconds. A robot in the same kitchen is told the kind of thing. Does its
memory let it find the thing in time, and which part of the memory makes the difference?

No rubric and no judge decide this. The score is a difference in the world: at the moment the person
really picked the thing up, had the robot found it or not?

## Why a replay gives an exact answer

The world is a recording. It runs on whatever the robot does. So I can replay the same days with one
part of the memory taken away, and nothing else differs. The change in the score is then caused by that
part. As a check, a placebo takes the memory away and puts an equal one back: it must change no request.

## Data

[HD-EPIC](https://hd-epic.github.io/): nine people in their own kitchens over several days, with the
time, 3D position and piece of furniture for every object movement (CC BY 4.0 on the
[publisher's page](https://data.bris.ac.uk/data/dataset/3cqb5b81wk2dc2379fx1mrxh47)).
`benchmarks/kitchen/fetch.py` downloads the two annotation files and checks them.

**Real:** the people, the things, every movement and its time, the kitchens, and what was needed when.
**Simulated:** the robot, its travel (0.5 m/s in a straight line) and its eyes. It sees everything on
open surfaces within 1 m and in a closed place it opens. It names the kind of thing without error. It
does not know which plate a plate is.

## Rules

* A request is a real pick-up of a thing that lay still when the robot was asked, 12 s before.
* It counts as found in time if the robot sees a thing of that kind before the person picks it up.
* One kitchen is one replay over all its days. The memory is kept between sessions.
* When asked, the robot goes where the chance per second is highest. The chance combines the last place
  seen, trust that fades with time, and habits: how often the kind of thing was seen in each place.
* When idle, it opens the nearest closed place it has not looked into for 20 minutes.

## Design and test

P01 and P08 were used to choose everything: the 12 s, the fading of trust, the 20 minutes, the code. They
are not in the result. The test is one run on P02, P03, P04, P05, P06, P07 and P09. Habits from other
people's kitchens come from P01 and P08 only.

I had already seen totals for all nine kitchens: videos, days, objects, movements and places.

## Comparisons

The unit is the kitchen, seven in all. Each comparison gives the mean difference, its range, and an exact
sign-flip test (two-sided; the smallest possible p is 0.016).

**Primary:** share found in time with full memory, minus the same with no memory from before the request.
Supported if the mean is above zero and p is at most 0.05.

**Secondary, descriptive, no correction for several tests:**

1. Full memory against the last place only, and against habits only.
2. True place known against full memory: what a perfect memory could still add.
3. Looking around when idle against never doing so.
4. A learned rule for looking around against the clock rule (see below).
5. The same scores for things that lay in a closed place.
6. Why things were missed: never saw one; saw it before but knows no place; names a wrong place; knows
   a right place but came too late.
7. The primary comparison with 8 s and with 20 s of notice.

## The learned policy, and why I expect little from it

I first tried to learn the whole policy by reinforcement learning. On the design kitchens it did not
beat the planner with the clock rule:

* A network trained on exact counterfactual returns, from nothing or as a correction to the planner,
  stayed below its hand-made rival in both kitchens.
* Direct policy search over 11 parameters gained 0.4 to 1.7 points in the kitchen it was trained on and
  lost 0.9 to 1.5 points in the other one (0.968 to 0.959, 0.939 to 0.924 or 0.930).

So this is not a study of a learned policy that wins. The test includes one learned policy, searched on
P01 and P08 together with three seeds and averaged, and I report it whatever it does.

## Limits known in advance

* Only things that were moved are annotated, so everything the robot sees will be used. A real kitchen
  holds many things that nobody touches, which makes remembering harder.
* Seeing is perfect. A real detector misses things and confuses kinds.
* In P01 and P08, 3 and 8 % of the movements start somewhere else than the thing was last put.
* A stale memory costs only time here. Nobody is handed a wrong thing.
* Finding is counted, not grasping or handing over.

## Changes after registration

The rules, the code and the comparisons did not change. Two corrections to the text (2026-12-24, after
the test):

* The section on the learned policy says that a trained network stayed below its rival "from nothing or
  as a correction". My logs show only one training round of the correction, after which I stopped. It was
  below the planner in both kitchens then, but one round is too little for a conclusion.
* The numbers of the policy search in that section come from a prototype. They have no result file in
  this repository.
