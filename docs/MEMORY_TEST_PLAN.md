# Plan: an open test for robot memories, with a simulated robot whose eyes repeat their mistakes

Written and pushed before the run on the seven test kitchens. Code: `benchmarks/memory_test/`.

## The question

A robot helps in a kitchen and is told 12 seconds ahead what the person needs. How much does it matter
*which* memory it has, when its eyes miss things and call them by wrong names? And does the answer change
when the eyes make the same mistake again and again, as real detectors do?

## What is fixed

* The people, their things and every movement: HD-EPIC recordings, replayed.
* The robot of [AHEAD_RESULTS.md](AHEAD_RESULTS.md) (robot 4: breaks off idle walks, watches the person,
  opens each closed place once). It is simulated.
* The eyes. A miss depends on the moment, the place and the thing, never on the memory under test. So every
  memory meets the same eyes.
* The habits: the robot counts them itself, the same way for every memory.
* Untouched things. The recordings only label things that somebody moves in a session. On the design kitchens
  81 % (P01) and 73 % (P08) of the things have no label in the next session. In my first two studies such a thing vanished
  for that session, and every memory got false evidence that it was gone. Here a class without a label stays where
  it was at the end of the last session that has one. It may truly have moved off camera; nobody can know.

Only the memory is swapped. It is told what was put down, what was taken away, and what each look showed. It
must answer one question: for each place, is it there?

## The eyes

| | missed | wrong name | repeats |
|:--|--:|--:|:--|
| perfect | 0 | 0 | |
| fresh every look | 12 %, 30 % | 5 % | never |
| half repeat | 12 % | 5 % | for half of the things |
| all repeat | 12 %, 30 % | 5 % | a thing missed at a place stays missed there for the session |

In my [detector study](ABSENCE_RESULTS.md) OWL-ViT never detected 12 % of the things that were seen well, over all
frames of a visit. That supports the row "all repeat". As a rate for one fresh look, 12 % is an assumption: single
frames missed far more. 30 % is a stress value, and 5 % wrong names is an assumption. Things seen while the person moves
them are missed at the same rates.

## The memories

| name | rule |
|:--|:--|
| no memory | only what was seen since the request |
| believes the last look | one look without it ends the belief |
| newest sighting | the last place where it was seen |
| three missed looks | three looks in a row without it end the belief |
| doubt, every look fresh | Bayes' rule, each look a new proof. It does not know that things leave unseen |
| Vestige before | newest match, from sightings only. Vestige had no built-in call for "looked, not there" or "taken away" |
| Vestige, looks fresh | the new `vestige.Presence`: Bayes' rule that also knows that things leave unseen: 6 % between visits (measured on the design kitchens, `memory_test_leave.json`), 0.3 % between looks (a choice) |
| Vestige, looks depend | the same, with half of the misses taken to last for the whole visit (`blind`) |
| *knows every true place* | not a memory. It shows the limit that the eyes set |

Doubt and both new rules are told the rates of misses and of wrong names, and not whether misses repeat.

The new rule is not a new idea. A Bayesian belief that a thing persists, with missed detections, false alarms and a
model of how long things stay, is the persistence filter of
[Rosen, Mason and Leonard (ICRA 2016)](https://david-m-rosen.github.io/publication/persistencefilter-icra/PersistenceFilter-ICRA.pdf).
Mine is a simple relative with fixed leave rates and the option `blind`.

`Vestige before` and the two new rules run as plain
copies, because the engine is slow in thousands of replays.
`study.py engine` replays both design kitchens with the engine itself and counts every request that ends
differently ([`memory_test_engine.json`](../benchmarks/results/memory_test_engine.json)).

## Measures

1. Requests found in time. A find counts only when the thing is truly there and called by its right name.
2. How well belief fits the truth: at each request, for each place where such a thing was seen before, the
   squared error between belief (0 to 1) and truth. It punishes false certainty and useless caution alike.
3. Also reported: how often "gone" (belief below 5 %) is wrong, and how many truly gone things are called gone.
   Either one alone can be won by saying little or by saying much.

## Registered questions

Seven kitchens (P02 to P07, P09), means over three seeds, exact two-sided sign-flip test over kitchens, Holm's
correction over the three.

1. With 12 % missed and all repeating: is the squared error of `Vestige, looks fresh` lower than that of doubt with
   every look fresh?
2. With 12 % missed, fresh every look: does `Vestige, looks fresh` find more in time than Vestige before? This measures
   looks and `gone` together.
3. Is the lead of the doubt rule over the newest sighting smaller when the 30 % misses repeat than when they are
   fresh? A yes is partly built in: a thing that stays hidden cannot be found by anyone, so there is less room for
   every memory. I therefore report the lead divided by the room below the robot that knows every true place, and I
   do not read a yes as proof that repeated errors break the doubt rule.

The smallest value that can come out after Holm is 0.047.

A yes to question 2 does not mean "the best memory". So I will also report, for every kind of eyes, my rule minus the
best simple rival (last look, newest sighting, three missed looks, doubt), in finds and in squared error. The best
rival is picked on the test kitchens themselves, separately for each kind of eyes, which favours the rival. **This
comparison comes first in the report**, before the three questions, because it is the one that a user of a memory needs.
"No difference found" does not mean "equal". I will write that my rule is level with the best simple rival in finds only
when the 90 % t-interval of the difference over the seven kitchens lies between -1 and +1 points. Otherwise I give the
interval and say that it is not settled. One point is my choice of a gap that would matter to a user.

I will also report how far each memory stays below the robot that knows every true place. That distance is what a better
memory could still win; the rest is lost by the eyes. This is a description, not a registered question, and it is
mostly built in: with 12 % of the things hidden for good, nobody can find much more than 88 %.

With seven kitchens, a question passes only if all seven agree or nearly so. One kitchen that goes the other way can be
enough to miss 0.05 after Holm.

## What the design kitchens showed, and what I expect

[`memory_test_design.json`](../benchmarks/results/memory_test_design.json), P01 and P08:

Found in time (%), mean of the two kitchens, with the squared error of the belief in brackets:

| memory | perfect | 12 % fresh | 12 % half repeat | 12 % all repeat | 30 % fresh | 30 % all repeat |
|:--|--:|--:|--:|--:|--:|--:|
| no memory | 85.3 | 76.6 | 73.6 | 72.1 | 65.7 | 58.9 |
| believes the last look | 98.5 (0.022) | 87.3 (0.063) | 85.7 (0.064) | 83.8 (0.075) | 74.3 (0.102) | 68.9 (0.111) |
| newest sighting | 98.2 (0.075) | 88.5 (0.078) | 86.1 (0.104) | 83.5 (0.133) | 79.4 (0.079) | 68.6 (0.165) |
| three missed looks | 98.3 (0.056) | 90.2 (0.042) | 87.0 (0.060) | 83.5 (0.100) | 80.4 (0.052) | 68.8 (0.132) |
| doubt, every look fresh | 98.2 (0.079) | 90.9 (0.047) | 87.1 (0.065) | 83.4 (0.117) | 81.2 (0.066) | 68.4 (0.162) |
| Vestige before | 98.3 (0.075) | 88.1 (0.077) | 85.9 (0.105) | 83.5 (0.151) | 79.2 (0.077) | 68.6 (0.197) |
| Vestige, looks fresh | 98.3 (0.030) | 90.6 (0.032) | 87.3 (0.047) | 83.8 (0.080) | 81.1 (0.039) | 68.9 (0.117) |
| Vestige, looks depend | 98.3 (0.030) | 90.5 (0.077) | 87.1 (0.075) | 83.6 (0.086) | 80.2 (0.126) | 68.6 (0.127) |
| knows every true place | 99.8 | 97.2 | 91.4 | 86.2 | 92.2 | 71.3 |

* I had two candidates for my rule: every look is fresh evidence, or looks of a visit depend on each other. I had
  already seen an earlier version of the second one lose. I fixed how to choose before I ran these two: the lowest squared error, averaged over the five kinds of eyes that make errors and both
  design kitchens. **Fresh won in all five, 0.063 against 0.098**
  ([`memory_test_choice.json`](../benchmarks/results/memory_test_choice.json)). It is the default and the one that the
  questions are about. Both stay in the test.
* So the idea "looks of one visit are not separate proofs", which my detector study supports, did not give a better
  memory here, even when all misses repeat. With half of the misses taken as lasting, it lets go too slowly.
* Three earlier versions were not used. The first forgot that things leave, and the second and third forgot that a
  sighting can carry a wrong name.
* I expect yes to all three questions. For the second I expect about two points.
* **I do not expect my rule to be the best memory for finding things.** On the design kitchens it was level with the best
  simple rival: between 0.3 points behind and 0.3 ahead. Its beliefs were better than those of every simple rival when
  misses were fresh or half repeated, and worse than "believes the last look" with perfect eyes or when all misses
  repeated.
* I expect that no memory gains much over another when misses repeat, and that with perfect eyes all of them are
  about equal.

## Limits known now

* This is the third use of the seven kitchens. The rules above were fixed on P01 and P08 only. Before this plan I ran
  the replay with untouched things kept in place on all seven, with perfect eyes, to check my two earlier studies
  (`benchmarks/memory_test/untouched.py`). None of the memories of this test took part in that run.
* The robot, its eyes and its errors are simulated. Only the people are real.
* The size of every difference depends on the miss rates and the 5 % wrong names, which are partly assumptions. With
  perfect eyes the memories hardly differ.
* Errors here repeat within a session and a place. A real detector may also recover from another side.
* `gone` ends the belief completely. That is wrong for two alike things at one place, or for a wrong name.
* `Presence` reads all matching sightings and looks on each question, and it is not tested on a real Qdrant server.
* I chose the new rule on the design kitchens after four versions.
* One robot, one way of using the memory. Another robot may rank the memories differently.
