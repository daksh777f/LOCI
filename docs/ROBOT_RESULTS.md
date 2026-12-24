# On a real robot, does the memory say "gone" only when an object is gone? Results

**No, not reliably enough.** The rule missed the limit that I had fixed before I opened the labels
([plan](ROBOT_PLAN.md)). With the better detector it missed by a single case, and the test is small.

The rule: *if nothing was detected, say "gone" only if at least half of the place was seen; else say
"cannot say".* Data: four visits of a robot to one kitchen
([ObChange](https://researchdata.tuwien.ac.at/records/y3ggy-hxp10), Langer et al., TU Wien, CC BY 4.0).

## The registered result

Each visit is cut into five parts. Counted are places of which at least half was seen, and objects
that the same detector had found at that place in another visit.

| | D-FINE | OWL-ViT | Limit |
|---|---|---|---|
| Object is there, memory says "gone" (wrong) | 2 of 15 (13 %) | 4 of 12 (33 %) | at most 10 % |
| 95 % interval, whole objects drawn | 0 to 40 % | 0 to 50 % | |
| Object is gone, memory says "gone" (right) | 116 of 119 (97 %) | 83 of 85 (98 %) | at least 50 % |
| **Verdict** | **does not hold** | **does not hold** | |

The 15 cases come from only four different objects (skillet, bowl, pitcher, coffee can). So D-FINE's
13 % is not clearly above 10 %, and it is not clearly above the 4.8 % of the
[absence study](ABSENCE_RESULTS.md) either. OWL-ViT is worse. Without the condition that the detector
had found the object before, it has 7 wrong answers in 15; D-FINE's numbers do not change.

## Why the wrong answers happened

I looked at the pictures. In every wrong case the object really stands there.

* **D-FINE, skillet:** 51 % of the place was seen, just over the limit. The skillet was cut off by the
  edge of the picture.
* **D-FINE, pitcher:** detected, but with a score of at most 0.34. The limit for a confident detection
  is 0.4.
* **OWL-ViT** scored the skillet below 0.2 in one visit even when it stood in full view for the whole
  part.

So a well-seen place is not enough. The detector must also be able to recognise *this* object from
*this* side.

## What still speaks for asking "how much was seen?"

These numbers describe; they were not part of the decision. The direction of the first one is certain
in advance, because "cannot say" can only remove answers.

* Saying "gone" whenever nothing was detected would have been wrong for 22 of 35 places with the object
  (D-FINE). For 20 of these 22 the rule says "cannot say" instead.
* Over a whole visit, D-FINE gave no wrong "gone" (0 of 7), and 58 of 60 right ones.

## Limits

* One kitchen, one robot, four visits, seven cases of an object that stayed (within 15 cm). The parts
  of a visit are not independent.
* The memory got its places from the labels. A real memory also has wrong places.
* Left out for each detector: 12 places on surfaces without labels, 8 where the object had moved by 15
  to 30 cm.
* Two repairs were needed after the labels were opened and before any result; the plan lists them.

## What I take from it

Do not call this rule safe for a robot at 10 % wrong answers. The rule needs a second condition, about
how well the detector knows the object. I have not tested one: these four visits are used up, so a new
rule needs new recordings.

Every question and answer is in
[`robot_visits.json`](../benchmarks/results/robot_visits.json). The commands are at the end of the plan.
