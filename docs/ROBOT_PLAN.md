# On a real robot, does the memory say "gone" only when an object is gone? Plan

**The results are in [ROBOT_RESULTS.md](ROBOT_RESULTS.md).**

I wrote this before I opened the labels of the four test visits. The commit time on GitHub shows
when. The result will be published, also if it is bad.

## Question

In the [absence study](ABSENCE_RESULTS.md) I found a rule of thumb after the test run, so it was
never tested on new data: *if nothing was detected, answer "gone" only if at least half of the place
was seen; else answer "cannot say".* That study used furniture and rooms that people scanned by hand.
Here the same rule meets small objects and the camera of a real robot.

## Data

[ObChange](https://researchdata.tuwien.ac.at/records/y3ggy-hxp10) (Langer et al., TU Wien, CC BY 4.0).
A Toyota HSR robot drove through one kitchen several times. Between the visits, people moved,
removed and added objects of the YCB set. Visits 2 to 6 have labels.

* **Visit 3 is development.** I know its labels and used it to write and check this code.
* **Visits 2, 4, 5 and 6 are the test.** Known before: file names, sizes, and which surfaces have
  labels. Surface 1 has labels only in visits 3 and 6.

## Questions to the memory

The memory holds the labelled places of all other visits. For each test visit it is asked: *is this
object still at this place?* Places of one object closer than 15 cm (horizontal) are one place.

| Truth | When |
|---|---|
| there | the visit has a label of this object within 15 cm |
| gone | the visit has labels on this surface, but none of this object within 30 cm |
| left out, counted | the surface has no labels in this visit; the object lies 15 to 30 cm away; an object with the same detector name lies within 15 cm; the detector has no name for the object |

Each visit is cut into five equal parts, as if the robot had only passed by. Each part is one
question, because in a whole visit nearly everything is seen.

## The rule

1. **Detected:** the detector finds the object's name with a confident score within 15 cm of the
   place. The answer is "there". Confident is 0.4 for D-FINE and 0.2 for OWL-ViT, as in the study.
2. **Not detected, and at least half of the place was seen:** "gone".
3. **Otherwise:** "cannot say".

The place is a box of 20 x 20 x 10 cm. A point is seen if it is in the picture and the depth image
shows nothing in front of it (allowance 5 cm + 2 %, as in the study). The study measured this
on a 3D grid of the room; the box is new, because the objects are small.

## What decides

Per detector, on parts, for objects that **this detector had detected at that place in another
visit**. A real memory holds only such objects.

* **Wrong "gone":** of the well-seen cases where the object is there, at most 10 % get "gone".
* **Useful "gone":** of the well-seen cases where the object is gone, at least 50 % get "gone".
* The rule **holds** for a detector if both are true. If one of the two groups has fewer than 10
  cases, the answer is **too few cases**.

The study had 4.8 % wrong "gone" for D-FINE when at least half of the place was seen. 10 % is the
level the study used for its bound.

Also reported, without a decision: all places (also those that the detector never found), whole
visits, how many wrong "gone" answers "cannot say" prevented, everything left out, and a 95 %
interval that draws whole objects.

## Checks before the labels are opened

* **Same map.** Counters and cupboards of each visit must lie within 5 cm (horizontal) and 3 cm
  (height) of visit 3 (`align.py`). A visit that fails is left out completely.
* **Names** are fixed in `names.py` for all numbers of the official YCB list. In a first try on visit
  3 my list lacked nine objects. One of them, the skillet, was in that visit; its names were added
  after I had seen that.
* On visit 3, 1 of 13 well-seen cases had no detection by D-FINE and 2 of 13 by OWL-ViT.

## Two repairs after the labels were opened, before any result

The first run stopped at a check of the label files, before it computed anything. The rule, the
names and the limits did not change.

* In visit 6 a soup can stands on a coffee can, 13 cm above the counter. My check allowed 12 cm
  between a label and its surface. It now allows 30 cm for objects on objects. A place that high
  still counts as "surface not labelled", as before.
* The label files of surface 1 in visits 2, 4 and 5 exist, but they are empty. The code would have
  read that as "checked and empty". It now leaves them out, as the table above says.

## Limits known now

* One kitchen, one robot, about six objects in a visit. This is a **case study**. It can show that the
  rule fails; it cannot prove that it works for robots in general.
* The five parts of a visit, and the same object in several visits, are not independent.
* "Gone" means "no longer at this place". The object can be elsewhere in the kitchen.

## Run it

```bash
pip install -r benchmarks/absence/requirements.txt
python -m benchmarks.robot.fetch labels
for v in 2 3 4 5 6; do                          # each recording is about 2 GB
  python -m benchmarks.robot.fetch $v           # hours: the server is slow
  python -m benchmarks.robot.extract $v
  python -m benchmarks.robot.detect $v          # models as in benchmarks/absence/README.md
  python -m benchmarks.robot.align $v
done
python -m benchmarks.robot.evaluate test
```
