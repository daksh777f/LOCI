# Can your rule say "it was not there"?

A robot's memory has no detection of a chair in a corner. Was there no chair, did the robot hardly look,
or did the detector miss it? A rule gives every such question one number: how surely the object was
absent. This benchmark measures how many correct Nos a rule gives while wrong Nos stay at 5 % and 10 %.

* **Data:** real room scans with annotated furniture (ARKitScenes, recorded by hand, not by a robot).
  40 test rooms, 29 development rooms, 15 classes, two detectors.
* **Useful No:** of the places without the object, the share that get a No.
* **Wrong No:** of the places with the object, the share that get a No.

## Where the known rules stand

Mean of the two detectors on the 40 test rooms, from
[`absence.json`](../results/absence.json) ([all rules, with intervals](../results/absence.md)):

| Rule | Useful No at 5 % wrong No | At 10 % |
|---|---:|---:|
| Low scores plus coverage (ours) | 49.6 % | 62.2 % |
| ECROM's term plus class frequency | 48.6 % | 61.2 % |
| Coverage and class, no scores | 46.5 % | 61.6 % |
| ECROM's term alone | 39.5 % | 51.2 % |
| Every frame an independent look | 38.3 % | 49.2 % |
| Share of the place seen | 34.7 % | 47.0 % |

The first two are not measurably apart. ECROM's term is our own implementation of one part of
[that system](https://arxiv.org/abs/2610.00330); its authors did not check it.

## Test your own rule

```python
# my_rule.py
def evidence(q):                    # q: a dict of arrays, one value per question
    return q["seen"] - q["score"]   # higher = more surely absent
```

```bash
python -m benchmarks.absence.bench my_rule.py
```

The command prints your rule beside the known ones, with a 95 % interval for each difference on the
same resampled rooms.

| In `q` | Meaning |
|---|---|
| `class_id`, `class_name` | The object asked about |
| `side`, `window` | Side of the square place in metres; seconds asked about (0: the whole recording) |
| `seen`, `free`, `occupied` | Shares of the place that were seen, seen to be empty, or hit by a depth ray |
| `looks`, `best_look` | Frames that saw at least 5 % of the place; the largest share seen in one frame |
| `score`, `score_near` | Best detector score of the class inside the place, and within reach of it |
| `frames_with_score` | Frames in which the detector gave the class any score inside |
| `reported` | A confident detection. The benchmark never lets a rule say No there |

A rule that learns also defines `fit(q)`. It receives the development rooms with the answers in
`q["present"]` and the room number in `q["room"]`, and returns anything; `evidence(q, fitted)` then
receives it. [`example_rule.py`](example_rule.py) does this in a few lines.

## Get the data

The recordings belong to Apple and are not in this repository. Read and accept the
[ARKitScenes licence](https://github.com/apple/ARKitScenes/blob/main/LICENSE) first. The scripts fetch
only the needed files, detect the objects, and keep depth, poses and detections, not the pictures.

```bash
pip install -r benchmarks/absence/requirements.txt
python -m benchmarks.absence.process_rooms test       # 1.7 GB of downloads
python -m benchmarks.absence.process_rooms reserve    # stands in for recordings with too few frames
python -m benchmarks.absence.features test
python -m benchmarks.absence.features reserve
# only for rules with fit(): the same two commands with development and development_extra, 1.3 GB
```

`models.json` lists the three detector files with their addresses and checksums. Put them into
`benchmarks/data/absence/models/` under the names given there; the script refuses any other file.

D-FINE ran on an Intel GPU through OpenVINO. Without one, set `ABSENCE_DFINE_ON_CPU=1`. The scores can
then differ slightly from ours.

## Please keep in mind

* The test rooms were blind only for our registered run. Whoever tunes on them now can overfit, so say how
  you chose your rule, and prefer the development rooms.
* The annotations have gaps: of 48 confident detections far from any annotation, 14 to 20 showed a real
  object ([details](../../docs/ABSENCE_RESULTS.md#are-the-empty-places-empty)).
* Furniture-sized objects, handheld scans, two detectors. Nothing here shows that a ranking carries over
  to a robot.

Results of new rules are welcome as a pull request, also when they do not beat the ones above.
