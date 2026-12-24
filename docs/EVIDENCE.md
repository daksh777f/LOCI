# What was tested, and what came out

The short version is in the [README](../README.md#the-evidence).

## Vestige Edge, an offline-first memory and intelligence platform (Qdrant Edge)

> **A robot's memory is a place and a moment, so deciding what to send, what is a duplicate and
> what is a conflict are geometric questions. Only surprise crosses the wire.**

Every robot keeps its own searchable [Qdrant Edge](https://qdrant.tech/edge/) shards, works fully
offline, decides on the device what is worth syncing, and gets fleet knowledge pushed back down.
Devices run as **separate processes** (or machines) syncing over HTTP to a cloud that can be a
**Qdrant Server**. A live inspector shows every Qdrant call the fleet makes.

<p align="center">
  <img src="assets/edge-mission-control.png" alt="Mission control: fleet with process devices, map, Qdrant Edge inspector" width="95%">
</p>

```bash
make setup     # no Docker, no Qdrant Server, no API key
make fleet     # mission control + 2 edge-device processes at http://127.0.0.1:8765
make verify    # 12 checks on synthetic ground truth, fails loudly
make eval      # public human-labelled datasets (STS-B, MSRP, SICK), SHA-256 pinned
make eval-real     # same, with all-MiniLM-L6-v2 (downloads the model)
make eval-spatial  # spatiotemporal accuracy vs brute force (synthetic, minutes)
```

| Measured | Result | Data |
|:--|:--|:--|
| **Spatiotemporal correctness.** Top-10 recall vs brute force for "memories inside this 3D box and time window" (8 seeds, 20,000 states each, 9 box and window sizes) | **100%** top-10 recall, **100%** set recall and precision. Class precision@10 **88.5 ± 1.9%**, equal to the exact oracle. A plain vector search with a post-filter reaches 1.2% (k=10) to 66.8% (k=1000). Chance: 8.3%. [result](../benchmarks/results/spatiotemporal_accuracy.md) | synthetic, brute-force ground truth |
| Text paraphrase retrieval on Qdrant Edge: 495 queries among 9,225 unique sentences from the STS-B, MSRP and SICK test sets (5 query samples) | all-MiniLM-L6-v2: dense recall@1 0.911 ± 0.015, recall@10 0.994 ± 0.006. BM25 alone: 0.894 ± 0.007 and 0.971 ± 0.011. Hybrid: 0.908 ± 0.010 and 0.994 ± 0.004. [result](../benchmarks/results/edge_real_eval.md) | public, human-labelled, real embedder (STS-B Spearman 0.82) |
| Answer gate: answerable vs unanswerable questions (same data) | ROC-AUC 0.966 ± 0.005; at threshold 0.5 answers 13.4% of unanswerable questions (reported, not hidden) | public, human-labelled, real embedder |
| Bytes sent vs sending everything / events kept | **14.7%** / **100%** (place-blind dedupe: 88%) | synthetic ground truth |
| Device process crash (`kill -9`) mid-outage | restart, backlog delivered, nothing lost | end-to-end test |
| Conflict engine on labelled pairs | 80 / 80 | synthetic ground truth |

**What these numbers do and do not show.**

* The text rows measure paraphrase retrieval on text. They say nothing about place or time.
* Fusion does not beat the dense model alone: hybrid and dense are within noise at recall@1 and
  recall@10 (their 95% intervals overlap). Hybrid beats
  BM25 by +0.013 ± 0.009 at recall@1 and +0.022 ± 0.012 at recall@10. Its median latency is 3.37 ms, against 1.81 ms for dense (first query sample).
* BM25 alone already reaches recall@10 0.971. Keyword search is a strong baseline on this data.
* The spatiotemporal row is a controlled test on synthetic trajectories. It shows the index returns exactly
  what a brute-force scan returns. It does not show accuracy on a real robot or real video.
* The earlier "recall@10 0.988" figure came from a lexical hashed stand-in embedder, not a language model.
  That run is kept as `edge_real_eval_standin.md` and is labelled as a keyword baseline.
* Methods, baselines, seeds and limitations: [docs/BENCHMARKS.md](BENCHMARKS.md).

Read the [platform guide](EDGE_PLATFORM.md) (goal-by-goal mapping, Qdrant features,
data honesty, **known limitations**), the [demo script](DEMO_SCRIPT.md), or watch the
[2-minute recording](assets/edge-demo.webm).



## Does a memory help a robot? A test on seven real kitchens

I replayed 32 hours of real people working in seven kitchens (HD-EPIC) with a simulated robot. It was
told what the person needs 12 seconds ahead. **With its memory it found 90.7 % of the things in time.
With that memory taken away, and nothing else changed, it found 72.0 %** (averages over the kitchens,
10,122 pick-ups in all). Memory helped in all seven kitchens (p = 0.016, plan registered first, one run).

What did not work is in the report too: a learned rule for looking around was not clearly better than a
simple clock, and knowing habits added little to the last place seen.

**The next step fixed the robot. Learning then had a small lead, not yet confirmed.** A robot that breaks off idle walks,
watches the person and opens each place once found 96.2 % instead of 90.0 %. With only 4 seconds of notice,
a policy that learned where the next need will be found 57.5 % and a simple rule chosen in advance 56.6 %.
The policy was ahead in all seven kitchens, but the lead depends on which simple rule it meets, and this is a
second use of the same kitchens. New homes must confirm it. **A later check made that lead weaker:** things that
nobody moved had vanished from the replay, and with them left in place the lead is 0.7 points, in six of seven
kitchens (p = 0.062). The gains of the memory (18.5 points) and of the better robot (6.0) stay. The replays use plain arrays, not Vestige:
[docs/AHEAD_RESULTS.md](AHEAD_RESULTS.md).

The robot, its travel and its perfect eyes are simulated. All numbers and limits of the first study:
[docs/KITCHEN_RESULTS.md](KITCHEN_RESULTS.md).

**What if the eyes make mistakes?** Vestige can now store "I looked, and it was not there":

```python
from vestige import LocalVestigeClient, Presence, WorldState

cup, now = [1.0, 0.0, 0.0, 0.0], 1_700_000_000_000
memory = Presence(LocalVestigeClient(vector_size=4), LocalVestigeClient(vector_size=4))
memory.saw(WorldState(x=0.2, y=0.5, z=0.1, timestamp_ms=now, vector=cup))
memory.looked(0.2, 0.5, 0.1, now + 60_000, vector_size=4)  # looked again, no cup
print(memory.where(cup)[0].belief)  # lower than before the look
memory.gone(0.2, 0.5, 0.1, now + 120_000, cup)  # somebody took it
print(memory.where(cup))  # []
```

I gave this and other memories the same day, robot and faulty eyes. With 12 % of things missed at random, storing looks
and "somebody took it" together found 1.7 points more in time than the old Vestige (6 of 7 kitchens). With perfect
eyes, or when the same misses always repeat, it found slightly fewer (0.2 to 0.6 points). It is **not** better at
finding things than the best simple rule. The robot and its eyes are simulated:
[docs/MEMORY_TEST_RESULTS.md](MEMORY_TEST_RESULTS.md).

How often do real misses repeat? I measured two detectors in 70 scanned rooms: about 40 % of the misses last when the
camera looks again from the same side a few seconds later. Whether another angle helps is not settled:
[docs/NEW_VIEW.md](NEW_VIEW.md).

## When may a memory say "it was not there"?

A memory that detected no chair may have seen an empty corner, may never have looked there, or may have
missed the chair. I tested on 40 real room scans (ARKitScenes, recorded by hand, not by a robot) with
two object detectors. The plan was [registered](ABSENCE_PREREGISTRATION.md) before the test rooms
were downloaded, and the test ran once.

![Predicted and observed misses](../benchmarks/results/absence_misses.svg)

* **Many looks do not multiply.** Take the objects that D-FINE should almost never miss, judged by
  multiplying the misses per frame. The product predicts 0.6 % missed; 7.6 % were. Forgiving every
  misplaced or neighbouring box still leaves 3.0 %. OWL-ViT: 1.0 % predicted, 12.0 % and 5.7 % missed.
* **How much was seen decides.** Of the places with the object, D-FINE had no detection for it in 40.8 %
  when it saw 5 to 25 % of the place, and in 0.9 % when it saw at least 75 % (computed after the
  registered test).
* **My own rule is not measurably better than a published idea** (ECROM's evidence term) that also knows
  how common each class is, so the library uses a simpler form of that one.

`vestige.spatial.absence` answers *yes*, *no* or *cannot say*, with a threshold that keeps wrong Nos below a
target on average over rooms (of the places with the object, the share that get a No). The average does
not protect each class: all results and limits are in
[docs/ABSENCE_RESULTS.md](ABSENCE_RESULTS.md).

I then tested the simplest rule from that study on recordings of a real robot, with the limit fixed
before. It failed: [docs/ROBOT_RESULTS.md](ROBOT_RESULTS.md).

```python
from vestige.spatial.absence import AbsenceRule, LowScoreEvidence, choose_threshold

# Labelled places: class, best detector score there, share seen, was it there, floor area in m2
evidence = LowScoreEvidence.fit(label, top_score, seen, present, area)
# Other labelled rooms, not the ones above
s = evidence(label2, top_score2, seen2, area2)
rule = AbsenceRule(evidence, choose_threshold(s, present2, room2, target=0.1), detection=0.4)

rule.answer("chair", top_score=0.05, seen_fraction=0.8, area_m2=1.0)  # Answer.NO or CANNOT_SAY
```
