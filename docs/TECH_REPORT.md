# Technical report: a memory for what a robot saw, where and when

This report collects what has been measured in this repository, what failed, and what is still open.
Every number is copied from a result file in `benchmarks/results/`, written by a script in this
repository. All runs were made on one laptop (8 logical CPUs, 8 GB of memory, Windows 11).

## 1. The problem

A robot that works in the same rooms for weeks is asked questions such as "what stood in this corner
yesterday afternoon?", "have I seen this before?" and "was there really no chair here?". LOCI stores
embeddings with a position and a time, on top of [Qdrant](https://qdrant.tech), and answers by
similarity, place and time in one query. It runs inside the robot's process with Qdrant Edge, or
against a server.

Three questions decide whether such a memory can be trusted:

1. Does a query for a box and a time window return what a full scan would return, and how fast?
2. Does the memory know where the robot *looked*, not only where it *stood*?
3. When may it say "No, it was not there"?

## 2. Filtering by place and time

Registered in [PREREGISTRATION.md](PREREGISTRATION.md), reported in
[FILTER_STRATEGIES.md](FILTER_STRATEGIES.md).

Data: 8,485 stored frames of a real robot (TUM RGB-D Pioneer) with CLIP image embeddings, and
synthetic sets of 20,000 and 200,000 points. Recall@10 is against a full scan.

| Strategy | Recall@10, real | Median latency, real |
|---|---:|---:|
| Hilbert buckets plus exact filter (S1) | 0.997 ± 0.002 | 17.612 ± 3.388 ms |
| Range filters only (S2) | 0.997 ± 0.002 | 0.702 ± 0.095 ms |
| Search first, filter 1,000 results afterwards (S4) | 0.682 ± 0.007 | 3.030 ± 0.386 ms |

* **The Hilbert index, the idea this project started from, is slower than plain range filters at the
  same recall**, by a factor of 25.046 ± 2.487 on the real data and about 18 on both synthetic sets. The
  Edge store now filters boxes with ranges only.
* Filtering inside the search matters. Searching first and filtering afterwards loses results.
* A registered target failed: when more than 20 % of the frames match, recall is 0.979 ± 0.011, below
  0.99.

## 3. Text retrieval with a real embedder

495 paraphrase queries among 9,225 sentences from public, human-labelled test sets
([result](../benchmarks/results/edge_real_eval.md)).

| Mode | Recall@1 | Recall@10 |
|---|---:|---:|
| BM25 | 0.894 ± 0.007 | 0.971 ± 0.011 |
| Dense (all-MiniLM-L6-v2) | 0.911 ± 0.015 | 0.994 ± 0.006 |
| Both, fused | 0.908 ± 0.010 | 0.994 ± 0.004 |

Fusing does not beat the dense model alone. Keyword search is a strong baseline here. This says
nothing about place or time.

## 4. Where did the robot look?

Registered in [SIGHTLINE_PREREGISTRATION.md](SIGHTLINE_PREREGISTRATION.md), reported in
[SIGHTLINE_RESULTS.md](SIGHTLINE_RESULTS.md). Real robot data, 1,629 frames, geometry only.

| Stored with each memory | F1: which frames looked at the box | Says "I looked there" when no frame did |
|---|---:|---:|
| Position, within 6 m | 0.236 ± 0.013 | 0.845 ± 0.032 |
| Position and orientation | 0.729 ± 0.016 | 0.361 ± 0.031 |
| Position, orientation and 48 bytes of depth | 0.833 ± 0.019 | 0.082 ± 0.018 |

Two registered targets failed: F1 of at least 0.90, and at most 0.05 false looks. The query itself is
not new; the results page names earlier work.

## 5. When may a memory say "it was not there"?

Registered in [ABSENCE_PREREGISTRATION.md](ABSENCE_PREREGISTRATION.md), reported in
[ABSENCE_RESULTS.md](ABSENCE_RESULTS.md). Real room scans recorded by hand (ARKitScenes), 40 test
rooms, two object detectors, test run once. *Wrong No* means: of the places with the object, the share
that get a No.

* **Many looks do not multiply.** Take the cases that the product of per-frame misses calls at most 5 %
  likely to be missed. It predicts 0.6 % missed for D-FINE and 1.0 % for OWL-ViT. By the registered
  definition 7.6 % and 12.0 % were missed: 11.9 times [7.4, 17.3] and 11.5 times [5.9, 18.8] as many.
  Forgiving every misplaced or neighbouring box still leaves 3.0 % and 5.7 % (exploratory). On average
  the chance per frame is about right, so multiplying it is what fails (exploratory).
* **How much was seen decides.** Of the places with the object, D-FINE had no detection for it in 40.8 %
  when it saw 5 to 25 % of the place, and in 0.9 % when it saw at least 75 % (exploratory).
* **Low scores help a little.** Using scores below the detection threshold adds 3.0 points [0.7, 5.7] of
  correct Nos at 5 % wrong ones, over a rule that only knows where the camera looked.
* **A published idea does as well as ours.** Our rule is not measurably better than ECROM's evidence term
  plus class frequency (+1.0 points [-0.9, 4.3]). `loci.spatial.absence` therefore uses a simpler form
  of that.

## 6. What did not work

* The Hilbert index gives no speed on Qdrant Edge (section 2).
* 48 bytes of depth are not enough to certify that a place was looked at (section 4).
* The rule the absence study was planned around, which let repeated looks count for less, gave no gain
  on development rooms. Neither did alternating two detectors (section 5).
* A threshold that is safe on average is not safe for each class: with D-FINE seven classes exceed the
  10 % target (section 5).

## 7. Limits

* One laptop. Latencies are not from a robot's computer.
* The robot data are one public dataset recorded in one hall. The absence study uses handheld scans of
  homes, not a robot.
* The annotations of the absence study have gaps. The author looked at 48 confident detections far from
  any annotated object of the class. 14 of them, and at most 20, show a real object that is not
  annotated as that class ([details](ABSENCE_RESULTS.md#are-the-empty-places-empty)).
* No result here shows that a robot does its task better because of this memory. That is not yet
  measured.
* The server clients were tested against an in-process stand-in. A run against a live Qdrant server is
  not yet part of this report.

## 8. Reproduce

Each results page names its script, its commit and its seeds. The absence study needs the
ARKitScenes licence; its results page lists the scripts in order.
