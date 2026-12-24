# Engine repair in 0.4.0: what was wrong and what changed

I compared the code before and after the repair, side by side on one machine. The comparison is with my
own earlier code, not with another system.

**Data:** synthetic. Random 128-dimensional unit vectors, random places, times spread over one day.
**Engine:** `LocalVestigeClient`, the in-memory store. The clients for a Qdrant server have the same
changes, covered by unit tests and by tests against a real server in CI. [Their speed](#on-a-qdrant-server) is
measured further down.

| 10,000 memories | Before | After | Times faster (95 % interval) |
|:--|--:|--:|:--|
| Search inside a box | 86.7 ms | 1.13 ms | 79.3 ± 25.5 |
| Search inside a box and a time window | 62.0 ms | 2.50 ms | 66.3 ± 51.8 |
| Insert one memory | 228.6 ms | 0.79 ms | 437 ± 338 |

| 1,000 memories | Before | After | Times faster (95 % interval) |
|:--|--:|--:|:--|
| Search inside a box | 24.8 ms | 0.86 ms | 32.2 ± 11.5 |
| Search inside a box and a time window | 17.3 ms | 0.53 ms | 34.2 ± 9.6 |
| Insert one memory | 25.8 ms | 0.32 ms | 85.0 ± 83.8 |

| Right results in the top 10, with recency on (half-life one hour) | Before | After |
|:--|--:|--:|
| 1,000 memories | 24.9 % | 100 % |
| 10,000 memories | 13.3 % | 100 % |

"Right" means equal to a full scan that scores every memory with Vestige's own recency formula. This is
the repair of a fault, not a lead over anyone.

## On a Qdrant server

The same comparison with `VestigeClient` and a real Qdrant 1.18.3 server, in Docker on the same laptop
([`engine_repair_server.json`](../benchmarks/results/engine_repair_server.json)):

| 10,000 memories | Before | After | Times faster (95 % interval) |
|:--|--:|--:|:--|
| Search inside a box | 66.7 ms | 17.2 ms | 4.4 ± 1.8 |
| Search inside a box and a time window | 65.8 ms | 18.6 ms | 4.0 ± 1.8 |
| Insert one memory | 359.5 ms | 28.5 ms | 12.5 ± 3.6 |

| 1,000 memories | Before | After | Times faster (95 % interval) |
|:--|--:|--:|:--|
| Search inside a box | 57.6 ms | 19.9 ms | 3.2 ± 1.8 |
| Search inside a box and a time window | 47.3 ms | 11.1 ms | 4.3 ± 1.8 |
| Insert one memory | 59.0 ms | 22.2 ms | 2.7 ± 0.8 |

With recency on, the right results in the top 10 rose from 24.9 % to 100 % (1,000 memories) and from 13.3 % to
100 % (10,000 memories).

The gain is smaller than in memory, because every call also pays for the trip to the server. The laptop had about 0.3 GB of free
memory before the run and the container was limited to 1,200 MB, so the times are high and the intervals wide. On a free
machine both versions may be faster. The client (1.20.1) warned that it is newer than the server supports.

**On Windows, write `127.0.0.1` and not `localhost`.** Python lost about two seconds for each new connection with
`localhost`, because it tried IPv6 first and the container listened only on IPv4.

## The faults

**Box search was slow.** A box became a list of Hilbert buckets, and the exact check came after the
search, so the search had to be widened again and again. [FILTER_STRATEGIES.md](FILTER_STRATEGIES.md)
had already shown that plain ranges are faster at the same recall. They are now the default.

**Inserts slowed down as the memory grew.** To link a new memory to the previous one of its scene, the
client read the whole scene. It now asks for the newest one.

**Recency ranking was wrong.** The search took the most similar page and re-ordered it by age. A fresh
memory that was a little less similar was never on that page. The search now repeats on the time span in
which an unseen memory could still win, and stops when there is none
(`vestige/temporal/exact_topk.py`). Tests compare it with a full scan for cosine, dot product and
euclidean distance, with boxes, time windows and consolidated summaries. The result is exact when the
index is exact; an approximate index can still miss a neighbour.

**Age could raise a score.** A negative score, such as a negated euclidean distance, was multiplied by a
factor below 1 and so moved up. Older memories won. Age now always lowers a score.

## What you may notice

Recency is now **off by default**. Ranked exactly, a half-life of one hour lets almost anything seen today
beat a perfect match from yesterday, which is rarely what a robot wants. Switch it on with a half-life
that fits the task:

```python
from vestige.temporal.decay import lambda_from_half_life

client = LocalVestigeClient(vector_size=128, decay_lambda=lambda_from_half_life(3_600_000))
```

## How it was measured

`python benchmarks/engine_repair.py --old PATH_OF_THE_OLDER_CHECKOUT`; results in
`benchmarks/results/engine_repair.json`. Five rounds, each with new random data. Both versions run on the
same data one after the other, in changing order.

Other programs used most of the machine's cores during the run. The times in milliseconds are therefore
higher than on an idle machine, and the intervals are wide. The ratio is computed within each round.
