# Research direction: joint spatiotemporal retrieval for robot memory

Date: 2026-12-20. Status: plan. No result in this document is claimed until a result file in
`benchmarks/results/` supports it. The experiments are fixed in advance in
[PREREGISTRATION.md](PREREGISTRATION.md).

## 1. The problem in one sentence

A robot that asks its memory "what did I see **on the left shelf** **between 9:00 and 9:15** that
**looks like a red mug**?" needs the nearest memories by meaning *among* the memories inside a 3D box
and a time window. Every recent robot memory system I found answers that question in pieces.

## 2. What current robot memory systems do

I read the code or the paper of each system below. Each one indexes meaning, place and time
separately. The conjunction "this meaning, in this box, in this window" is left to an LLM that calls
one tool per axis, or to a filter applied after a vector search.

| System | Storage | How a compound query is answered | Evaluation |
|---|---|---|---|
| ReMEmbR (NVIDIA; [arXiv 2409.13682](https://arxiv.org/abs/2409.13682), [code](https://github.com/NVIDIA-AI-IOT/remembr)) | Milvus. Caption embedding, position as a 3-dim vector, time as a 2-dim vector (`remembr/memory/milvus_memory.py`) | Three separate retrievers: text (k=5), nearest position, nearest time. An LLM agent combines them | NaVQA: 210 questions on 7 CODa sequences. The processed data is about 335 GB (`eval.md`) |
| RAVEN ([arXiv 2606.25206](https://arxiv.org/abs/2606.25206)) | Visual embeddings with pose and time in a vector database | Retrieval "based on semantic similarity, spatial proximity, or temporal windows", driven by a tool-using VLM loop | NaVQA and RAVEN-QA; a Unitree Go1 deployment |
| eMEM (Inria; [arXiv 2606.03374](https://arxiv.org/abs/2606.03374)) | SQLite (time, structure) + hnswlib (meaning) + R-tree (space) | Separate tools `semantic_search`, `spatial_query`, `temporal_query`. For "what did the robot see near the kitchen recently?" the paper describes HNSW first, then the R-tree filter, then SQLite time constraints | eMEM-Bench v1 on ProcTHOR-10K, 988 probes scored by an LLM judge. The paper's own systems table reports HNSW recall@10 of 0.06 at 10^5 random vectors with ef=50 |
| STAR (UT Austin; ICRA 2026, [paper](https://www.joydeepb.com/Publications/icra2026_memory_action.pdf)) | "Multiple vector indices that allow the agent to query memory along different modalities", following ReMEmbR | VLM chooses temporal or spatial actions step by step | STARBench and a Tiago robot |

None of these papers reports how many of the correct memories a compound query returns, measured
against a brute-force scan. Their benchmarks score end-task answers, often with an LLM judge. A
retrieval miss and a reasoning miss look the same in those scores.

## 3. What the vector-search literature does

Range-filtered approximate nearest neighbour search (RFANNS) is an active database topic.

* KHI ([arXiv 2602.15488](https://arxiv.org/abs/2602.15488)) handles several numeric attributes at
  once. It is a static index evaluated on Laion, MSMarco, DBLP and YouTube-8M, where the attributes
  are image size, word counts, citations, views and likes. Its authors note that few public corpora
  provide both multi-attribute numeric metadata and vectors. Baselines: iRangeGraph and exact
  pre-filtering.
* WoW ([arXiv 2508.18617](https://arxiv.org/abs/2508.18617), SIGMOD 2026) supports incremental
  inserts, for a single attribute.
* Range-valued attributes (containment and overlap predicates) are studied in
  [arXiv 2605.26474](https://arxiv.org/abs/2605.26474).

I found no RFANNS benchmark built from robot or egocentric trajectories. In such data the filter
attributes (where and when) are strongly correlated with the vectors (what was seen): views taken a
metre apart look alike. The usual RFANNS benchmarks draw attributes that are unrelated to the
vectors. Correlation changes which search strategy wins, so results from those benchmarks may not
transfer to robot memory.

## 4. Thesis

Robot memory needs one retrieval operation: nearest by meaning, restricted to a 3D box and a time
window, returning the true top-k. Vestige (to be renamed Vestige) should be judged on that operation,
on real robot trajectories, against the strategies robot systems use today and against the strongest
database baseline.

The contribution I aim for has three parts:

1. **A benchmark.** Compound spatiotemporal queries over real robot trajectories, scored against
   brute force. It measures per-axis retrieval (the ReMEmbR, RAVEN and STAR pattern), post-filtering
   (the eMEM pattern), native payload range filters, and Vestige.
2. **A measured answer to "which filter strategy should a robot memory use?"** This includes the
   possibility that plain payload range filters beat Vestige's Hilbert buckets. The existing
   [NOVELTY.md](NOVELTY.md) already reports range filters 3.7 to 4.9 times faster at 1k to 10k
   points on a live Qdrant. If that holds at scale, Vestige will route through range filters, and I
   will say so.
3. **An engine that returns the exact top-k for compound queries**, runs in-process on a laptop CPU
   (Qdrant Edge), and accepts inserts while it answers queries.

## 5. What would prove the thesis wrong

* Per-axis retrieval, given a generous combiner, recovers most of the brute-force top-10 on real
  robot data (hypothesis H1 fails).
* Post-filtering with a modest over-fetch already reaches high recall (H2 fails).
* Native range filters match Vestige on both recall and latency at every scale (H5). Then the
  contribution is the benchmark and the query semantics, not a new index. That is still useful, but
  it is a smaller claim.

## 6. Constraints that shape the plan

* Hardware: one laptop, Intel i5-1155G7 (4 cores, 8 threads), 7.7 GB RAM, no CUDA GPU. Scales above
  about 1M 384-dim vectors may not fit in memory. Any scale that does not fit is reported as
  "not measured" with the reason.
* Disk: at least 40 GB must stay free. Datasets are downloaded one sequence at a time and deleted
  after embedding. NaVQA (about 335 GB of processed video) is therefore out of scope on this machine.
* Data licences: TUM RGB-D is CC BY 4.0 and needs no account. Datasets that need an account or a
  signed agreement (nuScenes, KITTI, Ego4D, ScanNet, HM3D) need the owner's decision first.

## 7. What I will not claim

* No end-to-end question-answering accuracy, unless an agent is actually run and scored.
* No "state of the art" claim against KHI, iRangeGraph or WoW. Those are static or single-attribute
  C++ indexes evaluated on different data. Comparing against them needs a Linux build and is future
  work.
* No robot-hardware claim. All timings come from the laptop above.
