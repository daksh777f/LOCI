# Real-data evaluation

> **LEXICAL STAND-IN. NOT A SEMANTIC RESULT.** The embedder below hashes words into a
> vector; it cannot match meaning. Treat every number here as a keyword-overlap baseline,
> and do not quote it as evidence about semantic memory.

Embedder: **hash-bow-384 (stand-in, not a semantic model)** (NOT a semantic model: lexical stand-in). hash stand-in requested.
Datasets: STS-B test, MSRP test, SICK test (public, human-labelled, SHA-256 verified). Engine: Qdrant Edge on this machine.

## 1. Retrieval: 495 paraphrase queries, each with one correct answer among 9,225 real sentences

| mode | recall@1 | recall@10 | MRR@10 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| bm25 (Qdrant Edge sparse) | 0.899 | 0.976 | 0.927 | 1.29 | 2.34 |
| dense | 0.782 | 0.857 | 0.808 | 2.02 | 3.57 |
| hybrid RRF (dense + bm25) | 0.79 | 0.988 | 0.867 | 3.31 | 4.91 |

### Variation across 5 query samples (mean ± 95 % interval)

| mode | recall@1 | recall@10 | MRR@10 |
|---|---:|---:|---:|
| bm25 (Qdrant Edge sparse) | 0.894 ± 0.007 | 0.971 ± 0.011 | 0.921 ± 0.007 |
| dense | 0.767 ± 0.028 | 0.846 ± 0.026 | 0.797 ± 0.026 |
| hybrid RRF (dense + bm25) | 0.777 ± 0.025 | 0.988 ± 0.007 | 0.857 ± 0.018 |

Hybrid minus BM25, paired by seed: recall@1 -0.117 ± 0.023, recall@10 +0.017 ± 0.01. An interval that excludes zero means the difference is unlikely to be sampling noise; one that includes zero means no measurable difference.
Answer-gate ROC-AUC across seeds: 0.888 ± 0.013.

## 2. Duplicate detection vs. human judges (MSRP, 1,725 pairs, 66.5% judged same)

ROC-AUC **0.746**; best F1 0.821 at cosine 0.498.

| cosine threshold | pairs merged | precision (same) | false merges (of different pairs) | recall (same) |
|---:|---:|---:|---:|---:|
| 0.95 (DEDUPE) | 0.8% | 100.0% | 0.0% | 1.2% |
| 0.85 (look-alike band) | 14.2% | 90.6% | 4.0% | 19.4% |

Text similarity alone confuses related-but-different statements; on the device a merge additionally requires the same place (and the cloud the same time window), which this text-only test cannot credit.

## 3. Abstention: 995 queries, 495 answerable, the rest with their answer removed

Gate confidence separates answerable from unanswerable with ROC-AUC **0.894**. At threshold 0.5: answers 84.2% of answerable and 12.0% of unanswerable queries; 78.8% of given answers are the correct sentence.

## 4. Embedder sanity (Spearman vs. human similarity)

STS-B 0.488, SICK 0.525. This is a lexical stand-in, so low correlation is expected: it only matches shared words. Run with a real model (--embedder fastembed) for semantic results.

Device footprint of the evaluation shard: 9,225 memories, 515.4 MB on disk. Embedding 8002.3 sentences/s, ingest 877.8/s.
