# Real-data evaluation

Embedder: **fastembed:sentence-transformers/all-MiniLM-L6-v2** (learned semantic model). fastembed.
Datasets: STS-B test, MSRP test, SICK test (public, human-labelled, SHA-256 verified). Engine: Qdrant Edge on this machine.

## 1. Retrieval: 495 paraphrase queries, each with one correct answer among 9,225 real sentences

| mode | recall@1 | recall@10 | MRR@10 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| bm25 (Qdrant Edge sparse) | 0.899 | 0.976 | 0.927 | 1.27 | 1.74 |
| dense | 0.909 | 0.994 | 0.941 | 1.81 | 2.56 |
| hybrid RRF (dense + bm25) | 0.909 | 0.992 | 0.942 | 3.37 | 4.54 |

### Variation across 5 query samples (mean ± 95 % interval)

| mode | recall@1 | recall@10 | MRR@10 |
|---|---:|---:|---:|
| bm25 (Qdrant Edge sparse) | 0.894 ± 0.007 | 0.971 ± 0.011 | 0.921 ± 0.007 |
| dense | 0.911 ± 0.015 | 0.994 ± 0.006 | 0.943 ± 0.011 |
| hybrid RRF (dense + bm25) | 0.908 ± 0.01 | 0.994 ± 0.004 | 0.941 ± 0.008 |

Hybrid minus BM25, paired by seed: recall@1 +0.013 ± 0.009, recall@10 +0.022 ± 0.012. An interval that excludes zero means the difference is unlikely to be sampling noise; one that includes zero means no measurable difference.
Answer-gate ROC-AUC across seeds: 0.966 ± 0.005.

## 2. Duplicate detection vs. human judges (MSRP, 1,725 pairs, 66.5% judged same)

ROC-AUC **0.736**; best F1 0.818 at cosine 0.6370000243186951.

| cosine threshold | pairs merged | precision (same) | false merges (of different pairs) | recall (same) |
|---:|---:|---:|---:|---:|
| 0.95 (DEDUPE) | 9.4% | 92.0% | 2.2% | 13.1% |
| 0.85 (look-alike band) | 39.7% | 83.1% | 20.1% | 49.6% |

Text similarity alone confuses related-but-different statements; on the device a merge additionally requires the same place (and the cloud the same time window), which this text-only test cannot credit.

## 3. Abstention: 995 queries, 495 answerable, the rest with their answer removed

Gate confidence separates answerable from unanswerable with ROC-AUC **0.963**. At threshold 0.5: answers 94.7% of answerable and 13.4% of unanswerable queries; 81.9% of given answers are the correct sentence.

## 4. Embedder sanity (Spearman vs. human similarity)

STS-B 0.82, SICK 0.771. Published STS-B for all-MiniLM-L6-v2 is about 0.82; a large gap would mean the model or pipeline is wrong.

Device footprint of the evaluation shard: 9,225 memories, 515.5 MB on disk. Embedding 304.6 sentences/s, ingest 928.3/s.
