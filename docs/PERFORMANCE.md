# Performance

I publish what I measure, including where Vestige loses.

**The table below describes the engine before the 0.4.0 repairs**, which changed box search, inserts
and recency ranking. Old and new code, measured side by side:
[docs/ENGINE_REPAIR.md](ENGINE_REPAIR.md). The numbers in the table come
straight from `benchmarks/results/retrieval_latest.json` (in-memory
`LocalVestigeClient` backend, 128-dim vectors, 500 queries per scenario, seed 42,
Apple Silicon / arm64, Python 3.14). Latency depends heavily on query type:
**label-filtered retrieval (a `scene_id` keyword filter with no spatial or
temporal bounds, the demo path) runs at ~78µs p50 at N=100**, while spatial
bounding-box queries are dominated by the exact geometric post-filter and take
tens to hundreds of milliseconds at these dataset sizes.

| N objects | Query type | P50 | P99 |
|--:|:--|--:|--:|
| 100 | Label-filtered (`scene_id` keyword, no spatial/temporal bounds) | 78µs | 101µs |
| 100 | Vector-only ANN | 195µs | 252µs |
| 100 | Spatial + temporal window | 40.0ms | 43.6ms |
| 100 | Spatial bounding box | 97.5ms | 108.0ms |
| 1,000 | Label-filtered | 479µs | 524µs |
| 1,000 | Vector-only ANN | 1.67ms | 1.92ms |
| 1,000 | Spatial + temporal window | 297ms | 309ms |
| 1,000 | Spatial bounding box | 580ms | 636ms |

Adding a temporal window to a spatial query roughly halves its cost through
indexed time-range filtering (40.0ms vs 97.5ms p50 at N=100), but the exact
spatial post-filter dominates spatial query time in the pure-Python in-memory
backend. Accelerating that path is the motivation for the optional native Rust
primitives in `vestige-core/`.

Insert throughput: **~60,000-67,000 states/s** (in-memory backend, 128-dim vectors).

```bash
python benchmarks/benchmark_retrieval.py          # retrieval benchmark on your hardware
python benchmarks/world_model_harness.py --quick  # world-model proof harness
python benchmarks/vs_naive_qdrant.py              # Vestige vs naive Qdrant (in-memory)
QDRANT_URL=http://localhost:6333 python benchmarks/vs_naive_qdrant.py  # against a live server
```

Results are written to `benchmarks/results/` and printed as markdown tables.
See [docs/BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) for the
replication guide and [RFC-0001](RFC-0001-memory-for-world-models.md) for
the design.

<details>
<summary><b>How does Vestige compare to SpatCode and TANNS?</b></summary>

**SpatCode** (WWW 2026, arXiv 2601.09530) encodes coordinates into the
embedding space for soft/fuzzy retrieval via RoPE-style positional encoding.
Vestige uses indexed ranges for **exact geometric range queries** with
deterministic behavior. Use SpatCode when semantic proximity matters (e.g.
"find images taken near this location"). Use Vestige when physical boundaries
matter (e.g. "find all observations within this 3D bounding box in the last 5
seconds").

**TANNS** (ICDE 2025) builds a single graph managing all timestamps internally
with a Timestamp Graph structure. Vestige uses payload-indexed time filtering over
a bounded raw + summary collection pair, with episodic-to-semantic
consolidation as data ages. Use TANNS for single-session temporal ANN where all
data fits in one graph. Use Vestige when you need cross-session persistence,
multi-agent memory sharing, bounded-storage memory aging, or
predict-then-retrieve.

More in [docs/NOVELTY.md](NOVELTY.md).
</details>
