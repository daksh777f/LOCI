# Changelog

All notable changes to Vestige (formerly LOCI, `loci-db`) are documented here.  
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).  
The project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.4.0] — 2026-12-25

### Added
- **A ROS 2 node**, `vestige-ros`, with standard messages only: [docs/ROS2.md](docs/ROS2.md). It uses the depth
  picture to tell "looked and not there" from "could not see it", and its memory survives a restart. Tested with 500
  recorded frames of a real Toyota HSR.
- `vestige.ros.ObjectMemory`: the same without ROS, from detections, depth and a camera pose.
- A harder check of the belief of `vestige.Presence`, in which every rival gets a correction learned from data.
- `vestige.influence.influence()`: which memories caused an action, found by replaying the decision with
  each memory hidden.
- A registered study of what a memory is worth to a robot, on seven real kitchens:
  [docs/KITCHEN_RESULTS.md](docs/KITCHEN_RESULTS.md), code in `benchmarks/kitchen/`.
- A second study with a better robot and a learned policy for where to wait:
  [docs/AHEAD_RESULTS.md](docs/AHEAD_RESULTS.md).
- `vestige.Presence`: stores looks that did not show a thing and things that were taken away, and says how
  sure it is that a thing is still there. Tested against simple rules and the old Vestige on seven real kitchens with a
  simulated robot: [docs/MEMORY_TEST_RESULTS.md](docs/MEMORY_TEST_RESULTS.md).
- A measurement of how often two real detectors miss the same thing again, and whether another angle helps:
  [docs/NEW_VIEW.md](docs/NEW_VIEW.md).

### Fixed
- **Recency ranking returned the wrong memories.** It re-ordered only the most similar page by age, so a
  fresh memory that was a little less similar could never appear. The search now continues until no unseen
  memory could enter the top results (`vestige/temporal/exact_topk.py`), on servers, in memory and on the
  device. Results: [docs/ENGINE_REPAIR.md](docs/ENGINE_REPAIR.md).
- With euclidean distance, or a negative similarity, recency preferred *older* memories. Age now always
  lowers a score.
- A summary inside a spatial box could be missed behind closer ones outside the box.

### Changed — behaviour you may notice
- **Recency is off by default** (`decay_lambda=0`; it was a half-life of one hour). Now that the ranking is
  exact, that default would let almost anything seen today beat a perfect match from yesterday. To keep
  recency: `decay_lambda=lambda_from_half_life(3_600_000)`.
- Spatial boxes are matched with exact x, y and z ranges instead of Hilbert buckets, which were slower at
  every size measured. `spatial_index="hilbert"` brings the buckets back; the results are the same.
- An insert no longer reads the earlier memories of its scene. The in-memory store keeps vectors and
  filtered fields in flat arrays.

### Changed — the project is now called Vestige
- **Package:** `import vestige`; the distribution is `vestige-robotics` (was `loci-stdb`), the native
  module `vestige-core`, the commands `vestige` and `vestige-mcp`.
- **Classes:** `VestigeClient`, `LocalVestigeClient`, `AsyncVestigeClient`.
- **Settings:** `VESTIGE_*` (was `LOCI_*`).
- **The old names still work:** `import loci` gives the same objects with a `DeprecationWarning`, and the
  old class names, commands and `LOCI_*` settings are still accepted. The new setting wins if both are set.
- **Not renamed on purpose:** stored collections (`loci_data`, `loci_summary`), API keys (`loci_...`) and
  the deployed service `loci-api`. Existing memories and keys stay valid.

### Removed
- `research/`, a general tool for experiments with language models, with its tests and the extra
  `research`. It had nothing to do with the memory.
- `docs/PROJECT_REVIEW-2026-07.md`, a review of an old state of the code.

### Changed — BREAKING
- **Storage layout: bounded two-collection design** (RFC-0001 P1). Each
  tenant/store now uses exactly two collections — `{prefix}loci_data` for raw
  states (payload-indexed `hilbert_r4/r8/r12`, `timestamp_ms`, `scene_id`,
  `scale_level`) and `{prefix}loci_summary` for consolidated summaries —
  replacing the old one-collection-per-epoch layout (`loci_{epoch}` /
  `loci_sum_{coarse}`, which grew by ~17k collections per day of continuous
  ingest at the default 5s epoch). Epochs are now purely logical (the unit of
  consolidation granularity and Hilbert t-normalization); time selectivity
  comes from an indexed `timestamp_ms` range filter, and every operation is
  O(1) in collection count. **Existing deployments must run
  `loci migrate-layout` once** to copy legacy per-epoch collections into the
  new layout before upgrading their clients.
- **`RetentionPolicy.archive_callback` removed.** Retention is now a
  filter-based delete of raw points older than an epoch-aligned cutoff
  (`max_epochs` / `max_age_ms` both reduce to a cutoff timestamp); there is no
  archive hook. Use a `ConsolidationPolicy` to age old epochs into summaries
  instead of losing them.
- **`RetentionManager` and consolidation helper APIs changed** for direct
  callers: `RetentionManager.maybe_purge(now_ms, delete_before)` takes an
  injected cutoff-deleter instead of enumerating epoch collections, and the
  per-epoch/per-coarse collection-name helpers are replaced by
  `data_collection_name()` / `summary_collection_name()` /
  `coarse_time_range()` / `fold_cutoff_ms()` in `loci.temporal.consolidation`.

### Added
- **`loci migrate-layout` CLI command**: one-shot, idempotent migration of a
  legacy per-epoch Qdrant deployment to the bounded layout. Discovers legacy
  collections under a `--prefix` (other tenants untouched), copies every point
  verbatim (same ids, vectors, payloads) into `{prefix}loci_data` /
  `{prefix}loci_summary`, supports `--dry-run` (plan only), and only drops
  legacy collections with `--delete-old` after a per-collection point-count
  verification. Safe to re-run: already-copied points are skipped.
- **Memory consolidation** (RFC-0001 R1, all three clients): a
  `ConsolidationPolicy` that summarizes epochs older than a raw window into
  per-scene centroid states stored in the single summary collection instead of
  deleting them. Queries include summaries transparently (marked with
  `metadata["consolidated"]`); trajectories and causal context ignore them;
  storage stays bounded while old data remains findable.
- **MCP server** (RFC-0001 P2): `pip install "loci-stdb[mcp]"` + `loci-mcp`
  exposes LOCI as a Model Context Protocol server — `remember` / `recall` /
  `novelty` / `trajectory` / `memory_stats` over local, Qdrant, or cloud
  backends. See `docs/MCP_SERVER.md`.
- **RFC-0001** (`docs/RFC-0001-memory-for-world-models.md`): strategic
  direction and R&D roadmap to v1.0.

### Correctness fixes
- Temporal decay now defaults to a **one-hour half-life** (`DEFAULT_DECAY_LAMBDA`, derived via `lambda_from_half_life()`); the decay exponent is clamped so very old results degrade to similarity-order instead of collapsing to a 0.0 tie. Derive custom rates from a half-life rather than setting the per-millisecond `decay_lambda` directly.
- `predict_and_retrieve` novelty is now computed on an absolute scale: 0 = strong historical analog, 1 = no analog, independent of the rest of the result batch.
- Euclidean distance scores are normalized to a bounded similarity before decay re-ranking, so re-ranking and novelty behave consistently across distance metrics.
- Scroll pagination advances correctly across pages in multi-page scans.
- `min_confidence` filtering overfetches candidates so filtered queries can still fill the requested `limit`.
- LRU eviction (`max_cache_size`, default 4096) for `AdaptiveResolution._resolution_cache`.

### Cloud API
- State metadata now survives the insert → query round-trip.
- Retention cache correctness fix.
- Stricter namespace validation.

### Servers
- Root REST server (`server.py`): validation errors return **422** (parity with FastAPI request validation); `/query` spatial bounds are now optional — omit them to search everywhere.
- Request body size is capped.
- Vector size validation on `/query` (mirrors the `/insert` check); bounded `limit` (1–1000) and `overlap_factor` (0–10) via Pydantic `Field` constraints.
- `InsertRequest.metadata` mutable default replaced with `Field(default_factory=dict)` to prevent cross-request data leakage.
- `CORS_ORIGINS` env var for `demo_spatial` — replaces hardcoded wildcard; fixed an XSS vector in the `demo_spatial` frontend.
- Research `CodeRunner` now executes generated code sandboxed.
- Integration tests for `server.py` REST endpoints (`/health`, `/insert`, `/query`).

### Packaging & CI
- **Removed the published `[native]` extra** — it depended on `loci-core`, an unregistered PyPI name (dependency-confusion vector). The native bindings are now a local uv dependency group: `uv sync --group native`; pip users should `pip install -e ./loci-core`.
- Root `Dockerfile` now builds `loci` from the working tree instead of installing the last PyPI release under HEAD's `server.py` (which broke `/insert` in the compose quick start).
- `demo/Dockerfile` copies `README.md` so the hatchling build no longer aborts.
- Removed stale root `fly.toml` (duplicate of `cloud/fly.toml` without health checks; a root `flyctl deploy` would have clobbered production config).
- `benchmarks/docker-compose.yml` binds Qdrant to 127.0.0.1 and pins the image tag.
- CI: dependency audit now installs the project (library + dev + cloud API deps) before `pip-audit`; new Rust workflow runs `cargo test` for `loci-core`; the Fly deploy gates on the full library suite + ruff + mypy, not only cloud tests; new `docker-smoke` job builds the root image and exercises `/health`, `/insert`, `/query` against Qdrant; workflows declare least-privilege `permissions: contents: read`; publishing verifies the release tag matches the package version; mypy runs without a global `--ignore-missing-imports` (per-module overrides in `pyproject.toml`).
- `.gitignore` entries for secrets, IDE files, and coverage artifacts.

### Docs
- README repositioned around **spatial memory for Physical AI**: banner, demo GIF, a verified 60-second in-process quick start, use cases, and a one-line MCP setup. Adds `CITATION.cff`, issue/PR templates, and a social-preview image (`docs/assets/`); the internal project review and next-steps plan moved under `docs/`.
- README performance section rewritten from the actual benchmark artifact (`benchmarks/results/retrieval_latest.json`), including the spatial and spatial+temporal numbers; Docker quick-start examples now send correctly-sized vectors.
- `docs/NOVELTY.md` and `docs/BENCHMARK_METHODOLOGY.md` corrected to the measured results in `benchmarks/results/latest.json` (naive Qdrant is faster on pure spatial filtering; LOCI's measured win is combined tight spatial+temporal at N=10k, ~2x).
- `ARCHITECTURE.md`: documents all three clients (incl. `LocalLociClient`/`MemoryStore`), the actual `predict_and_retrieve` default (searches all stored history; explicit window optional), and a new "Known Limitations and Planned Refactors" section.
- `SECURITY.md` points to GitHub private vulnerability reporting; `docs/WORLD_MODEL_INTEGRATION.md` fixes the install name (`loci-stdb`); `NEXT_STEPS.md` (now `docs/NEXT_STEPS.md`) and `ROADMAP.md` refreshed with the deferred refactors.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, `SECURITY.md` added for open-source readiness.

---

## [0.3.0] — 2026-03-01

### Added
- ADR-3: Spatial deduplication cross-frame NMS pipeline.
- ADR-2: Cross-frame temporal consensus buffer.
- ADR-1: Confidence filtering pipeline.
- Precomputed numpy Hilbert LUT replacing itertools enumeration.
- Retrieval benchmark and vectorised `MemoryStore`.

---

## [0.2.0] — 2025-12-01

### Added
- Phase A demo: `demo_spatial` assistive AI backend (voice + camera + WebSocket).
- `LociClient.insert` / `LociClient.query` high-level API.
- FastAPI REST server (`server.py`).

---

## [0.1.0] — 2025-10-01

### Added
- Initial release: `WorldState`, `MemoryStore`, Qdrant integration, Hilbert curve spatial indexing.
