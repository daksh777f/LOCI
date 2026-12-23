# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501  (long lines are Markdown table rows in the report renderer)
"""Pre-registered comparison of filter strategies for spatiotemporal robot memory.

Implements docs/PREREGISTRATION.md. For a query "top-10 nearest to vector q, inside
3D box B, inside time window W", it measures how many of the brute-force top-10
each strategy returns, and how fast. All strategies except brute force run on the
same Qdrant Edge shard, in this process.

  S0  brute force (NumPy): ground truth
  S1  Vestige as shipped: Hilbert MatchAny + x, y, z, t range conditions in the filter
  S2  range only: x, y, z, t range conditions on indexed payload fields
  S3  Hilbert only: MatchAny, exact check on the client, widen-and-retry
  S4  post-filter: unfiltered top-K, then the exact filter (K = 10, 100, 1000)
  S5  per-axis union: top-k by vector + k nearest the box centre + k nearest the
      window centre, filtered and ranked by vector score (k = 5, 50)

Data:
  real       TUM RGB-D Pioneer sequences embedded by benchmarks/tum_embed.py (D2)
  synthetic  robot trajectories from benchmarks/spatiotemporal_accuracy.py (D1)

usage:
  python benchmarks/filter_strategies.py --data real --seeds 0 1 2 3 4
  python benchmarks/filter_strategies.py --data synthetic --n 20000 --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import qdrant_edge as qe

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vestige.edge.qdrant_ops import UpdateOps  # noqa: E402
from vestige.edge.store import EdgeMemoryStore  # noqa: E402

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
TUM = ROOT / "data" / "tum"
K = 10
EPOCH_MS = 5_000
GROWTH = 4
WARMUP = 50
BUCKETS = [(0.0, 0.001), (0.001, 0.01), (0.01, 0.05), (0.05, 0.20), (0.20, 1.01)]
BUCKET_NAMES = ["<0.1%", "0.1-1%", "1-5%", "5-20%", ">20%"]
STRATEGIES = ["S1", "S2", "S3", "S4_K10", "S4_K100", "S4_K1000", "S5_k5", "S5_k50"]
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}

# Pre-registered query parameters (docs/PREREGISTRATION.md, section 3).
REAL_BOX_HALF_M = [0.25, 0.5, 1.0, 2.0, 4.0]
REAL_WINDOWS = ["10s", "60s", "session", "all"]
HELD_OUT_EVERY = 50


def _load_synthetic_module():
    spec = importlib.util.spec_from_file_location(
        "spatiotemporal_accuracy", ROOT / "spatiotemporal_accuracy.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ datasets


def load_real() -> dict:
    """D2: the four Pioneer sessions, positions normalised to the unit cube."""
    names = ["pioneer_360", "pioneer_slam", "pioneer_slam2", "pioneer_slam3"]
    parts = [np.load(TUM / f"{n}.npz") for n in names]
    xyz = np.concatenate([p["xyz"] for p in parts]).astype(np.float64)
    ts_ms = np.concatenate([np.round(p["timestamp_s"] * 1000).astype(np.int64) for p in parts])
    vec = np.concatenate([p["embedding"] for p in parts]).astype(np.float32)
    session = np.concatenate([np.full(len(p["xyz"]), i) for i, p in enumerate(parts)])
    lo, hi = xyz.min(0), xyz.max(0)
    span = np.maximum(hi - lo, 1e-6)
    lo, span = lo - 0.01 * span, span * 1.02  # 1% margin so no point sits on the wall
    held = np.zeros(len(xyz), dtype=bool)
    held[::HELD_OUT_EVERY] = True
    text = np.load(TUM / "text_queries.npz")
    return {
        "kind": "real",
        "xyz": (xyz[~held] - lo) / span,
        "ts": ts_ms[~held],
        "vec": vec[~held],
        "session": session[~held],
        "span_m": span,
        "held_vec": vec[held],
        "text_vec": text["embedding"].astype(np.float32),
    }


def load_synthetic(seed: int, n: int, dim: int) -> dict:
    mod = _load_synthetic_module()
    w = mod.build_world(seed, n, dim, 12, 1.0)
    vec = w["vec"].astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    return {
        "kind": "synthetic",
        "xyz": w["xyz"],
        "ts": w["ts"].astype(np.int64),
        "vec": vec,
        "protos": w["protos"],
        "box_half": dict(mod.BOX_HALF),
        "windows": dict(mod.WINDOWS),
        "dim": dim,
    }


# --------------------------------------------------------------------- shard


def build_store(data: dict, path: Path) -> tuple[EdgeMemoryStore, dict]:
    """One shard with the payload Vestige writes (x, y, z, timestamp_ms, hilbert_r*)."""
    dim = data["vec"].shape[1]
    store = EdgeMemoryStore(path, dim, "bench", epoch_size_ms=EPOCH_MS)
    hil = store._hilbert
    t0 = time.perf_counter()
    batch = []
    for i in range(len(data["ts"])):
        x, y, z = (float(v) for v in data["xyz"][i])
        ts = int(data["ts"][i])
        payload = {"x": x, "y": y, "z": z, "timestamp_ms": ts}
        payload.update(hil.encode(x, y, z, (ts % EPOCH_MS) / EPOCH_MS))
        batch.append(qe.Point(i, {"dense": data["vec"][i].tolist()}, payload))
        if len(batch) == 2000:
            store._shard.update(UpdateOps.upsert_points(batch))
            batch = []
    if batch:
        store._shard.update(UpdateOps.upsert_points(batch))
    ingest_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    store.optimize()
    build = {
        "points": len(data["ts"]),
        "ingest_s": round(ingest_s, 1),
        "optimize_s": round(time.perf_counter() - t0, 1),
        "indexed_vectors": store.indexed_vectors(),
    }
    return store, build


def _nearest(store, q, flt, limit) -> list[int]:
    req = qe.QueryRequest(
        query=qe.Query.Nearest(q, using="dense"), filter=flt, limit=limit, with_payload=False
    )
    return [int(h.id) for h in store._shard.query(req)]


# ------------------------------------------------------------------- queries


def make_queries(data: dict, seed: int, n_q: int) -> list[dict]:
    rng = np.random.default_rng(10_000 + seed)
    n = len(data["ts"])
    out = []
    for _ in range(n_q):
        a = int(rng.integers(0, n))
        c = data["xyz"][a]
        ta = int(data["ts"][a])
        if data["kind"] == "real":
            hw = rng.choice(REAL_BOX_HALF_M)
            hx, hy = hw / data["span_m"][0], hw / data["span_m"][1]
            win = REAL_WINDOWS[int(rng.integers(0, len(REAL_WINDOWS)))]
            if win == "10s":
                window = (ta - 5_000, ta + 5_000)
            elif win == "60s":
                window = (ta - 30_000, ta + 30_000)
            elif win == "session":
                s = data["ts"][data["session"] == data["session"][a]]
                window = (int(s.min()), int(s.max()))
            else:
                window = (int(data["ts"].min()), int(data["ts"].max()))
            if rng.random() < 0.5:
                q = data["held_vec"][int(rng.integers(0, len(data["held_vec"])))]
                qkind = "image"
            else:
                q = data["text_vec"][int(rng.integers(0, len(data["text_vec"])))]
                qkind = "text"
            label = f"half={hw}m,window={win}"
        else:
            box = list(data["box_half"])[int(rng.integers(0, len(data["box_half"])))]
            hx = hy = data["box_half"][box]
            win = list(data["windows"])[int(rng.integers(0, len(data["windows"])))]
            w = data["windows"][win]
            window = (ta - w // 2, ta + w // 2)
            cls = int(rng.integers(0, len(data["protos"])))
            q = data["protos"][cls] + rng.normal(size=data["dim"]) / math.sqrt(data["dim"])
            qkind = "class"
            label = f"box={box},window={win}"
        q = np.asarray(q, dtype=np.float32)
        q /= np.linalg.norm(q)
        bounds = {
            "x_min": float(c[0] - hx), "x_max": float(c[0] + hx),
            "y_min": float(c[1] - hy), "y_max": float(c[1] + hy),
            "z_min": 0.0, "z_max": 1.0,  # pre-registered: the box spans the full z range
        }  # fmt: skip
        out.append({"q": q, "bounds": bounds, "window": window, "kind": qkind, "label": label})
    return out


def exact_mask(data: dict, b: dict, w: tuple[int, int]) -> np.ndarray:
    x = data["xyz"]
    return (
        (x[:, 0] >= b["x_min"]) & (x[:, 0] <= b["x_max"])
        & (x[:, 1] >= b["y_min"]) & (x[:, 1] <= b["y_max"])
        & (x[:, 2] >= b["z_min"]) & (x[:, 2] <= b["z_max"])
        & (data["ts"] >= w[0]) & (data["ts"] <= w[1])
    )  # fmt: skip


# ---------------------------------------------------------------- strategies


def _range_conditions(b: dict, w: tuple[int, int]) -> list:
    conds = [
        qe.FieldCondition(axis, range=qe.RangeFloat(gte=b[f"{axis}_min"], lte=b[f"{axis}_max"]))
        for axis in "xyz"
    ]
    conds.append(qe.FieldCondition("timestamp_ms", range=qe.RangeFloat(gte=w[0], lte=w[1])))
    return conds


def run_strategy(name: str, store, data: dict, qd: dict, inside: np.ndarray) -> list[int]:
    q, b, w = qd["q"].tolist(), qd["bounds"], qd["window"]
    hil = store._hilbert

    def keep(ids: list[int]) -> list[int]:
        return [i for i in ids if inside[i]]

    if name in ("S1", "S3"):
        buckets = [int(v) for v in hil.query_buckets(b)]
        match = qe.FieldCondition(hil.payload_field(), match=qe.MatchAny(buckets))
    if name == "S1":
        return _nearest(store, q, qe.Filter(must=[match, *_range_conditions(b, w)]), K)
    if name == "S2":
        return _nearest(store, q, qe.Filter(must=_range_conditions(b, w)), K)
    if name == "S3":
        fetch = 3 * K
        while True:
            ids = _nearest(store, q, qe.Filter(must=[match]), fetch)
            good = keep(ids)
            if len(ids) < fetch or len(good) >= K:
                return good[:K]
            fetch *= GROWTH
    if name.startswith("S4_K"):
        return keep(_nearest(store, q, None, int(name[4:])))[:K]
    if name.startswith("S5_k"):
        k = int(name[4:])
        by_vec = _nearest(store, q, None, k)
        centre = np.array([(b["x_min"] + b["x_max"]) / 2, (b["y_min"] + b["y_max"]) / 2, 0.5])
        d_pos = np.linalg.norm(data["xyz"][:, :2] - centre[:2], axis=1)
        by_pos = np.argpartition(d_pos, k)[:k].tolist()
        d_t = np.abs(data["ts"] - (w[0] + w[1]) / 2)
        by_t = np.argpartition(d_t, k)[:k].tolist()
        cand = keep(sorted(set(by_vec) | set(by_pos) | set(by_t)))
        if not cand:
            return []
        scores = data["vec"][cand] @ qd["q"]
        return [cand[i] for i in np.argsort(-scores)[:K]]
    raise ValueError(name)


# ------------------------------------------------------------------- one seed


def run_seed(data: dict, seed: int, n_q: int, workdir: Path) -> dict:
    store, build = build_store(data, workdir / f"shard_{seed}")
    queries = make_queries(data, seed, n_q)
    n = len(data["ts"])
    rows = []
    try:
        for name in STRATEGIES:  # warm each path before timing
            for qd in queries[:WARMUP]:
                run_strategy(name, store, data, qd, exact_mask(data, qd["bounds"], qd["window"]))
        for qd in queries:
            inside = exact_mask(data, qd["bounds"], qd["window"])
            m = int(inside.sum())
            row = {"m": m, "sel": m / n, "label": qd["label"], "kind": qd["kind"]}
            if m == 0:
                rows.append(row)
                continue
            idx = np.flatnonzero(inside)
            sims = data["vec"][idx] @ qd["q"]
            truth = set(idx[np.argsort(-sims)[:K]].tolist())
            for name in STRATEGIES:
                t0 = time.perf_counter()
                got = run_strategy(name, store, data, qd, inside)
                dt = (time.perf_counter() - t0) * 1000
                row[name] = (len(truth & set(got)) / len(truth), dt)
            rows.append(row)
    finally:
        store.close()
        shutil.rmtree(workdir / f"shard_{seed}", ignore_errors=True)
    return {"seed": seed, "build": build, "rows": rows}


# ------------------------------------------------------------------ summarise


def mean_ci(values: list[float]) -> dict:
    v = [x for x in values if x is not None and not math.isnan(x)]
    if not v:
        return {"mean": None, "ci95": None, "n": 0}
    m = float(np.mean(v))
    h = (
        float(T95.get(len(v) - 1, 1.96) * np.std(v, ddof=1) / math.sqrt(len(v)))
        if len(v) > 1
        else None
    )
    return {"mean": round(m, 4), "ci95": None if h is None else round(h, 4), "n": len(v)}


def summarise(per_seed: list[dict]) -> dict:
    out: dict = {"recall_by_bucket": {}, "recall_all": {}, "latency_ms": {}, "queries": {}}
    for name in STRATEGIES:
        out["recall_all"][name] = mean_ci(
            [np.mean([r[name][0] for r in s["rows"] if name in r]) for s in per_seed]
        )
        out["recall_by_bucket"][name] = {}
        for (lo, hi), bname in zip(BUCKETS, BUCKET_NAMES, strict=True):
            per = []
            for s in per_seed:
                vals = [r[name][0] for r in s["rows"] if name in r and lo <= r["sel"] < hi]
                per.append(float(np.mean(vals)) if vals else float("nan"))
            out["recall_by_bucket"][name][bname] = mean_ci(per)
        lat = [[r[name][1] for r in s["rows"] if name in r] for s in per_seed]
        out["latency_ms"][name] = {
            "p50": mean_ci([float(np.percentile(x, 50)) for x in lat]),
            "p95": mean_ci([float(np.percentile(x, 95)) for x in lat]),
        }

    # Pre-registered hypothesis quantities (selective = selectivity <= 5%).
    def sel_recall(name: str) -> dict:
        return mean_ci(
            [np.mean([r[name][0] for r in s["rows"] if name in r and r["sel"] <= 0.05] or [np.nan])
             for s in per_seed]
        )  # fmt: skip

    ratio = [
        float(np.percentile([r["S1"][1] for r in s["rows"] if "S1" in r], 50))
        / float(np.percentile([r["S2"][1] for r in s["rows"] if "S2" in r], 50))
        for s in per_seed
    ]
    out["hypotheses"] = {
        "H1_S5_k5_recall_sel_le_5pct": sel_recall("S5_k5"),
        "H2_S4_K100_recall_sel_le_5pct": sel_recall("S4_K100"),
        "H3_min_bucket_recall": {
            name: min(
                (
                    v["mean"]
                    for v in out["recall_by_bucket"][name].values()
                    if v["mean"] is not None
                ),
                default=None,
            )
            for name in ("S1", "S2")
        },
        "H4_H5_S1_over_S2_p50_latency": mean_ci(ratio),
    }
    out["queries"] = {
        "per_seed": len(per_seed[0]["rows"]),
        "empty_excluded": [sum(1 for r in s["rows"] if r["m"] == 0) for s in per_seed],
        "by_bucket": {
            bname: sum(1 for s in per_seed for r in s["rows"] if r["m"] and lo <= r["sel"] < hi)
            for (lo, hi), bname in zip(BUCKETS, BUCKET_NAMES, strict=True)
        },
    }
    out["builds"] = [s["build"] for s in per_seed]
    return out


def provenance() -> dict:
    def ver(mod: str) -> str:
        try:
            from importlib.metadata import version

            return version(mod)
        except Exception:
            return "unknown"

    try:
        repo = ROOT.parent
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=repo
        ).stdout.strip()
        # Code under benchmarks/ and vestige/ only; result files written by earlier runs do not count.
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--", "benchmarks", "vestige", ":!benchmarks/results"],
                capture_output=True, text=True, cwd=repo,
            ).stdout.strip()
        )  # fmt: skip
    except Exception:
        commit, dirty = "unknown", True
    cpu = platform.processor()
    try:
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong)] + [
                (f, ctypes.c_ulonglong) for f in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")
            ]

        ms = _MS()
        ms.l = ctypes.sizeof(_MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        ram_gb = round(ms.tp / 1e9, 1)
    except Exception:
        ram_gb = None
    return {
        "git_commit": commit,
        "uncommitted_changes": dirty,
        "python": platform.python_version(),
        "qdrant_edge_py": ver("qdrant-edge-py"),
        "numpy": np.__version__,
        "fastembed": ver("fastembed"),
        "os": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "ram_gb": ram_gb,
    }


def to_markdown(res: dict) -> str:
    s, cfg = res["summary"], res["config"]
    label = (
        "**Real robot data, retrieval only (not a question-answering result).** TUM RGB-D "
        "Pioneer sequences, CLIP ViT-B/32 image embeddings."
        if cfg["data"] == "real"
        else "**Synthetic data.** Simulated robot trajectories; vectors from landmark classes."
    )
    L = [
        f"# Filter strategies: {cfg['data']}, N = {s['builds'][0]['points']:,}",
        "",
        label,
        f"Pre-registered in `docs/PREREGISTRATION.md`. Seeds {cfg['seeds']}; {cfg['queries']} queries "
        "per seed; mean ± 95% interval over seeds. Recall@10 is against brute force.",
        f"Index state: {s['builds'][0]['indexed_vectors']:,} of {s['builds'][0]['points']:,} vectors "
        "in HNSW (0 means Qdrant Edge searched by exact scan).",
        "",
        "## Recall@10 by selectivity",
        "",
        "| strategy | all | " + " | ".join(BUCKET_NAMES) + " |",
        "|---|---:|" + "---:|" * len(BUCKET_NAMES),
    ]

    def f(c: dict) -> str:
        if c["mean"] is None:
            return "n/a"
        return f"{c['mean']:.3f}" + (f" ± {c['ci95']:.3f}" if c["ci95"] is not None else "")

    for name in STRATEGIES:
        L.append(
            f"| {name} | {f(s['recall_all'][name])} | "
            + " | ".join(f(s["recall_by_bucket"][name][b]) for b in BUCKET_NAMES)
            + " |"
        )
    L += [
        "",
        "Queries per selectivity bucket (all seeds): "
        + ", ".join(f"{b}: {n}" for b, n in s["queries"]["by_bucket"].items())
        + f". Empty queries excluded per seed: {s['queries']['empty_excluded']}.",
        "",
        "## Latency (ms, this machine)",
        "",
        "| strategy | p50 | p95 |",
        "|---|---:|---:|",
    ]
    for name in STRATEGIES:
        note = (
            " (position and time neighbours by NumPy scan; not comparable)"
            if name.startswith("S5")
            else ""
        )
        L.append(
            f"| {name}{note} | {f(s['latency_ms'][name]['p50'])} | {f(s['latency_ms'][name]['p95'])} |"
        )
    h = s["hypotheses"]
    L += [
        "",
        "## Pre-registered hypotheses",
        "",
        f"* H1 (S5 k=5 recall@10, selectivity ≤ 5%, supported if < 0.50): {f(h['H1_S5_k5_recall_sel_le_5pct'])}",
        f"* H2 (S4 K=100 recall@10, selectivity ≤ 5%, supported if < 0.90): {f(h['H2_S4_K100_recall_sel_le_5pct'])}",
        f"* H3 (lowest bucket mean recall@10, supported if ≥ 0.99 for both): S1 {h['H3_min_bucket_recall']['S1']}, "
        f"S2 {h['H3_min_bucket_recall']['S2']}",
        f"* H4/H5 (S1/S2 median-latency ratio; H5 supported only if the interval lies below 1): "
        f"{f(h['H4_H5_S1_over_S2_p50_latency'])}",
        "",
        "## Build",
        "",
        "| seed | points | ingest s | optimize s | indexed |",
        "|---|---:|---:|---:|---:|",
    ]
    for seed, b in zip(cfg["seeds"], s["builds"], strict=True):
        L.append(
            f"| {seed} | {b['points']:,} | {b['ingest_s']} | {b['optimize_s']} | {b['indexed_vectors']:,} |"
        )
    p = res["provenance"]
    L += [
        "",
        f"Provenance: commit `{p['git_commit'][:10]}`"
        + (" (with uncommitted changes)" if p["uncommitted_changes"] else "")
        + f", Python {p['python']}, qdrant-edge-py {p['qdrant_edge_py']}, NumPy {p['numpy']}, "
        f"{p['cpu']}, {p['logical_cpus']} logical CPUs, {p['ram_gb']} GB RAM, {p['os']}.",
    ]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", choices=["real", "synthetic"], required=True)
    ap.add_argument("--n", type=int, default=20_000, help="synthetic only")
    ap.add_argument("--dim", type=int, default=384, help="synthetic only")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    workdir = Path(tempfile.mkdtemp(prefix="filter-strategies-"))
    per_seed = []
    real = load_real() if args.data == "real" else None
    try:
        for seed in args.seeds:
            data = real if real is not None else load_synthetic(seed, args.n, args.dim)
            t0 = time.perf_counter()
            res = run_seed(data, seed, args.queries, workdir)
            per_seed.append(res)
            print(
                f"seed {seed}: {len(data['ts']):,} points, {time.perf_counter() - t0:.0f} s",
                flush=True,
            )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    result = {
        "config": {
            "data": args.data,
            "n": len(real["ts"]) if real is not None else args.n,
            "dim": int(real["vec"].shape[1]) if real is not None else args.dim,
            "seeds": args.seeds,
            "queries": args.queries,
            "k": K,
        },
        "provenance": provenance(),
        "summary": summarise(per_seed),
    }
    md = to_markdown(result)
    print(md)
    if not args.no_write:
        RESULTS.mkdir(exist_ok=True)
        stem = (
            f"filter_strategies_{args.data}"
            + (f"_{args.n // 1000}k" if real is None else "")
            + args.tag
        )
        (RESULTS / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (RESULTS / f"{stem}.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
