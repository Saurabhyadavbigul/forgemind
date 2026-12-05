"""Benchmark the dense vector backends: NumPy (exact, in memory) vs Qdrant (local embedded / server).

    python scripts/bench_vector_backends.py                          # real index + synthetic 100k + 1M
    python scripts/bench_vector_backends.py --sizes 100000           # skip 1M
    python scripts/bench_vector_backends.py --qdrant-url http://localhost:6333   # also the Qdrant server

Datasets
    real   data/index/dense.npy (bge-small, 384-dim) with the golden_real questions as queries
    syn    N random unit vectors (384-dim); queries are noisy copies of random dataset rows
           (cosine ~0.9 to their source), so each query has a clear true neighbour

Each (backend, dataset) runs in its own subprocess so RAM is measured cleanly:
    build_s       time to load / insert all vectors
    rss_delta_mb  resident memory after build minus before (the vectors themselves are counted
                  once for NumPy; Qdrant local keeps its own copy, so it also needs the source array)
    p50/p95_ms    single-query latency, k=10, after 10 warm-up queries
    recall@10     overlap with exact NumPy top-10 (exact backends must be 1.0)
The Qdrant server's own memory lives in the Docker container and is not in rss_delta_mb.

Also checks golden_real retrieval metrics (offline LLM, real embedder + reranker) with both backends
in-process; nothing is written to eval/reports/. No LLM API is called.
Output: eval/results/vector_backends_<date>.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FM_SKIP_DOTENV", "1")       # never read .env: no keys needed, defaults = evaluated setup
os.environ["FM_LLM_PROVIDER"] = "offline"

import numpy as np  # noqa: E402

DIM = 384
K = 10
WARMUP = 10
SEED = 2026


# --------------------------------------------------------------------------- data
def unit_rows(n: int, dim: int, seed: int, block: int = 50_000) -> np.ndarray:
    """N random unit vectors as float32, generated in blocks (no float64 copy of the whole matrix)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, dim), dtype=np.float32)
    for s in range(0, n, block):
        e = min(s + block, n)
        v = rng.standard_normal((e - s, dim), dtype=np.float32)
        out[s:e] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return out


def noisy_queries(data: np.ndarray, n: int, seed: int, noise: float = 0.025) -> np.ndarray:
    rng = np.random.default_rng(seed + 1)
    src = data[rng.choice(len(data), n, replace=False)]
    q = src + rng.standard_normal(src.shape, dtype=np.float32) * noise
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


def load_dataset(name: str, work: Path) -> tuple[np.ndarray, np.ndarray, list[dict] | None]:
    if name == "real":
        vecs = np.load(ROOT / "data" / "index" / "dense.npy").astype(np.float32)
        queries = np.load(work / "real_queries.npy")
        payloads = json.loads((work / "real_payloads.json").read_text(encoding="utf-8"))
        return vecs, queries, payloads
    n = int(name.removeprefix("syn"))
    data = unit_rows(n, DIM, SEED)
    return data, noisy_queries(data, 200, SEED), None


def exact_topk(data: np.ndarray, queries: np.ndarray, k: int) -> list[set[int]]:
    from forgemind.retrieval.indexes import top_k
    return [set(top_k(data @ q, k).tolist()) for q in queries]


# --------------------------------------------------------------------------- worker
def rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def container_mem_mb(container: str | None) -> float | None:
    """Memory of the Qdrant server container (docker stats), e.g. '123.4MiB / 7.6GiB' -> 123.4."""
    if not container:
        return None
    try:
        raw = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container],
                             capture_output=True, text=True, timeout=60).stdout.split("/")[0].strip()
    except (OSError, subprocess.SubprocessError):
        return None
    units = {"KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0, "B": 1 / 2**20}
    for unit, factor in units.items():
        if raw.endswith(unit):
            try:
                return float(raw[: -len(unit)]) * factor
            except ValueError:
                return None
    return None


def worker(backend: str, dataset: str, work: Path, qdrant_url: str | None, out: Path,
           ssd_dir: str | None = None, hdd_dir: str | None = None, container: str | None = None) -> None:
    from forgemind.retrieval.indexes import DenseIndex
    from forgemind.retrieval.vector_store import NumpyStore, QdrantConfig, QdrantStore, _connect

    data, queries, payloads = load_dataset(dataset, work)
    truth = exact_topk(data, queries, K)
    gc.collect()
    server = backend.startswith("qdrant_server")
    server_before = container_mem_mb(container) if server else None
    before = rss_mb()
    t0 = time.perf_counter()
    collection = f"bench_{dataset}"        # never the app's forgemind_chunks_* collection
    local_dir = {"qdrant_local_ssd": ssd_dir, "qdrant_local_hdd": hdd_dir}.get(backend)
    reopen_s = None
    if backend == "numpy":
        store = NumpyStore(DenseIndex(data.copy()))       # its own copy, like loading dense.npy
    else:
        if backend == "qdrant_memory":
            cfg = QdrantConfig(in_memory=True)
        elif local_dir is not None:
            cfg = QdrantConfig(path=Path(local_dir) / f"qdrant_{dataset}")
        else:
            cfg = QdrantConfig(url=qdrant_url)
        client = _connect(cfg)
        QdrantStore.build_collection(client, collection, data, payloads, batch_size=1024)
        if cfg.url:                        # wait until the server has finished building its HNSW graph
            while client.get_collection(collection).status.value != "green":
                time.sleep(0.5)
        mode = "server" if cfg.url else "memory" if cfg.in_memory else "local"
        store = QdrantStore(client, collection, len(data), exact=backend != "qdrant_server_hnsw", mode=mode)
    build_s = time.perf_counter() - t0
    gc.collect()
    rss_delta = rss_mb() - before
    server_after = container_mem_mb(container) if server else None
    server_delta = (round(server_after - server_before, 1)
                    if server_before is not None and server_after is not None else None)
    if local_dir is not None:              # app restart: open the existing folder (loads every point)
        store.close()
        t1 = time.perf_counter()
        store = QdrantStore(_connect(cfg), collection, len(data), exact=True, mode="local")
        store.search(queries[0], K)
        reopen_s = round(time.perf_counter() - t1, 2)

    lat, recall = [], []
    for i, q in enumerate(np.concatenate([queries[:WARMUP], queries])):
        t = time.perf_counter()
        ids, _ = store.search(q, K)
        ms = (time.perf_counter() - t) * 1000
        if i >= WARMUP:
            lat.append(ms)
            recall.append(len(set(ids.tolist()) & truth[i - WARMUP]) / K)
    if isinstance(store, QdrantStore) and store.mode == "server":
        store.client.delete_collection(collection)
    store.close()
    lat.sort()
    out.write_text(json.dumps({
        "backend": backend, "dataset": dataset, "n_vectors": int(len(data)), "dim": int(data.shape[1]),
        "n_queries": int(len(queries)), "build_s": round(build_s, 2), "reopen_s": reopen_s,
        "rss_delta_mb": round(rss_delta, 1), "server_mem_delta_mb": server_delta,
        "p50_ms": round(statistics.median(lat), 3), "p95_ms": round(lat[int(0.95 * (len(lat) - 1))], 3),
        f"recall@{K}": round(statistics.mean(recall), 4)}), encoding="utf-8")


# --------------------------------------------------------------------------- parent
def prepare_real(work: Path) -> int:
    """Embed the golden_real questions once (bge, CPU) and save the chunk payloads."""
    from forgemind.retrieval.embeddings import build_embedder
    from forgemind.retrieval.knowledge_base import KnowledgeBase
    from forgemind.retrieval.vector_store import chunk_payload
    kb = KnowledgeBase.load(ROOT / "data" / "index")
    emb = build_embedder("st", kb.embedder_name)
    golden = [json.loads(line) for line in (ROOT / "eval" / "golden_real.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    np.save(work / "real_queries.npy", np.stack([emb.embed_query(g["question"]) for g in golden]).astype(np.float32))
    (work / "real_payloads.json").write_text(json.dumps([chunk_payload(c, i) for i, c in enumerate(kb.chunks)]),
                                             encoding="utf-8")
    return len(kb.chunks)


def ram_needed_gb(backend: str, n: int) -> float:
    """Rough peak estimate: source array + exact-truth pass + backend copy (+ Qdrant Python overhead)."""
    gb = n * DIM * 4 / 2**30
    return gb * (3.0 if backend == "numpy" else 6.0) + 0.5


def available_gb() -> float:
    import psutil
    return psutil.virtual_memory().available / 2**30


def golden_parity(url: str | None = None) -> dict:
    """golden_real retrieval metrics (every mode) with numpy and qdrant (in-memory); must be identical."""
    from dataclasses import replace

    sys.path.insert(0, str(ROOT / "eval"))
    import run_eval  # noqa: E402  (only eval_retrieval is used; it writes nothing)

    from forgemind.agent.pipeline import ForgeMind
    from forgemind.config import get_settings
    from forgemind.retrieval.vector_store import QdrantConfig, build_vector_store

    fm = ForgeMind.from_settings(replace(get_settings(), llm_provider="offline"), track=False)
    golden = run_eval.load_golden(ROOT / "eval" / "golden_real.jsonl")
    rows = {"numpy": run_eval.eval_retrieval(fm, golden, 5)}
    kb = fm.retriever.kb
    numpy_store = fm.retriever.store
    configs = {"qdrant": QdrantConfig(in_memory=True)}
    if url:
        configs["qdrant_server_exact"] = QdrantConfig(url=url, exact=True)
    for name, cfg in configs.items():
        fm.retriever.store = build_vector_store("qdrant", kb.dense, kb.chunks, kb.embedder_name, cfg)
        try:
            rows[name] = run_eval.eval_retrieval(fm, golden, 5)
        finally:
            fm.retriever.store.close()
            fm.retriever.store = numpy_store
    strip = lambda rs: [{k: v for k, v in r.items() if not k.endswith("_ms")} for r in rs]  # noqa: E731
    diffs = {name: [(a, b) for a, b in zip(strip(rows["numpy"]), strip(rows[name])) if a != b]
             for name in configs}
    return {"golden": "golden_real.jsonl", "llm": "offline (only the rewrite ablation uses it)",
            "embedder": fm.embedder.name, "reranker": getattr(fm.retriever.reranker, "name", None),
            "compared": list(configs), "identical": not any(diffs.values()), "differences": diffs, **rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=[100_000, 1_000_000])
    ap.add_argument("--qdrant-url", default=os.environ.get("FM_QDRANT_URL") or None)
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "results" / f"vector_backends_{time.strftime('%Y-%m-%d')}.json")
    ap.add_argument("--ssd-dir", default=tempfile.gettempdir(), help="folder on an SSD for Qdrant local mode")
    ap.add_argument("--hdd-dir", default=None,
                    help="folder on a spinning disk for Qdrant local mode (real index only; default: skip)")
    ap.add_argument("--server-container", default="forgemind-qdrant-1",
                    help="docker container of the Qdrant server, for its memory (docker stats)")
    ap.add_argument("--backends", nargs="*", help="only these backends (default: all that can run)")
    ap.add_argument("--merge", action="store_true",
                    help="add the new rows to an existing --out file instead of replacing it")
    ap.add_argument("--worker", nargs=4, metavar=("BACKEND", "DATASET", "WORKDIR", "OUT"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        b, d, w, o = args.worker
        worker(b, d, Path(w), args.qdrant_url, Path(o), args.ssd_dir, args.hdd_dir, args.server_container)
        return

    import psutil
    ram_at_start = round(available_gb(), 1)
    backends = ["numpy", "qdrant_memory", "qdrant_local_ssd"] + (["qdrant_local_hdd"] if args.hdd_dir else [])
    server_note = "not run: no --qdrant-url / FM_QDRANT_URL"
    server_ok = False
    if args.qdrant_url:
        try:
            from qdrant_client import QdrantClient
            version = QdrantClient(url=args.qdrant_url, timeout=5).info().version
            backends += ["qdrant_server_exact", "qdrant_server_hnsw"]
            server_ok = True
            server_note = (f"Qdrant server {version} in Docker Desktop (WSL2) on this laptop, {args.qdrant_url}; "
                           "HNSW defaults (m=16, ef_construct=100); hnsw = approximate search")
        except Exception as exc:
            server_note = f"not run: server at {args.qdrant_url} unreachable ({type(exc).__name__})"
    if args.backends:
        backends = [b for b in backends if b in args.backends]
    print("Qdrant server:", server_note)
    print("Backends:", backends)

    bench_dir = ROOT / "data" / ".bench_tmp"            # on the data drive; removed at the end
    shutil.rmtree(bench_dir, ignore_errors=True)
    bench_dir.mkdir(parents=True)
    work = Path(tempfile.mkdtemp(dir=bench_dir))
    ssd = Path(tempfile.mkdtemp(prefix="fm_bench_", dir=args.ssd_dir))
    hdd = Path(tempfile.mkdtemp(prefix="fm_bench_", dir=args.hdd_dir)) if args.hdd_dir else None
    results, skipped = [], []
    try:
        n_real = prepare_real(work)
        datasets = [("real", n_real)] + [(f"syn{n}", n) for n in args.sizes]
        for dataset, n in datasets:
            for backend in backends:
                if backend == "qdrant_local_hdd" and dataset != "real":
                    skipped.append({"backend": backend, "dataset": dataset, "reason": (
                        "not run: qdrant-client local mode commits every point separately to SQLite; on the HDD "
                        "the real index (1,527 points) already takes minutes, so this size would take hours")})
                    continue
                need, avail = ram_needed_gb(backend, n), available_gb()
                if need > avail:
                    msg = f"{backend} on {dataset}: needs ~{need:.1f} GB RAM, {avail:.1f} GB available"
                    print("SKIP", msg)
                    skipped.append({"backend": backend, "dataset": dataset, "reason": msg})
                    continue
                out = work / f"{backend}_{dataset}.json"
                print(f"run {backend:22s} {dataset:10s} ...", flush=True)
                t = time.perf_counter()
                cmd = [sys.executable, __file__, "--worker", backend, dataset, str(work), str(out),
                       "--ssd-dir", str(ssd)] + (["--hdd-dir", str(hdd)] if hdd else [])
                cmd += ["--server-container", args.server_container]
                proc = subprocess.run(cmd + (["--qdrant-url", args.qdrant_url] if args.qdrant_url else []),
                                      capture_output=True, text=True)
                if proc.returncode != 0:
                    err = (proc.stderr.strip().splitlines() or ["?"])[-1][:300]
                    print("  FAILED:", err)
                    skipped.append({"backend": backend, "dataset": dataset, "reason": f"failed: {err}"})
                    continue
                row = json.loads(out.read_text(encoding="utf-8"))
                row["wall_s"] = round(time.perf_counter() - t, 1)
                results.append(row)
                print("  ", {k: row[k] for k in ("build_s", "reopen_s", "rss_delta_mb", "server_mem_delta_mb",
                                                  "p50_ms", "p95_ms", f"recall@{K}")}, flush=True)
                for d in (ssd, hdd):
                    if d:
                        shutil.rmtree(d / f"qdrant_{dataset}", ignore_errors=True)
        parity = None if args.skip_parity else golden_parity(args.qdrant_url if server_ok else None)
        if parity:
            print(f"golden_real parity numpy == {parity['compared']}:", parity["identical"])
    finally:
        for d in (bench_dir, ssd, hdd):
            if d:
                shutil.rmtree(d, ignore_errors=True)

    import qdrant_client
    report = {
        "run_at": time.strftime("%Y-%m-%d %H:%M"),
        "machine": {"cpu": platform.processor(), "os": platform.platform(), "python": platform.python_version(),
                    "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 1),
                    "ram_available_at_start_gb": ram_at_start,
                    "ssd_dir": "NVMe SSD (system temp)" if args.ssd_dir == tempfile.gettempdir() else args.ssd_dir,
                    "hdd_dir": "SATA HDD" if args.hdd_dir else None},
        "versions": {"numpy": np.__version__, "qdrant_client": qdrant_client.__version__ if hasattr(
            qdrant_client, "__version__") else _dist_version("qdrant-client")},
        "method": {"k": K, "warmup_queries": WARMUP, "real_queries": "golden_real questions embedded with bge-small",
                   "synthetic_queries": "200 noisy copies of random rows (gaussian noise 0.025 per dim, cosine ~0.9)",
                   "qdrant_distance": "DOT on L2-normalised vectors (= cosine)",
                   "qdrant_memory": "embedded QdrantClient(':memory:'): same search code as local, no disk",
                   "qdrant_local": "embedded QdrantClient(path=...), exact brute force, single process; "
                                   "qdrant-client persists each point with its own SQLite commit, so build "
                                   "time depends on disk sync latency; reopen_s = open the folder + 1 query",
                   "qdrant_server": server_note,
                   "rss": "process RSS after build minus before; source array excluded",
                   "server_mem": "Qdrant container memory (docker stats) after build minus before"},
        "results": results, "skipped": skipped, "golden_real_parity": parity,
    }
    if args.merge and args.out.exists():
        old = json.loads(args.out.read_text(encoding="utf-8"))
        rerun = {(r["backend"], r["dataset"]) for r in results} | {(s["backend"], s["dataset"]) for s in skipped}
        report["results"] = [r for r in old["results"] if (r["backend"], r["dataset"]) not in rerun] + results
        report["skipped"] = [s for s in old["skipped"] if (s["backend"], s["dataset"]) not in rerun] + skipped
        report["runs"] = old.get("runs", [old["run_at"]]) + [report["run_at"]]
        report["machine"] = {**old["machine"], "ram_available_at_start_gb_runs":
                             old["machine"].get("ram_available_at_start_gb_runs",
                                                [old["machine"]["ram_available_at_start_gb"]]) + [ram_at_start]}
        report["method"] = {**old["method"], **({"qdrant_server": server_note} if server_ok else {})}
        if parity is None:
            report["golden_real_parity"] = old.get("golden_real_parity")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {args.out}")


def _dist_version(name: str) -> str:
    from importlib.metadata import version
    return version(name)


if __name__ == "__main__":
    main()
