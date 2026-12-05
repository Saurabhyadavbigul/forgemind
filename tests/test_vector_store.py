"""Pluggable vector store: NumPy default is the v1 path, Qdrant (in-memory / local) matches it exactly,
metadata filters, payload derivation, local-mode lock message, and v1 index compatibility."""
import json
import os
import shutil
from dataclasses import replace

import numpy as np
import pytest

from forgemind.retrieval.indexes import DenseIndex
from forgemind.retrieval.knowledge_base import KnowledgeBase
from forgemind.retrieval.retriever import MODES, Retriever
from forgemind.retrieval.vector_store import (
    EQUIPMENT_TYPES, SOURCE_TYPES, NumpyStore, QdrantConfig, QdrantStore, VectorStoreError, build_vector_store,
    chunk_payload, equipment_type, fingerprint, normalise_filters, payload_counts, source_type)
from forgemind.schemas import Chunk

QUERIES = ["pump cavitation noise", "motor overheating and tripping", "lockout tagout before maintenance",
           "belt conveyor tracking to one side", "scratches on hot rolled strip", "bearing lubrication interval"]


def _rand_unit(n: int, d: int, seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _chunk(doc: str, title: str = "", section: str = "") -> Chunk:
    return Chunk(f"{doc}::0", doc, title or doc, section, 1, "text")


@pytest.fixture(scope="module")
def kb(engine):
    return engine.retriever.kb


@pytest.fixture(scope="module")
def qstore(kb):
    store = build_vector_store("qdrant", kb.dense, kb.chunks, kb.embedder_name, QdrantConfig(in_memory=True))
    yield store
    store.close()


# --------------------------------------------------------------------------- payload
@pytest.mark.parametrize("chunk,src,equip", [
    (_chunk("doe_compressed_air.pdf", "doe compressed air"), "manual", "compressed_air"),
    (_chunk("doe_motors.pdf", "Improving Motor and Drive System Performance"), "manual", "motor"),
    (_chunk("doe_pumps.pdf", "Improving Pumping System Performance"), "manual", "pump"),
    (_chunk("osha_3120_lockout.pdf", "Lockout/Tagout: Control of Hazardous Energy"), "manual", "safety"),
    (_chunk("surface_defects_sop.md", "Hot-Rolled Steel Surface Defect SOP"), "sop", "defect"),
    (_chunk("maintenance_logs.csv", "Maintenance log (synthetic)", "Cooling water pump"), "log", "pump"),
    (_chunk("maintenance_logs.csv", "Maintenance log (synthetic)", "Conveyor drive motor"), "log", "motor"),
    (_chunk("maintenance_logs.csv", "Maintenance log (synthetic)", "Belt conveyor"), "log", "other"),
    (_chunk("belt_conveyor_guide.md", "Belt conveyor guide"), "manual", "other"),
    (_chunk("sopwith_history.md", "Sopwith"), "manual", "other"),          # "sop" must be a whole word
])
def test_payload_source_and_equipment_type(chunk, src, equip):
    assert source_type(chunk) == src and equipment_type(chunk) == equip
    p = chunk_payload(chunk, 7)
    assert p["idx"] == 7 and p["doc"] == chunk.doc_id and p["page"] == 1
    assert p["source_type"] in SOURCE_TYPES and p["equipment_type"] in EQUIPMENT_TYPES


def test_payload_counts_on_sample_index(kb):
    counts = payload_counts(kb.chunks)
    assert sum(counts["source_type"].values()) == len(kb.chunks)
    assert counts["source_type"]["log"] > 0 and counts["source_type"]["sop"] > 0


def test_filters_are_validated():
    assert normalise_filters({"source_type": "log", "doc": ["b", "a", "a"], "section": None}) == \
        {"source_type": ("log",), "doc": ("a", "b")}
    with pytest.raises(ValueError, match="unknown filter"):
        normalise_filters({"equipment": "pump"})


# --------------------------------------------------------------------------- numpy
def test_numpy_store_without_filter_is_exactly_dense_index():
    vecs = _rand_unit(300, 16)
    dense = DenseIndex(vecs)
    store = NumpyStore(dense)
    for q in _rand_unit(5, 16, seed=1):
        a, b = dense.search(q, 10), store.search(q, 10)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_default_retriever_store_is_numpy_and_unchanged(engine, kb):
    """Retriever without a store argument (v1 callers) uses NumPy and gives the same results as the engine."""
    r = Retriever(kb, engine.embedder, engine.retriever.reranker, rerank_candidates=engine.retriever.rerank_candidates)
    assert r.store.name == "numpy"
    for q in QUERIES:
        for mode in MODES:
            a = [x.chunk.chunk_id for x in r.retrieve(q, mode=mode).items]
            b = [x.chunk.chunk_id for x in engine.retriever.retrieve(q, mode=mode).items]
            assert a == b


# --------------------------------------------------------------------------- qdrant parity
def test_qdrant_dense_search_matches_numpy(engine, kb, qstore):
    np_store = NumpyStore.from_chunks(kb.dense, kb.chunks)
    for q in QUERIES:
        vec = engine.embedder.embed_query(q)
        (ia, sa), (ib, sb) = np_store.search(vec, 30), qstore.search(vec, 30)
        _assert_same_ranking(ia, sa, ib, sb)


def test_qdrant_retrieval_matches_numpy_in_every_mode(engine, kb, qstore):
    rq = Retriever(kb, engine.embedder, engine.retriever.reranker, engine.retriever.candidates,
                   engine.retriever.final_k, engine.retriever.rrf_k,
                   rerank_candidates=engine.retriever.rerank_candidates, store=qstore)
    for q in QUERIES:
        for mode in MODES:
            a = engine.retriever.retrieve(q, mode=mode)
            b = rq.retrieve(q, mode=mode)
            assert [x.chunk.chunk_id for x in a.items] == [x.chunk.chunk_id for x in b.items], (q, mode)
            assert a.confidence == b.confidence


def test_qdrant_on_random_vectors_matches_exact_numpy():
    vecs = _rand_unit(2000, 32, seed=3)
    payloads = [{"idx": i, "doc": f"d{i % 4}", "source_type": "manual", "equipment_type": "pump",
                 "section": "", "chunk_id": str(i), "page": 1} for i in range(2000)]
    store = QdrantStore.open(QdrantConfig(in_memory=True), vecs, payloads, "rand")
    try:
        np_store = NumpyStore(DenseIndex(vecs), payloads)
        for q in _rand_unit(10, 32, seed=4):
            (ia, sa), (ib, sb) = np_store.search(q, 10), store.search(q, 10)
            _assert_same_ranking(ia, sa, ib, sb)
            (ia, sa), (ib, sb) = np_store.search(q, 10, {"doc": "d2"}), store.search(q, 10, {"doc": "d2"})
            assert all(i % 4 == 2 for i in ib)
            _assert_same_ranking(ia, sa, ib, sb)
    finally:
        store.close()


# --------------------------------------------------------------------------- filters
@pytest.mark.parametrize("filters", [{"source_type": "log"}, {"equipment_type": ["pump", "motor"]},
                                     {"source_type": "manual", "equipment_type": "safety"}])
def test_filters_restrict_results_and_backends_agree(engine, kb, qstore, filters):
    rq = Retriever(kb, engine.embedder, engine.retriever.reranker, rerank_candidates=15, store=qstore)
    rn = Retriever(kb, engine.embedder, engine.retriever.reranker, rerank_candidates=15)
    norm = normalise_filters(filters)
    for q in QUERIES:
        for mode in MODES:
            a, b = rn.retrieve(q, mode=mode, filters=filters), rq.retrieve(q, mode=mode, filters=filters)
            assert [x.chunk.chunk_id for x in a.items] == [x.chunk.chunk_id for x in b.items]
            for item in a.items:
                p = chunk_payload(item.chunk, 0)
                assert all(p[k] in v for k, v in norm.items())


def test_filter_matching_nothing_returns_empty(engine):
    res = engine.retriever.retrieve("pump", filters={"doc": "no_such_doc.pdf"})
    assert res.items == []


def test_unfiltered_call_is_unaffected_by_previous_filtered_call(engine):
    before = [x.chunk.chunk_id for x in engine.retriever.retrieve("motor overheating").items]
    engine.retriever.retrieve("motor overheating", filters={"source_type": "log"})
    assert [x.chunk.chunk_id for x in engine.retriever.retrieve("motor overheating").items] == before


# --------------------------------------------------------------------------- local mode
def test_local_mode_persists_reuses_and_rebuilds(tmp_path, kb):
    cfg = QdrantConfig(path=tmp_path / "qdrant")
    payloads = [chunk_payload(c, i) for i, c in enumerate(kb.chunks)]
    fp = fingerprint(kb.dense.vectors, kb.chunks, kb.embedder_name)
    s1 = QdrantStore.open(cfg, kb.dense.vectors, payloads, fp)
    q = kb.dense.vectors[3]
    first = s1.search(q, 5)[0]
    s1.close()
    s2 = QdrantStore.open(cfg, kb.dense.vectors, payloads, fp)           # reuse, same results
    assert np.array_equal(s2.search(q, 5)[0], first) and len(s2) == len(kb.chunks)
    cols = {c.name for c in s2.client.get_collections().collections}
    s2.close()
    s3 = QdrantStore.open(cfg, kb.dense.vectors[:10], payloads[:10], "otherfp")   # index changed -> rebuilt
    names = {c.name for c in s3.client.get_collections().collections}
    assert names == {"forgemind_chunks_otherfp"} and not (cols & names) and len(s3) == 10
    s3.close()


def test_local_mode_second_process_gets_a_clear_message(tmp_path, kb):
    cfg = QdrantConfig(path=tmp_path / "qdrant")
    payloads = [chunk_payload(c, i) for i, c in enumerate(kb.chunks)]
    s1 = QdrantStore.open(cfg, kb.dense.vectors, payloads, "fp")
    try:
        with pytest.raises(VectorStoreError, match="FM_QDRANT_URL") as err:
            QdrantStore.open(cfg, kb.dense.vectors, payloads, "fp")
        assert "docker compose --profile qdrant" in str(err.value)
    finally:
        s1.close()


def test_unnormalised_vectors_are_rejected():
    with pytest.raises(ValueError, match="normalised"):
        QdrantStore.open(QdrantConfig(in_memory=True), np.full((4, 3), 2.0, dtype=np.float32), None, "x")


def test_unknown_backend_is_an_error(kb):
    with pytest.raises(ValueError, match="FM_VECTOR_BACKEND"):
        build_vector_store("faiss", kb.dense, kb.chunks, kb.embedder_name)


# --------------------------------------------------------------------------- engine + index compatibility
def test_v1_index_folder_loads_unchanged_with_both_backends(settings, engine, tmp_path):
    """A v1.0 index (no vector-store keys in meta.json, no qdrant folder) loads without a rebuild."""
    from forgemind.agent.pipeline import ForgeMind
    idx = tmp_path / "index"
    shutil.copytree(settings.index_dir, idx)
    meta_before = (idx / "meta.json").read_text(encoding="utf-8")
    files_before = sorted(p.name for p in idx.iterdir())
    assert set(json.loads(meta_before)) <= {"embedder", "n_chunks", "built_at", "docs_dir", "chunk_size",
                                            "chunk_overlap", "skipped_documents"}
    for backend in ("numpy", "qdrant"):
        s = replace(settings, index_dir=idx, vector_backend=backend, metrics_db=tmp_path / f"{backend}.sqlite")
        fm = ForgeMind.from_settings(s, track=False)
        try:
            assert fm.retriever.store.name == backend
            assert len(fm.retriever.kb.chunks) == len(engine.retriever.kb.chunks)
            assert [x.chunk.chunk_id for x in fm.retriever.retrieve("pump cavitation").items] == \
                   [x.chunk.chunk_id for x in engine.retriever.retrieve("pump cavitation").items]
        finally:
            fm.retriever.store.close()
    assert (idx / "meta.json").read_text(encoding="utf-8") == meta_before        # index files untouched
    assert sorted(p.name for p in idx.iterdir() if p.name != "qdrant") == files_before
    assert (idx / "qdrant").is_dir()                                             # local collection lives beside it


def test_settings_default_backend_is_numpy(settings):
    assert settings.vector_backend == "numpy"
    assert settings.qdrant_folder() == settings.index_dir / "qdrant"


def test_health_reports_vector_store(engine, monkeypatch):
    from fastapi.testclient import TestClient

    from forgemind.api import main
    monkeypatch.setattr(main.ForgeMind, "from_settings", classmethod(lambda cls, *a, **k: engine))
    with TestClient(main.app) as c:
        assert c.get("/health").json()["vector_store"] == "numpy"


@pytest.mark.skipif(not os.environ.get("QDRANT_TEST_URL"), reason="set QDRANT_TEST_URL to test a Qdrant server")
def test_server_mode_matches_numpy(engine, kb):
    """Optional: docker compose --profile qdrant up -d qdrant; QDRANT_TEST_URL=http://localhost:6333 pytest."""
    cfg = QdrantConfig(url=os.environ["QDRANT_TEST_URL"], exact=True)
    payloads = [chunk_payload(c, i) for i, c in enumerate(kb.chunks)]
    store = QdrantStore.open(cfg, kb.dense.vectors, payloads, "pytest")
    try:
        rq = Retriever(kb, engine.embedder, engine.retriever.reranker,
                       rerank_candidates=engine.retriever.rerank_candidates, store=store)
        for q in QUERIES:
            for filters in (None, {"source_type": "log"}):
                a = engine.retriever.retrieve(q, filters=filters)
                b = rq.retrieve(q, filters=filters)
                assert [x.chunk.chunk_id for x in a.items] == [x.chunk.chunk_id for x in b.items]
    finally:
        store.client.delete_collection(store.collection)
        store.close()


# --------------------------------------------------------------------------- helpers
def _assert_same_ranking(ia, sa, ib, sb, tol: float = 1e-5) -> None:
    """Same scores, and the same ids in the same order except inside a group of tied scores
    (float noise may swap them); the last group may be cut differently at the k boundary."""
    assert len(ia) == len(ib) and np.allclose(sa, sb, atol=tol)
    groups = np.split(np.arange(len(sa)), np.flatnonzero(np.abs(np.diff(sa)) > tol) + 1)
    for g in groups[:-1]:
        assert set(ia[g].tolist()) == set(ib[g].tolist()), (g, ia[g], ib[g])
