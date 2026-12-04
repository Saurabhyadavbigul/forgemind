import numpy as np

from forgemind.ingest.chunker import chunk_sections
from forgemind.ingest.loaders import Section
from forgemind.retrieval.indexes import BM25Index, DenseIndex, tokenize, top_k
from forgemind.retrieval.retriever import rrf_fuse


def test_chunker_respects_size_overlap_and_sections():
    words = " ".join(f"w{i}." for i in range(500))
    secs = [Section("a.md", "Doc A", "Motors", 1, words), Section("a.md", "Doc A", "Pumps", 2, "short pump text here ok")]
    chunks = list(chunk_sections(secs, chunk_size=100, overlap=20))
    motor = [c for c in chunks if c.section == "Motors"]
    assert all(len(c.text.split("\n", 1)[1].split()) <= 100 for c in motor)
    assert len(motor) >= 5
    # overlap: last 20 words of chunk n start chunk n+1
    first, second = (c.text.split("\n", 1)[1].split() for c in motor[:2])
    assert first[-20:] == second[:20]
    assert any(c.section == "Pumps" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_doc_id_is_relative_path_and_csv_cites_rows(tmp_path):
    from forgemind.ingest.loaders import load_any

    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "guide.md").write_text("# Guide\n\n## Pumps\n\nCheck the seal.", encoding="utf-8")
    (tmp_path / "logs.csv").write_text("equipment,symptom\nPump,leak\n", encoding="utf-8")
    ids = {s.doc_id for p in sorted(tmp_path.rglob("*.*")) for s in load_any(p, tmp_path)}
    assert ids == {"a/guide.md", "b/guide.md", "logs.csv"}
    chunks = list(chunk_sections(load_any(tmp_path / "logs.csv", tmp_path), 50, 5))
    assert ", row 1" in chunks[0].citation()


def test_chunker_drops_exact_duplicates():
    secs = [Section("a.md", "A", "x", 1, "identical paragraph of text here"),
            Section("a.md", "A", "x", 1, "identical paragraph of text here")]
    assert len(list(chunk_sections(secs, 50, 5))) == 1


def test_top_k_matches_full_sort():
    rng = np.random.default_rng(0)
    s = rng.random(1000)
    assert list(top_k(s, 10)) == list(np.argsort(-s)[:10])


def test_bm25_matches_reference_implementation():
    docs = ["motor overheating fan cover", "pump cavitation noise", "motor vibration alignment motor"]
    idx = BM25Index().fit(docs)
    k1, b = 1.5, 0.75
    toks = [tokenize(d) for d in docs]
    avg = sum(map(len, toks)) / len(toks)

    def ref(q, d):
        score = 0.0
        for t in set(tokenize(q)):
            df = sum(t in x for x in toks)
            if not df:
                continue
            idf = np.log1p((len(docs) - df + 0.5) / (df + 0.5))
            tf = toks[d].count(t)
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(toks[d]) / avg))
        return score

    got = idx.scores("motor overheating")
    np.testing.assert_allclose(got, [ref("motor overheating", d) for d in range(3)], rtol=1e-5)


def test_dense_index_returns_best_match():
    v = np.eye(4, dtype=np.float32)
    idx, scores = DenseIndex(v).search(np.array([0, 0, 1, 0], dtype=np.float32), 2)
    assert idx[0] == 2 and scores[0] == 1.0


def test_rrf_rewards_agreement():
    fused = dict(rrf_fuse([[1, 2, 3], [2, 1, 4]], k=60))
    assert fused[1] == fused[2] > fused[3] > 0
    assert max(fused, key=fused.get) in (1, 2)


def test_retriever_finds_right_section(engine):
    res = engine.retriever.retrieve("pump sounds like gravel", mode="hybrid_rerank")
    assert "Cavitation" in res.items[0].chunk.section
    assert res.confidence is not None and res.confidence > 0.2


def test_rerank_candidate_cap_and_score_reuse(engine):
    r = engine.retriever
    calls = []
    real = r.reranker.score

    def counting(q, passages):
        calls.append(len(passages))
        return real(q, passages)

    old_n, r.reranker.score, r.rerank_candidates = r.rerank_candidates, counting, 4
    try:
        cache: dict[int, float] = {}
        res = r.retrieve("pump seal leaking", rerank_cache=cache)
        assert calls == [4] and "rerank" in res.timings and "retrieval" in res.timings
        r.retrieve(["pump seal leaking"], rerank_cache=cache)          # same query: nothing re-scored
        assert calls == [4]
    finally:
        r.reranker.score, r.rerank_candidates = real, old_n


def test_diversity_cap(engine):
    res = engine.retriever.retrieve("belt slippage drive pulley take-up", mode="hybrid", k=5)
    keys = [(r.chunk.doc_id, r.chunk.section) for r in res.items]
    assert max(keys.count(k) for k in keys) <= 2
