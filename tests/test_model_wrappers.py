"""sentence-transformers wrappers, tested with a fake module (no model download)."""
import sys
import types

import numpy as np
import pytest


@pytest.fixture
def fake_st(monkeypatch):
    mod = types.ModuleType("sentence_transformers")

    class SentenceTransformer:
        def __init__(self, name, device=None):
            self.calls = []

        def get_sentence_embedding_dimension(self):
            return 4

        def encode(self, texts, batch_size=32, show_progress_bar=False):
            self.calls.append(list(texts))
            return np.ones((len(texts), 4)) * 3

    class CrossEncoder:
        outputs = [0.9, 0.01]

        def __init__(self, name, device=None, max_length=512):
            pass

        def predict(self, pairs, batch_size=32, show_progress_bar=False):
            return np.array(self.outputs[: len(pairs)])

    mod.SentenceTransformer, mod.CrossEncoder = SentenceTransformer, CrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    return mod


def test_st_embedder_normalises_and_prefixes_queries(fake_st):
    from forgemind.retrieval.embeddings import STEmbedder

    e = STEmbedder("BAAI/bge-small-en-v1.5")
    v = e.embed_query("motor hot")
    assert e.dim == 4 and np.isclose(np.linalg.norm(v), 1.0)
    assert e.model.calls[-1][0].startswith(STEmbedder.QUERY_PREFIX)
    e.embed_documents(["doc"])
    assert e.model.calls[-1] == ["doc"]                     # no prefix on documents


def test_cross_encoder_probabilities_not_double_sigmoided(fake_st):
    from forgemind.retrieval.reranker import CrossEncoderReranker

    r = CrossEncoderReranker("x")
    assert r.score("q", ["a", "b"]) == pytest.approx([0.9, 0.01])
    fake_st.CrossEncoder.outputs = [4.0, -4.0]              # raw logits -> sigmoid applied
    s = r.score("q", ["a", "b"])
    assert s[0] > 0.98 and s[1] < 0.02
