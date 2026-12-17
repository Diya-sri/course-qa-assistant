import numpy as np
import pytest

from courseqa.chunker import Chunk
from courseqa.retrieval import BM25, CourseIndex, reciprocal_rank_fusion, tokenize


def test_tokenize_drops_stop_and_question_words():
    assert tokenize("What does the Lasso penalty do?") == ["lasso", "penalty"]


def test_bm25_prefers_documents_with_rare_query_terms():
    docs = ["the cat sat on the mat", "dogs chase cats", "gradient descent uses a learning rate"]
    bm = BM25().fit(docs)
    assert bm.search("learning rate", k=3)[0][0] == 2
    assert bm.search("unrelated zebra", k=3) == []


def test_rrf_rewards_agreement_between_rankings():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert [d for d, _ in fused][:2] == [1, 3]
    assert pytest.approx(fused[0][1]) == 1 / 61 + 1 / 62


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: lets us test the FAISS
    path without downloading a model."""
    kind, name = "fake", "fake"

    def fit(self, texts):
        return self

    def encode(self, texts):
        out = np.zeros((len(texts), 64), dtype="float32")
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, sum(map(ord, tok)) % 64] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms


def test_dense_and_hybrid_search_with_fake_embedder():
    chunks = [Chunk(0, "a.pdf", 1, "dropout randomly zeroes activations", ""),
              Chunk(1, "a.pdf", 2, "adam combines momentum and rmsprop", ""),
              Chunk(2, "b.pdf", 1, "lasso gives sparse weights", "")]
    idx = CourseIndex(chunks, FakeEmbedder())
    for mode in ("bm25", "dense", "hybrid"):
        hits = idx.search("adam momentum", k=2, mode=mode)
        assert hits[0].chunk.id == 1, mode
        assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    with pytest.raises(ValueError):
        idx.search("x", mode="nope")


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_sample_lectures_retrieval(lsa_index, mode):
    hits = lsa_index.search("Why divide by the square root of d_k in attention?", k=3, mode=mode)
    assert any(h.chunk.source == "lecture03_transformers.pdf" and h.chunk.page == 3 for h in hits)


def test_index_save_and_load_roundtrip(lsa_index, tmp_path):
    lsa_index.save(tmp_path)
    loaded = CourseIndex.load(tmp_path)
    assert len(loaded.chunks) == len(lsa_index.chunks)
    q = "What is the dying ReLU problem?"
    assert [h.chunk.id for h in loaded.search(q, 5, "hybrid")] == [h.chunk.id for h in lsa_index.search(q, 5, "hybrid")]
