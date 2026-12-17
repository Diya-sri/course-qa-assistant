"""Step 3: find the chunks most relevant to a question.

Three retrievers:
* BM25 (keyword): great at exact terms such as "lasso", "RoPE" or "F1".
* Dense (FAISS over embeddings): great at paraphrases with no shared words.
* Hybrid: merges both rankings with Reciprocal Rank Fusion (RRF).

RRF scores each chunk as the sum of 1 / (k + rank) over the rankings it appears
in. It only uses ranks, so we never have to put BM25 scores (unbounded) and
cosine similarities (-1..1) on the same scale.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .chunker import Chunk
from .embedders import load_embedder

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
# Words that appear in questions but say nothing about the topic.
QUESTION_WORDS = {"does", "do", "did", "doing", "explain", "describe", "difference", "mean", "means",
                  "meant", "tell", "lecture", "slide", "slides", "course", "according"}
STOP_WORDS = ENGLISH_STOP_WORDS | QUESTION_WORDS


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP_WORDS]


class BM25:
    """Okapi BM25, written out so every term is visible.

    score(q, d) = sum over query terms t of
        idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

    k1 controls how quickly repeated terms stop adding score; b controls how much
    long documents are penalised.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, texts: list[str]) -> "BM25":
        docs = [tokenize(t) for t in texts]
        self.n_docs = len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype="float32")
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self.postings[term].append((i, tf))
        self.idf = {t: math.log(1 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.postings.items()}
        return self

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype="float32")
        for term in set(tokenize(query)):
            for i, tf in self.postings.get(term, []):
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += self.idf[term] * tf * (self.k1 + 1) / denom
        return scores

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]


class DenseIndex:
    """Exact nearest-neighbour search with FAISS. IndexFlatIP on normalised
    vectors is cosine similarity. For a few thousand chunks exact search takes
    milliseconds; for millions you would switch to an approximate index such as
    IndexHNSWFlat or IndexIVFFlat."""

    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)

    def add(self, vectors: np.ndarray) -> None:
        self.index.add(np.ascontiguousarray(vectors, dtype="float32"))

    def search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(np.ascontiguousarray(qvec.reshape(1, -1), dtype="float32"), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class CourseIndex:
    """Everything needed to search a set of PDFs: chunks, BM25, FAISS, embedder."""

    def __init__(self, chunks: list[Chunk], embedder, vectors: np.ndarray | None = None):
        self.chunks = chunks
        self.embedder = embedder
        texts = [c.text for c in chunks]
        self.bm25 = BM25().fit(texts)
        if vectors is None:
            embedder.fit(texts)
            vectors = embedder.encode(texts)
        self.vectors = np.asarray(vectors, dtype="float32")
        self.dense = DenseIndex(self.vectors.shape[1])
        self.dense.add(self.vectors)

    def search(self, query: str, k: int = 5, mode: str = "hybrid", pool: int = 30) -> list[Hit]:
        if mode == "bm25":
            ranked = self.bm25.search(query, k)
        elif mode == "dense":
            ranked = self.dense.search(self.embedder.encode([query])[0], k)
        elif mode == "hybrid":
            bm = [i for i, _ in self.bm25.search(query, pool)]
            de = [i for i, _ in self.dense.search(self.embedder.encode([query])[0], pool)]
            ranked = reciprocal_rank_fusion([bm, de])[:k]
        else:
            raise ValueError(f"unknown retrieval mode {mode!r}; use bm25, dense or hybrid")
        return [Hit(self.chunks[i], s, r) for r, (i, s) in enumerate(ranked, start=1)]

    # --- persistence -------------------------------------------------------
    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "chunks.jsonl", "w") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict()) + "\n")
        np.save(folder / "vectors.npy", self.vectors)
        self.embedder.save(folder)

    @classmethod
    def load(cls, folder: str | Path) -> "CourseIndex":
        folder = Path(folder)
        with open(folder / "chunks.jsonl") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        vectors = np.load(folder / "vectors.npy")
        return cls(chunks, load_embedder(folder), vectors=vectors)
