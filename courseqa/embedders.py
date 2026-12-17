"""Turn text into vectors for dense (semantic) retrieval.

Two embedders share one small interface (`fit`, `encode`, `save`, `load`):

* `SentenceTransformerEmbedder` (default, "minilm"): a pretrained neural model,
  all-MiniLM-L6-v2 (384 dimensions, ~90 MB, runs on CPU). It understands that
  "how big a step to take" is related to "learning rate" even with no shared words.
* `LSAEmbedder` ("lsa"): TF-IDF followed by truncated SVD (latent semantic
  analysis). Fully offline, no model download, used in tests and CI, and a
  useful classical baseline to compare against.

All vectors are L2-normalised, so the inner product equals cosine similarity.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

DEFAULT_ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class SentenceTransformerEmbedder:
    kind = "sentence-transformers"

    def __init__(self, model_name: str = DEFAULT_ST_MODEL, device: str | None = None):
        self.model_name = model_name
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:  # pragma: no cover - depends on optional install
                raise ImportError(
                    "sentence-transformers is not installed. Run `pip install -r requirements-ml.txt`, "
                    "or use --embedder lsa for the offline embedder."
                ) from e
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def name(self) -> str:
        return self.model_name

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        return self  # pretrained: nothing to fit

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(list(texts), batch_size=32, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")

    def save(self, folder: Path) -> None:
        (folder / "embedder.json").write_text(json.dumps({"kind": self.kind, "model_name": self.model_name}))


class LSAEmbedder:
    kind = "lsa"
    name = "tfidf-svd"

    def __init__(self, n_components: int = 128):
        self.n_components = n_components
        self.vectorizer = None
        self.svd = None

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2), min_df=1)
        tfidf = self.vectorizer.fit_transform(texts)
        n = max(2, min(self.n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n, random_state=0)
        self.svd.fit(tfidf)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.vectorizer is None:
            raise RuntimeError("LSAEmbedder must be fit on the corpus before encoding")
        return _normalize(self.svd.transform(self.vectorizer.transform(list(texts))))

    def save(self, folder: Path) -> None:
        (folder / "embedder.json").write_text(json.dumps({"kind": self.kind}))
        with open(folder / "lsa.pkl", "wb") as f:
            pickle.dump({"vectorizer": self.vectorizer, "svd": self.svd}, f)


def make_embedder(name: str):
    """'minilm' -> MiniLM, 'lsa' -> offline TF-IDF+SVD, anything else -> a
    sentence-transformers model id such as 'BAAI/bge-small-en-v1.5'."""
    if name == "lsa":
        return LSAEmbedder()
    if name == "minilm":
        return SentenceTransformerEmbedder(DEFAULT_ST_MODEL)
    return SentenceTransformerEmbedder(name)


def load_embedder(folder: Path):
    meta = json.loads((folder / "embedder.json").read_text())
    if meta["kind"] == "lsa":
        emb = LSAEmbedder()
        # The pickle is written by this project when you build an index. Only
        # load index folders you built yourself: pickle can run code.
        with open(folder / "lsa.pkl", "rb") as f:
            state = pickle.load(f)
        emb.vectorizer, emb.svd = state["vectorizer"], state["svd"]
        return emb
    return SentenceTransformerEmbedder(meta["model_name"])
