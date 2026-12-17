"""The whole RAG pipeline in one place: PDFs -> chunks -> index -> retrieve -> answer."""
from __future__ import annotations

import logging
import time
from pathlib import Path

from .chunker import chunk_pages
from .embedders import make_embedder
from .generators import Answer, make_generator, parse_citations
from .pdf_loader import load_folder
from .retrieval import CourseIndex

log = logging.getLogger(__name__)


def build_index(pdf_dirs: str | Path | list, embedder: str = "minilm", max_words: int = 120,
                overlap_sentences: int = 1) -> CourseIndex:
    """Read every PDF in one folder (or a list of folders) and index it."""
    dirs = pdf_dirs if isinstance(pdf_dirs, (list, tuple)) else [pdf_dirs]
    pages = []
    for d in dirs:
        if Path(d).is_dir() and any(Path(d).glob("*.pdf")):
            pages.extend(load_folder(d))
    if not pages:
        raise FileNotFoundError(f"No PDFs with text found in {', '.join(map(str, dirs))}")
    chunks = chunk_pages(pages, max_words=max_words, overlap_sentences=overlap_sentences)
    t0 = time.perf_counter()
    index = CourseIndex(chunks, make_embedder(embedder))
    log.info("Indexed %d chunks from %d pages in %.1fs", len(chunks), len(pages), time.perf_counter() - t0)
    return index


class CourseQA:
    def __init__(self, index: CourseIndex, generator: str | object = "extractive",
                 retriever: str = "hybrid", k: int = 5, model: str | None = None):
        self.index = index
        self.retriever = retriever
        self.k = k
        if isinstance(generator, str):
            generator = make_generator(generator, idf=index.bm25.idf, model=model)
        self.generator = generator

    def ask(self, question: str) -> Answer:
        hits = self.index.search(question, k=self.k, mode=self.retriever)
        text = self.generator.generate(question, hits)
        return Answer(question=question, text=text, citations=parse_citations(text, hits),
                      hits=hits, backend=getattr(self.generator, "name", type(self.generator).__name__))
