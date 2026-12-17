"""Command line interface.

    python -m courseqa ingest data/sample_lectures --index index --embedder minilm
    python -m courseqa ask "Why divide by sqrt(d_k) in attention?" --index index
    python -m courseqa ask "..." --index index --generator hf      # local open LLM
    python -m courseqa ask "..." --index index --generator ollama  # Ollama
"""
from __future__ import annotations

import argparse
import logging
import sys

from .pipeline import CourseQA, build_index
from .retrieval import CourseIndex


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="courseqa", description="Ask questions about your lecture PDFs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="read PDFs and build a search index")
    ing.add_argument("pdf_dir")
    ing.add_argument("--index", default="index")
    ing.add_argument("--embedder", default="minilm", help="minilm (default), lsa (offline) or a sentence-transformers model id")
    ing.add_argument("--max-words", type=int, default=120)
    ing.add_argument("--overlap", type=int, default=1, help="sentences shared between neighbouring chunks")

    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("--index", default="index")
    ask.add_argument("--retriever", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ask.add_argument("--generator", default="extractive", choices=["extractive", "hf", "ollama"])
    ask.add_argument("--model", default=None, help="model name for the hf or ollama generator")
    ask.add_argument("-k", type=int, default=5)
    ask.add_argument("--show-sources", action="store_true")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.cmd == "ingest":
        try:
            index = build_index(args.pdf_dir, embedder=args.embedder, max_words=args.max_words,
                                overlap_sentences=args.overlap)
        except (ImportError, FileNotFoundError) as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        index.save(args.index)
        print(f"Saved index with {len(index.chunks)} chunks to {args.index}/")
        return 0

    qa = CourseQA(CourseIndex.load(args.index), generator=args.generator, retriever=args.retriever,
                  k=args.k, model=args.model)
    try:
        ans = qa.ask(args.question)
    except (RuntimeError, ImportError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(ans.text)
    if ans.citations:
        print("\nCitations:")
        for c in ans.citations:
            print(f"  [{c.n}] {c.source}, page {c.page}")
    if args.show_sources:
        print("\nRetrieved:")
        for h in ans.hits:
            print(f"  [{h.rank}] {h.chunk.source} p.{h.chunk.page} score={h.score:.3f}  {h.chunk.text[:90]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
