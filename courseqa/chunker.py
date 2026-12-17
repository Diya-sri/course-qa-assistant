"""Step 2: split pages into overlapping chunks that never cross a page boundary.

Why per page? A chunk that spans two pages could not be cited to one page.
Why overlap? A sentence near the end of one chunk is repeated at the start of the
next, so a fact that straddles the split point still appears whole in one chunk.
Why a header? Each chunk starts with its slide title, so a chunk like "It is
trained by minimizing the log loss" still says it is about logistic regression.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from .pdf_loader import Page

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])|\n")


@dataclass
class Chunk:
    id: int
    source: str
    page: int
    text: str     # what gets indexed and shown to the generator (title + body)
    title: str    # slide or page title

    def to_dict(self) -> dict:
        return asdict(self)


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT_SPLIT.split(text)]
    return [s.removeprefix("- ").strip() for s in parts if s and s.strip("- ")]


def find_boilerplate(pages: list[Page], min_share: float = 0.5) -> dict[str, set[str]]:
    """Lines repeated on at least half the pages of one PDF (deck title, course
    code, footer) carry no information for retrieval, so we drop them."""
    by_source: dict[str, list[Page]] = defaultdict(list)
    for p in pages:
        by_source[p.source].append(p)
    result: dict[str, set[str]] = {}
    for source, plist in by_source.items():
        if len(plist) < 3:
            result[source] = set()
            continue
        counts = Counter(line for p in plist for line in set(p.text.split("\n")))
        result[source] = {line for line, c in counts.items() if c / len(plist) >= min_share}
    return result


def _is_title(line: str, max_words: int = 12) -> bool:
    return (not line.startswith("- ") and len(line.split()) <= max_words
            and not line.endswith((".", "?", "!")))


def chunk_pages(pages: list[Page], max_words: int = 120, overlap_sentences: int = 1) -> list[Chunk]:
    boilerplate = find_boilerplate(pages)
    chunks: list[Chunk] = []
    for page in pages:
        lines = [ln for ln in page.text.split("\n")
                 if ln.strip() and ln not in boilerplate[page.source] and not ln.strip().isdigit()]
        if not lines:
            continue
        title = lines[0] if _is_title(lines[0]) else ""
        sentences = split_sentences("\n".join(lines[1:] if title else lines))
        if not sentences:
            if title:  # a title-only slide is still worth indexing
                sentences = [title]
            else:
                continue

        current: list[str] = []
        words = 0
        for sent in sentences:
            n = len(sent.split())
            if current and words + n > max_words:
                chunks.append(_make(chunks, page, title, current))
                current = current[-overlap_sentences:] if overlap_sentences else []
                words = sum(len(s.split()) for s in current)
            current.append(sent)
            words += n
        if current:
            chunks.append(_make(chunks, page, title, current))
    return chunks


def _make(chunks: list[Chunk], page: Page, title: str, sentences: list[str]) -> Chunk:
    body = " ".join(sentences)
    text = f"{title}: {body}" if title and body != title else body
    return Chunk(id=len(chunks), source=page.source, page=page.page, text=text, title=title)
