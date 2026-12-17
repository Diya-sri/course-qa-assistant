"""Step 1 of the pipeline: read PDFs into page-level text.

We keep one record per page so every answer can cite "file, page N".
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

log = logging.getLogger(__name__)

# Glyphs that PDF exporters commonly use for slide bullets. pypdf often returns
# them as odd control characters (for example \x7f), so we normalise them.
BULLET_CHARS = "\x7f\u2022\u25aa\u25cf\u25e6\u2023\u2043\uf0b7\uf0a7\u25a0\u2219"
_BULLET_RE = re.compile(rf"^\s*[{BULLET_CHARS}\-\*]\s+")


@dataclass
class Page:
    source: str  # file name, e.g. "lecture03_transformers.pdf"
    page: int    # 1-based page number, as a person would cite it
    text: str


def clean_text(raw: str) -> str:
    """Normalise extracted PDF text.

    - removes soft hyphens and re-joins words hyphenated across a line break
    - turns bullet glyphs into a plain "- " marker
    - joins lines that were wrapped in the middle of a sentence
    """
    text = raw.replace("\u00ad", "").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    lines: list[str] = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            continue
        is_bullet = bool(_BULLET_RE.match(line))
        if is_bullet:
            line = "- " + _BULLET_RE.sub("", line)
        prev = lines[-1] if lines else ""
        # A line that starts in lower case and follows a line without closing
        # punctuation is almost always the rest of a wrapped sentence.
        if prev and not is_bullet and line[:1].islower() and not prev.endswith((".", "!", "?", ":")):
            lines[-1] = prev + " " + line
        else:
            lines.append(line)
    return "\n".join(lines)


def load_pdf(path: str | Path) -> list[Page]:
    path = Path(path)
    reader = PdfReader(str(path))
    pages = []
    for i, p in enumerate(reader.pages):
        text = clean_text(p.extract_text() or "")
        if text:
            pages.append(Page(source=path.name, page=i + 1, text=text))
    if not pages:
        log.warning("%s has no extractable text (scanned PDF? OCR is not supported)", path.name)
    return pages


def load_folder(folder: str | Path) -> list[Page]:
    folder = Path(folder)
    files = sorted(folder.glob("*.pdf"))
    if not files:
        raise FileNotFoundError(f"No PDF files found in {folder}")
    pages: list[Page] = []
    for f in files:
        pages.extend(load_pdf(f))
    log.info("Loaded %d pages from %d PDFs", len(pages), len(files))
    return pages
