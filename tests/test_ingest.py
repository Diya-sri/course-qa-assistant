from courseqa.chunker import chunk_pages, find_boilerplate, split_sentences
from courseqa.pdf_loader import Page, clean_text, load_folder


def test_clean_text_joins_wrapped_lines_and_normalises_bullets():
    raw = "Slide title\n\x7f First point that wraps\nonto a second line.\n\x7f Second point.\nhyphen-\nated word."
    out = clean_text(raw)
    assert "- First point that wraps onto a second line." in out
    assert "- Second point." in out
    assert "hyphenated" in out


def test_load_folder_reads_every_page_with_page_numbers(sample_dir):
    pages = load_folder(sample_dir)
    assert len(pages) == 34
    assert {p.source for p in pages} == {f.name for f in sample_dir.glob("*.pdf")}
    first = [p for p in pages if p.source == "lecture03_transformers.pdf"]
    assert [p.page for p in first] == list(range(1, 10))
    assert "sqrt(d_k)" in first[2].text


def test_split_sentences_handles_bullets_and_periods():
    s = split_sentences("- One. Two is here.\n- Three without period")
    assert s == ["One.", "Two is here.", "Three without period"]


def _pages(n=4):
    return [Page("deck.pdf", i + 1, f"Course Header\nTitle {i}\n- Sentence {i} about topic {i}.") for i in range(n)]


def test_boilerplate_lines_are_detected_and_removed():
    pages = _pages()
    assert "Course Header" in find_boilerplate(pages)["deck.pdf"]
    chunks = chunk_pages(pages)
    assert all("Course Header" not in c.text for c in chunks)
    assert chunks[0].title == "Title 0"
    assert chunks[0].text.startswith("Title 0: ")


def test_chunks_never_cross_pages_and_overlap():
    long_text = "Big slide\n" + "\n".join(f"- Sentence number {i} has exactly seven words." for i in range(40))
    pages = [Page("a.pdf", 1, long_text), Page("a.pdf", 2, "Other slide\n- Short page.")]
    chunks = chunk_pages(pages, max_words=50, overlap_sentences=1)
    page1 = [c for c in chunks if c.page == 1]
    assert len(page1) > 1
    assert all(len(c.text.split()) <= 50 + 12 for c in page1)  # body limit + title + one long sentence
    # the last sentence of chunk i is repeated as the first sentence of chunk i+1
    body = lambda c: c.text.split(": ", 1)[1]
    last_of_first = split_sentences(body(page1[0]))[-1]
    assert body(page1[1]).startswith(last_of_first)
    assert [c.id for c in chunks] == list(range(len(chunks)))
    assert chunks[-1].page == 2 and "Short page." in chunks[-1].text
