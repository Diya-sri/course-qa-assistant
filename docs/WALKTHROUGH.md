# Walkthrough: how the Course Q&A Assistant works

This follows one question through the system, then covers the questions an interviewer is likely to ask.

## The idea in one paragraph

A language model on its own can't answer questions about your lecture slides: it never saw them, and
when it doesn't know, it may invent an answer. Retrieval-augmented generation (RAG) fixes both by
first searching your documents for the passages that matter, then asking the model to answer using
only those passages and to say which ones it used. This project is that loop, with each step in its
own small file.

## One question, start to finish

Question: **"Which regularizer can set weights exactly to zero?"**
(Numbers below are from the offline TF-IDF+SVD embedder on the sample lectures.)

### 1. Ingest: `pdf_loader.py`
Before any question, every PDF page becomes a `Page(source, page, text)`. PDF text extraction is
messy, so `clean_text` turns bullet glyphs (pypdf returned `\x7f` for the sample slides' bullets) into
`- `, re-joins words split by a hyphen at a line end, and joins a line onto the previous one when it
starts in lower case and the previous line has no closing punctuation (a wrapped sentence).

### 2. Chunk: `chunker.py`
Each page is cut into chunks of at most 120 words, on sentence boundaries, with one sentence of overlap
between neighbours. Three details matter:
- A chunk never crosses a page, so it always has exactly one page to cite.
- A line that repeats on at least half the pages of a PDF (deck title, course code, footer) is dropped;
  it would otherwise match every query a little.
- Each chunk starts with its slide title (`"Regularization: ridge and lasso: Regularization adds..."`),
  so a chunk that only says "it drives some weights to zero" still says what "it" is.

The sample slides are short, so each of the 34 pages became one chunk.

### 3. Index and search: `retrieval.py`, `embedders.py`
The question is tokenized (lower case, stop words and question words like "does" removed):
`['regularizer', 'set', 'weights', 'exactly', 'zero']`.

**BM25** scores chunks by the query words they contain. Rare words count more (inverse document
frequency), repeated words count less and less (the `k1` term), and long chunks are penalised a little
(the `b` term). Top results: lecture 1 page 6 (score 11.4), lecture 1 page 8 (5.3), lecture 2 page 8 (4.4).

**Dense search** embeds the question into the same vector space as the chunks and finds the nearest
chunks by cosine similarity, using FAISS. With MiniLM, "how big a step to take" lands near "learning
rate" even with no shared words. Top results: lecture 1 page 6 (0.93), lecture 1 page 8 (0.33), lecture 2 page 8 (0.21).

**Hybrid** merges the two lists with Reciprocal Rank Fusion: each chunk gets `1/(60 + rank)` from each
list it appears in, and the scores are added. Ranks are comparable across methods even though BM25
scores (11.4) and cosine scores (0.93) are not. Lecture 1 page 6 is first in both lists, so it gets
`1/61 + 1/61 = 0.0328` and ranks first.

### 4. Answer: `generators.py`
The top 5 chunks are numbered and given to the generator:

```
[1] lecture01_linear_models.pdf, page 6:
Regularization: ridge and lasso: Regularization adds a penalty ...
[2] lecture01_linear_models.pdf, page 8:
Summary: Linear regression minimizes MSE ...
```

- With an LLM (`hf` or `ollama`), the system prompt says: answer only from the sources, cite them like
  `[1]`, and if they don't contain the answer, say exactly "I couldn't find this in the course materials."
- The `extractive` answerer needs no model: it scores every sentence in the retrieved chunks by how much
  of the question it covers (rare words weigh more) and returns the best one or two, each tagged with its
  chunk number. If the best sentence covers less than 35% of the question, it abstains.

Answer here: *"Ridge regression adds an L2 penalty ... rarely makes them exactly zero. [1] Lasso
regression adds an L1 penalty ... drives some weights exactly to zero and therefore performs feature
selection. [1]"* It is correct but shows the extractive limit: it quotes both sentences instead of
saying "lasso". An LLM would answer in one sentence.

Finally `parse_citations` turns `[1]` into `lecture01_linear_models.pdf, page 6`, ignoring any number
that wasn't one of the retrieved chunks (a made-up citation). The web app links each citation to
`/pdf/lecture01_linear_models.pdf#page=6`, which opens the PDF at that page.

## The other pieces

- `pipeline.py`: `build_index(folder, embedder)` runs steps 1 to 3; `CourseQA.ask(question)` runs search and generation.
- `__main__.py`: the CLI (`python -m courseqa ingest ...`, `python -m courseqa ask ...`).
- `app.py`: Flask app with `/api/ask`, `/api/upload` (re-indexes after an upload; checks the file really starts with `%PDF-`), `/api/documents`, and `/pdf/<name>` (uses `secure_filename` so `../app.py` can't be requested).
  On the public demo (`COURSEQA_UPLOAD_SCOPE=visitor`) each browser gets a random id in a signed session cookie,
  its uploads go to their own folder, and its index is the sample lectures plus its own files. Uploads are capped
  by size, page count and file count, password-protected or scanned PDFs are rejected, old visitor folders are
  deleted after 2 hours, and only the 5 most recent visitor indexes stay in memory so the app fits in 512 MB.
- `eval/run_eval.py`: retrieval hit@k and MRR for all three retrievers, then answer metrics for one generator.
- `tests/`: 27 pytest tests. A fake embedder tests the FAISS path and a fake LLM tests the pipeline, so CI never downloads a model.

## Questions you may be asked

**Why chunk at all? Why not embed whole pages or whole PDFs?**
An embedding is one vector per text. A whole lecture squeezed into one vector blurs every topic together,
and the generator's context window is limited. Small chunks match a question more precisely and keep
the prompt short. Too small and a chunk loses context, which is why chunks carry their slide title and overlap.

**Why hybrid retrieval instead of only embeddings?**
Embeddings are good at meaning but can miss exact rare terms, abbreviations and names ("RoPE", "F1").
BM25 is the reverse. Course questions have both. RRF combines them using ranks only, so no score scaling is needed.

**What does FAISS do here, and when would you change the index type?**
It stores the chunk vectors and finds the ones with the highest inner product with the query vector.
Vectors are normalised, so inner product equals cosine similarity. `IndexFlatIP` compares against every
vector exactly; that's fine for thousands of chunks. For millions you'd use an approximate index such as HNSW or IVF, trading a little recall for speed.

**How do you stop the model from making things up?**
Four layers: it only sees retrieved passages; the prompt tells it to answer only from them and to say
when they don't contain the answer; every claim must cite a source number; and citations that don't
match a retrieved chunk are discarded. The evaluation checks abstention on unanswerable questions.

**How did you evaluate it?**
56 hand-labelled questions with gold pages. Retrieval: hit@k (a correct page is in the top k) and MRR
(how high the first correct page ranks). Answers: whether they cite a correct page, contain an expected
key term, abstain on the 6 out-of-scope questions, and avoid abstaining on answerable ones.

**What would you improve?**
A cross-encoder re-ranker over the top 20 chunks; a larger, held-out question set built from real course
questions; OCR for scanned slides; follow-up questions with conversation memory; a hosted vector database
(for example MongoDB Atlas Vector Search) for many courses at once.

**What is BM25's formula?**
For each query term: `idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len/avg_len))`, summed over terms,
with `k1 = 1.5` and `b = 0.75` here. It's in `retrieval.py` as plain Python.
