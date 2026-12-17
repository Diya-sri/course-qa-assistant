# Course Q&A Assistant

Ask questions about your lecture PDFs and get answers that cite the exact file and page they came from.

It is a retrieval-augmented generation (RAG) system built from small, readable parts: PDF parsing,
page-aware chunking, BM25 keyword search, FAISS vector search, hybrid ranking with Reciprocal Rank
Fusion, and a pluggable answer step (a no-model extractive baseline, a local open LLM, or Ollama).
It comes with a Flask web app, a CLI, a labelled evaluation set, unit tests and CI.

Everything runs for free: on a laptop CPU, or on a free Google Colab T4 for the neural models. No API key.

**Live demo:** https://course-qa-assistant.onrender.com (free instance, so the first load after a quiet spell can take up to a minute).

```
$ python -m courseqa ask "Why do we divide by sqrt(d_k) in attention?"
Dividing by the square root of the key dimension d_k keeps the dot products from growing large,
which would push the softmax into regions with tiny gradients. [1]

Citations:
  [1] lecture03_transformers.pdf, page 3
```

## How it works

```mermaid
flowchart LR
    A[Lecture PDFs] --> B[pypdf: text per page]
    B --> C[Chunker: per page, title header, sentence overlap]
    C --> D[BM25 keyword index]
    C --> E[Embedder: MiniLM or TF-IDF+SVD] --> F[FAISS index]
    Q[Question] --> D & F
    D --> G[Reciprocal Rank Fusion]
    F --> G
    G --> H[Top-k chunks, numbered with file and page]
    H --> I[Generator: extractive / local LLM / Ollama]
    I --> J[Answer with citations like 1 and 2, mapped back to pages]
```

1. **Ingest** (`courseqa/pdf_loader.py`): reads each PDF page with pypdf and cleans the text (bullet glyphs, words hyphenated across lines, sentences wrapped across lines).
2. **Chunk** (`courseqa/chunker.py`): splits each page into chunks of up to 120 words on sentence boundaries, with one sentence of overlap. Chunks never cross a page, so every chunk has exactly one page to cite. Lines repeated on most pages of a deck (course name, footer) are dropped, and each chunk is prefixed with its slide title so short chunks keep their context.
3. **Index** (`courseqa/retrieval.py`, `courseqa/embedders.py`):
   - BM25, written out in about 30 lines, for exact terms like "lasso" or "RoPE".
   - Dense vectors in a FAISS inner-product index for paraphrases. The default embedder is `all-MiniLM-L6-v2`; an offline TF-IDF + truncated SVD (LSA) embedder needs no download and is used in tests and CI.
   - Hybrid search merges the two rankings with Reciprocal Rank Fusion, `score = sum 1/(60 + rank)`, which needs no score normalisation.
4. **Answer** (`courseqa/generators.py`): the top 5 chunks are numbered `[1]..[5]` with file and page. The generator must cite them; `parse_citations` maps `[n]` back to file and page and drops citations that point nowhere. If the sources don't cover the question, it answers "I couldn't find this in the course materials."
   - `extractive` (default): picks the sentences that best cover the question's terms. No model, can't hallucinate, but only quotes.
   - `hf`: a local open model with Hugging Face transformers (default `Qwen/Qwen2.5-1.5B-Instruct`, fits a free T4).
   - `ollama`: any model served by [Ollama](https://ollama.com) on your machine, such as `llama3.2`.

A longer, step-by-step explanation is in [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

## Quick start

### Run locally (CPU, no downloads)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q                                   # 32 tests

python -m courseqa ingest data/sample_lectures --index index --embedder lsa
python -m courseqa ask "What does stratified k-fold do?" --index index --show-sources

COURSEQA_EMBEDDER=lsa python app.py                   # open http://localhost:5000
```

### With neural embeddings and a local LLM

```bash
pip install -r requirements-ml.txt                    # sentence-transformers, transformers
python -m courseqa ingest data/sample_lectures --index index          # MiniLM is the default
python -m courseqa ask "Why do transformers need positional encodings?" --index index --generator hf
```

Or [open the notebook in Colab](https://colab.research.google.com/github/Diya-sri/course-qa-assistant/blob/main/notebooks/colab_demo.ipynb) with a T4 GPU, which installs everything, runs the tests and both evaluations, and asks questions with the LLM.

With Ollama installed: `ollama pull llama3.2`, then add `--generator ollama` (or `COURSEQA_GENERATOR=ollama python app.py`).

### Live demo on Render (free)

`render.yaml` deploys the web app to a free Render instance with the offline embedder and the
extractive answerer, so it needs no model download and fits in 512 MB (it used about 150 MB in testing).
Visitors to the public demo can upload their own lecture PDFs (PDFs only, 10 MB per upload, 100 pages and
3 files per visitor). Each browser only sees its own uploads, they are deleted after 2 hours or when the
instance restarts, and the sample lectures are always there. This is `COURSEQA_UPLOAD_SCOPE=visitor`;
on your own machine the default `shared` mode simply adds uploads to one index.

The live demo for this repo is at https://course-qa-assistant.onrender.com. To deploy your own copy:

1. Push this repo to GitHub.
2. On [render.com](https://render.com), choose **New > Blueprint** and pick this repo.
3. Click **Apply**. The live link appears on the service page when the build finishes.

Free instances sleep after about 15 minutes without visits, so the first page load after a pause takes up to a minute.

### Docker

```bash
docker build -t course-qa .
docker run -p 5000:5000 course-qa
```

### Your own lecture PDFs

Put them in `data/my_lectures/` and run `python -m courseqa ingest data/my_lectures --index index`,
or upload them in the web app (saved to `data/uploads/`). Both folders are git-ignored, so course
materials you don't own never get pushed. Scanned PDFs without a text layer are not supported (no OCR).

## Evaluation

`eval/questions.jsonl` has 56 hand-written questions about the sample lectures: 50 answerable, each
labelled with the page(s) that answer it and key terms a correct answer should contain, and 6 that the
lectures can't answer (to test that the system says so instead of guessing). Four answerable
questions are deliberate paraphrases with few words in common with the slides.

```bash
python eval/run_eval.py --embedder lsa                      # offline
python eval/run_eval.py --embedder minilm                   # neural embeddings
python eval/run_eval.py --embedder minilm --generator hf    # LLM answers
```

Results with the offline embedder and the extractive answerer (`results/eval_lsa_extractive.md`):

| Retriever | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.82 | 0.98 | 1.00 | 0.90 |
| Dense (TF-IDF+SVD) | 0.84 | 1.00 | 1.00 | 0.92 |
| Hybrid (RRF) | 0.84 | 1.00 | 1.00 | 0.91 |

| Extractive answers (hybrid retrieval) | Value |
|---|---|
| Answer contains an expected key term | 0.84 |
| Answer cites a correct page | 0.88 |
| Abstains on the 6 unanswerable questions | 0.83 |
| Wrongly abstains on answerable questions | 0.04 |

MiniLM and LLM results: run the Colab notebook; results are written to `results/`.

What the numbers say, honestly:
- The sample corpus is small (34 pages), so retrieval is close to saturated at k = 5. The gap shows at hit@1, and it would grow with a full semester of slides.
- The extractive baseline fails on paraphrased questions ("my loss keeps blowing up") because it needs word overlap; that is the case the LLM generator is for.
- The same questions were used while building the system, so treat these as development numbers rather than a held-out test.

## Project layout

```
courseqa/
  pdf_loader.py     PDF -> cleaned text per page
  chunker.py        pages -> overlapping, page-bounded chunks
  embedders.py      MiniLM (sentence-transformers) and offline TF-IDF+SVD
  retrieval.py      BM25, FAISS dense index, RRF hybrid, save/load
  generators.py     prompt, citation parsing, extractive / HF / Ollama backends
  pipeline.py       build_index() and CourseQA.ask()
  __main__.py       CLI: ingest, ask
app.py              Flask app: ask, see cited sources, open the cited PDF page, upload PDFs
render.yaml         free live deployment on Render
templates/, static/ web page
eval/               questions.jsonl and run_eval.py
tests/              pytest suite (32 tests)
notebooks/          Colab notebook for the GPU run
data/sample_lectures/  four sample lecture PDFs (original content, see scripts/make_sample_lectures.py)
```

## Design choices

- **Page-bounded chunks** so every citation points to one page you can open (`/pdf/<file>#page=N` in the web app).
- **Hybrid retrieval** because lecture questions mix exact jargon (BM25's strength) with paraphrases (embeddings' strength); RRF combines them without tuning score scales.
- **Exact FAISS search** (`IndexFlatIP`): for thousands of chunks it takes milliseconds. For millions, swap in `IndexHNSWFlat`.
- **Pluggable generator** with one method, `generate(question, hits) -> str`, so a new backend (an API model, a bigger local model) is one small class.
- **Abstention**: the prompt tells the LLM to say when the sources don't contain the answer, and the extractive answerer refuses when too little of the question is covered.

## Limitations and next steps

- No OCR for scanned slides; figures and equations rendered as images are not read.
- The extractive answerer only quotes; it can't combine facts from two slides into one explanation.
- Possible next steps: a cross-encoder re-ranker on the top 20 chunks, conversation memory for follow-up questions, and storing vectors in MongoDB Atlas Vector Search or a similar database instead of a local file.

## License

MIT. The sample lectures in `data/sample_lectures/` were written for this project.
