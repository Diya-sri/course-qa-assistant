"""Step 4: write an answer from the retrieved chunks, with numbered citations.

Every backend gets the same numbered sources:
    [1] lecture03_transformers.pdf, page 3: Scaled dot-product attention: ...
and must cite them as [1], [2], ... in its answer. `parse_citations` then maps
those numbers back to file and page, and drops numbers that point nowhere.

Backends:
* extractive (default, no model needed): picks the sentences from the retrieved
  chunks that best match the question and cites where each came from. It can
  never hallucinate, but it can only quote, not explain.
* hf: a small open instruction-tuned model run locally with Hugging Face
  transformers (default Qwen/Qwen2.5-1.5B-Instruct; fits a free Colab T4).
* ollama: any model served by a local Ollama install (for example llama3.2).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .chunker import split_sentences
from .retrieval import Hit, tokenize

NOT_FOUND = "I couldn't find this in the course materials."

SYSTEM_PROMPT = (
    "You are a teaching assistant answering questions about course lecture notes. "
    "Answer ONLY with information from the numbered sources. "
    "After every sentence, cite the source numbers it came from, like [1] or [2][3]. "
    f"If the sources do not contain the answer, reply exactly: {NOT_FOUND} "
    "Keep the answer under 120 words."
)


@dataclass
class Citation:
    n: int
    source: str
    page: int
    snippet: str


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation]
    hits: list[Hit] = field(default_factory=list)
    backend: str = ""

    @property
    def abstained(self) -> bool:
        return self.text.strip().startswith(NOT_FOUND[:25])

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.text,
            "abstained": self.abstained,
            "backend": self.backend,
            "citations": [c.__dict__ for c in self.citations],
            "sources": [
                {"n": h.rank, "source": h.chunk.source, "page": h.chunk.page,
                 "score": round(h.score, 4), "text": h.chunk.text}
                for h in self.hits
            ],
        }


def format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.rank}] {h.chunk.source}, page {h.chunk.page}:\n{h.chunk.text}" for h in hits)


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    user = f"Sources:\n{format_sources(hits)}\n\nQuestion: {question}\nAnswer with citations:"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_CITE = re.compile(r"\[(\d+)\]")


def parse_citations(text: str, hits: list[Hit]) -> list[Citation]:
    """Map [n] markers in the answer to the retrieved chunks. Numbers that do
    not match a retrieved chunk (a hallucinated citation) are ignored."""
    by_rank = {h.rank: h for h in hits}
    seen, out = set(), []
    for m in _CITE.finditer(text):
        n = int(m.group(1))
        if n in by_rank and n not in seen:
            seen.add(n)
            c = by_rank[n].chunk
            out.append(Citation(n=n, source=c.source, page=c.page, snippet=c.text[:240]))
    return out


class ExtractiveGenerator:
    """Answer by quoting the best-matching sentences, no language model needed.

    A sentence's score is the idf-weighted share of the question's content words
    it contains, plus a small bonus for coming from a higher-ranked chunk.
    If too little of the question is covered, it abstains instead of guessing.
    """

    name = "extractive"

    def __init__(self, max_sentences: int = 2, min_coverage: float = 0.35, idf: dict[str, float] | None = None):
        self.max_sentences = max_sentences
        self.min_coverage = min_coverage
        self.idf = idf or {}

    def generate(self, question: str, hits: list[Hit]) -> str:
        q_terms = set(tokenize(question))
        if not hits or not q_terms:
            return NOT_FOUND
        weight = {t: self.idf.get(t, 1.0) for t in q_terms}
        total = sum(weight.values())

        candidates = []
        for h in hits:
            body = h.chunk.text
            if h.chunk.title and body.startswith(h.chunk.title + ": "):
                body = body[len(h.chunk.title) + 2:]
            for sent in split_sentences(body):
                s_terms = set(tokenize(sent))
                coverage = sum(weight[t] for t in q_terms & s_terms) / total
                # Also count the slide title, so "What does lasso do?" can match a
                # sentence on the lasso slide that never repeats the word.
                title_terms = set(tokenize(h.chunk.title))
                context = sum(weight[t] for t in (q_terms & title_terms) - s_terms) / total
                score = coverage + 0.5 * context + 0.05 / h.rank - 0.002 * max(0, len(sent.split()) - 35)
                candidates.append((score, coverage + context, h.rank, sent))

        candidates.sort(key=lambda x: -x[0])
        if not candidates or candidates[0][1] < self.min_coverage:
            return NOT_FOUND
        best = candidates[0][0]
        picked, used = [], set()
        for score, _, rank, sent in candidates:
            if sent in used or score < 0.6 * best:
                continue
            picked.append(f"{sent} [{rank}]")
            used.add(sent)
            if len(picked) == self.max_sentences:
                break
        return " ".join(picked)


class HFGenerator:
    """Run an open instruction-tuned model locally with transformers."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens: int = 220):
        self.model_name = model_name
        self.name = f"hf:{model_name}"
        self.max_new_tokens = max_new_tokens
        self._pipe = None

    @property
    def pipe(self):
        if self._pipe is None:
            try:
                from transformers import pipeline
            except ImportError as e:  # pragma: no cover
                raise ImportError("Install the LLM extras: pip install -r requirements-ml.txt") from e
            import torch

            if torch.cuda.is_available():
                # Older GPUs such as the T4 have no fast bfloat16, so use float16 there.
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32
            self._pipe = pipeline("text-generation", model=self.model_name, torch_dtype=dtype, device_map="auto")
        return self._pipe

    def generate(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return NOT_FOUND
        out = self.pipe(build_messages(question, hits), max_new_tokens=self.max_new_tokens,
                        do_sample=False, return_full_text=False)
        text = out[0]["generated_text"]
        if isinstance(text, list):  # some transformers versions return the whole chat
            text = text[-1]["content"]
        return text.strip()


class OllamaGenerator:
    """Call a model served by Ollama (https://ollama.com) on this machine."""

    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434", timeout: int = 120):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.name = f"ollama:{model}"

    def generate(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return NOT_FOUND
        import requests

        try:
            resp = requests.post(f"{self.host}/api/chat", timeout=self.timeout, json={
                "model": self.model, "messages": build_messages(question, hits),
                "stream": False, "options": {"temperature": 0},
            })
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(f"Ollama is not running at {self.host}. Start it with `ollama serve` "
                               f"and pull the model with `ollama pull {self.model}`.") from e
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


def make_generator(name: str, idf: dict[str, float] | None = None, model: str | None = None):
    if name == "extractive":
        return ExtractiveGenerator(idf=idf)
    if name == "hf":
        return HFGenerator(model) if model else HFGenerator()
    if name == "ollama":
        return OllamaGenerator(model) if model else OllamaGenerator()
    raise ValueError(f"unknown generator {name!r}; use extractive, hf or ollama")


def idf_from_bm25(bm25) -> dict[str, float]:
    return dict(bm25.idf) if hasattr(bm25, "idf") else {}


__all__ = ["Answer", "Citation", "ExtractiveGenerator", "HFGenerator", "OllamaGenerator",
           "NOT_FOUND", "build_messages", "parse_citations", "make_generator"]
