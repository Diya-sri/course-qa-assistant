"""Evaluate retrieval and answers on a hand-labelled question set.

Each line of eval/questions.jsonl has a question, the page(s) that answer it
("refs"), a few key terms a correct answer should contain ("keywords"), and
whether the course materials can answer it at all ("answerable").

Retrieval metrics (answerable questions only), for each retriever:
  hit@k  share of questions where a correct page is among the top k chunks
  MRR    mean of 1 / rank of the first correct chunk (0 if not in the top k)

Answer metrics (for one generator):
  keyword match      answer contains at least one expected key term
  citation accuracy  answer cites at least one correct page
  abstain (unanswerable)  says "not in the course materials" when it should
  false abstain      refuses a question the materials do answer

Usage:
  python eval/run_eval.py --embedder lsa                 # offline
  python eval/run_eval.py --embedder minilm              # needs requirements-ml.txt
  python eval/run_eval.py --embedder minilm --generator hf
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from courseqa import CourseQA, build_index  # noqa: E402


def load_questions(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def is_relevant(chunk, refs) -> bool:
    return any(chunk.source == r["source"] and chunk.page == r["page"] for r in refs)


def retrieval_metrics(index, questions, mode: str, k: int = 5) -> dict:
    hits = {1: 0, 3: 0, 5: 0}
    rr = []
    misses = []
    for q in questions:
        results = index.search(q["question"], k=k, mode=mode)
        rank = next((h.rank for h in results if is_relevant(h.chunk, q["refs"])), None)
        for kk in hits:
            if rank is not None and rank <= kk:
                hits[kk] += 1
        rr.append(1.0 / rank if rank else 0.0)
        if rank is None:
            misses.append(q["id"])
    n = len(questions)
    return {"retriever": mode, "n": n, **{f"hit@{kk}": round(v / n, 3) for kk, v in hits.items()},
            "mrr": round(sum(rr) / n, 3), "misses": misses}


def answer_metrics(qa: CourseQA, questions: list[dict]) -> tuple[dict, list[dict]]:
    rows, latencies = [], []
    for q in questions:
        t0 = time.perf_counter()
        ans = qa.ask(q["question"])
        latencies.append(time.perf_counter() - t0)
        text = ans.text.lower()
        rows.append({
            "id": q["id"], "question": q["question"], "answerable": q["answerable"],
            "answer": ans.text, "abstained": ans.abstained,
            "keyword_match": any(kw.lower() in text for kw in q["keywords"]) if q["answerable"] else None,
            "cited_correct_page": any(
                c.source == r["source"] and c.page == r["page"] for c in ans.citations for r in q["refs"]
            ) if q["answerable"] else None,
            "citations": [f"{c.source} p.{c.page}" for c in ans.citations],
        })
    ans_rows = [r for r in rows if r["answerable"]]
    un_rows = [r for r in rows if not r["answerable"]]
    summary = {
        "generator": qa.generator.name if hasattr(qa.generator, "name") else str(qa.generator),
        "retriever": qa.retriever,
        "answerable_n": len(ans_rows),
        "unanswerable_n": len(un_rows),
        "keyword_match": round(sum(r["keyword_match"] for r in ans_rows) / len(ans_rows), 3),
        "citation_accuracy": round(sum(r["cited_correct_page"] for r in ans_rows) / len(ans_rows), 3),
        "false_abstain": round(sum(r["abstained"] for r in ans_rows) / len(ans_rows), 3),
        "abstain_unanswerable": round(sum(r["abstained"] for r in un_rows) / len(un_rows), 3) if un_rows else None,
        "median_latency_s": round(statistics.median(latencies), 4),
    }
    return summary, rows


def to_markdown(meta: dict, retrieval: list[dict], answers: dict) -> str:
    lines = [f"# Evaluation results ({meta['embedder']} embedder)", "",
             f"{meta['n_answerable']} answerable + {meta['n_unanswerable']} unanswerable questions, "
             f"{meta['n_chunks']} chunks from {meta['n_pdfs']} PDFs, k = {meta['k']}.", "",
             "## Retrieval", "", "| Retriever | hit@1 | hit@3 | hit@5 | MRR |", "|---|---|---|---|---|"]
    for r in retrieval:
        lines.append(f"| {r['retriever']} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | {r['hit@5']:.2f} | {r['mrr']:.2f} |")
    a = answers
    lines += ["", f"## Answers ({a['generator']} generator, {a['retriever']} retrieval)", "",
              "| Metric | Value |", "|---|---|",
              f"| Answer contains an expected key term | {a['keyword_match']:.2f} |",
              f"| Answer cites a correct page | {a['citation_accuracy']:.2f} |",
              f"| Abstains on unanswerable questions | {a['abstain_unanswerable']:.2f} |",
              f"| Wrongly abstains on answerable questions | {a['false_abstain']:.2f} |",
              f"| Median time per question (s) | {a['median_latency_s']:.3f} |", ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pdf-dir", default=str(ROOT / "data" / "sample_lectures"))
    p.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    p.add_argument("--embedder", default="minilm")
    p.add_argument("--generator", default="extractive", choices=["extractive", "hf", "ollama"])
    p.add_argument("--model", default=None)
    p.add_argument("--answer-retriever", default="hybrid", choices=["bm25", "dense", "hybrid"])
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--out", default=str(ROOT / "results"))
    args = p.parse_args()

    questions = load_questions(Path(args.questions))
    answerable = [q for q in questions if q["answerable"]]
    index = build_index(args.pdf_dir, embedder=args.embedder)

    retrieval = [retrieval_metrics(index, answerable, m, k=args.k) for m in ("bm25", "dense", "hybrid")]
    qa = CourseQA(index, generator=args.generator, retriever=args.answer_retriever, k=args.k, model=args.model)
    answers, rows = answer_metrics(qa, questions)

    meta = {"embedder": args.embedder, "k": args.k, "n_chunks": len(index.chunks),
            "n_pdfs": len({c.source for c in index.chunks}),
            "n_answerable": len(answerable), "n_unanswerable": len(questions) - len(answerable)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.embedder.replace('/', '_')}_{args.generator}"
    (out / f"eval_{tag}.json").write_text(json.dumps(
        {"meta": meta, "retrieval": retrieval, "answers": answers, "per_question": rows}, indent=2))
    md = to_markdown(meta, retrieval, answers)
    (out / f"eval_{tag}.md").write_text(md)
    print(md)
    print(f"Saved {out / f'eval_{tag}.json'} and .md")


if __name__ == "__main__":
    main()
