# Evaluation results (lsa embedder)

50 answerable + 6 unanswerable questions, 34 chunks from 4 PDFs, k = 5.

## Retrieval

| Retriever | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| bm25 | 0.82 | 0.98 | 1.00 | 0.90 |
| dense | 0.84 | 1.00 | 1.00 | 0.92 |
| hybrid | 0.84 | 1.00 | 1.00 | 0.91 |

## Answers (extractive generator, hybrid retrieval)

| Metric | Value |
|---|---|
| Answer contains an expected key term | 0.84 |
| Answer cites a correct page | 0.88 |
| Abstains on unanswerable questions | 0.83 |
| Wrongly abstains on answerable questions | 0.04 |
| Median time per question (s) | 0.001 |
