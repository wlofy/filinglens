# Ablation 1 — visual late-interaction vs text-RAG (page recall on FinanceBench)

- run: 2026-07-03T14:35:32+00:00  |  corpus: 3 docs, 571 pages  |  questions: 21  |  elapsed: 2.7s
- gold-page resolution: {'index': 19, 'scan': 2}

| pipeline | n | recall@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| visual/mock-late-interaction | 21 | 0.095 | 0.095 | 0.095 | 0.095 |
| text-rag/mock-bow | 21 | 0.000 | 0.048 | 0.048 | 0.016 |

> WARNING: Numbers from the 'mock' backend measure pipeline mechanics with hashed-token embeddings, NOT visual retrieval quality. Run with --backend colpali for reportable results.
