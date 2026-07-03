# FilingLens

Visual-first intelligence agent for SEC filings. Ask questions over 10-Ks/10-Qs and get
answers grounded in the **actual page image** — tables, statements, footnotes — with
page-level citations. Built around one measurable claim:

> ColPali-style visual document retrieval beats OCR/text-RAG on table- and chart-heavy
> financial questions — measured on [FinanceBench](https://github.com/patronus-ai/financebench)
> with an auditable eval harness.

## Why

The standard RAG stack (extract text → chunk → embed) quietly fails on exactly the parts
of a filing that matter: multi-column tables lose their headers, financial statements get
sliced mid-row, chart values vanish entirely. FilingLens retrieves over **rendered page
images** using late-interaction (MaxSim) multi-vector embeddings, so layout is part of the
representation — no OCR anywhere in the pipeline.

## Status

- [x] **Phase 1a (this repo state):** ingestion (FinanceBench + EDGAR), late-interaction
  retrieval pipeline, text-RAG baseline, eval harness (recall@k / MRR against gold
  evidence pages), offline mock backend, tests.
- [ ] **Phase 1b:** run ablation #1 with the real ColPali backend (GPU) → first reportable numbers.
- [ ] **Phase 2:** multi-agent loop — planner/router, VLM analyst (answers from page images),
  numeric verifier (recomputes figures with a Python tool), grounding critic. Answer-level
  evals: faithfulness judge + `numeric_match`. Ablations #2 (single vs multi-agent) and
  #3 (verifier on/off → hallucination-rate delta).
- [ ] **Phase 3:** LLMOps — Langfuse tracing, eval-as-CI regression gate, semantic cache +
  model routing, two-stage retrieval (single-vector recall → MaxSim rerank, Qdrant
  multi-vector) for corpus scale. Demo UI + write-up.

## Quickstart

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
pytest                                    # offline; includes an end-to-end smoke test

filinglens fetch-data --limit-docs 5      # FinanceBench questions + filing PDFs
filinglens eval --backend mock --limit 25 # ablation #1 plumbing, offline
filinglens ask "What was 3M's capex in 2018?"
```

Real visual retrieval (GPU strongly recommended; ~5GB model download):

```powershell
pip install -e .[colpali]
filinglens eval --backend colpali
```

**Honesty note:** the `mock` backend embeds hashed text tokens through the exact
multi-vector MaxSim path ColPali uses. It exists so the whole pipeline runs and is testable
offline. Its numbers measure *pipeline mechanics*, not visual retrieval quality — eval
reports are tagged with the backend name and carry a caveat for this reason.

## Architecture

```
                       ┌───────────────────────────────────────────┐
  SEC EDGAR ──┐        │  ingestion/   render pages → PNG + text   │
              ├──────► │  retrieval/   ColPali (or mock) → MaxSim  │──► grounded answer
 FinanceBench ┘        │  baseline/    chunk → embed → cosine      │    + page citations
   (gold QA)           │  evals/       recall@k, MRR, numeric match│
                       └───────────────────────────────────────────┘
```

- `src/filinglens/retrieval/` — `Page`, `PageEmbedder` protocol, MaxSim scoring, brute-force
  multi-vector store (the store is the swap point for Qdrant later), ColPali adapter, mock.
- `src/filinglens/baseline/` — the pipeline visual retrieval has to beat. Page-boundary-aware
  chunking; results aggregate to page level so recall@k is directly comparable.
- `src/filinglens/evals/` — metrics + ablation runner. Gold evidence pages are *verified
  against actual page text* (FinanceBench page-index conventions vary); resolution method
  counts are included in every report so the calibration is auditable.
- `src/filinglens/ingestion/` — FinanceBench fetcher (150 gold questions, 368 filing PDFs),
  minimal EDGAR client (ticker → filings), PyMuPDF page renderer with text-only fast path.

## Eval design

Retrieval eval needs **no LLM**: FinanceBench ships evidence text + page numbers, so
recall@k and MRR against gold pages are computed directly. Answer-level metrics
(`numeric_match`) parse financial formatting — `$1,234.5 million`, accounting negatives
`(4.5)`, percents — and forgive unit-scale differences (`$1,577 million` ≡ `$1.577 billion`)
while catching genuinely wrong figures. Faithfulness judging enters in Phase 2.
