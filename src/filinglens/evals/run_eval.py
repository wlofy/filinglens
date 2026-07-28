"""Ablation #1 runner: visual (late-interaction) retrieval vs text-RAG.

For each FinanceBench question we rank all corpus pages with both pipelines
and score recall@k / MRR against gold evidence pages. Gold pages are resolved
by verifying the dataset's evidence_page_num against the actual page text
(FinanceBench page indexing conventions vary, so we self-calibrate: try the
stated index and its +/-1 neighbors, fall back to a full-document text scan).
The report includes resolution-method counts so calibration is auditable.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from ..baseline.text_rag import HashedBowEmbedder, TextRagIndex, chunk_pages
from ..config import Config
from ..ingestion.financebench import FinanceBenchRecord, fetch_questions
from ..ingestion.render import load_or_render
from ..retrieval.base import Page
from ..retrieval.mock_embedder import MockLateInteractionEmbedder, tokenize
from ..retrieval.store import MultiVectorStore
from .metrics import mrr, recall_at_k

_WS_RE = re.compile(r"\s+")

PageKey = tuple[str, int]


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text.lower()).strip()


def resolve_gold_pages(
    record: FinanceBenchRecord, pages_by_doc: dict[str, list[Page]]
) -> tuple[set[PageKey], str]:
    """Map evidence entries to verified (doc_id, page_num) keys.

    Returns the gold set and the resolution method actually used
    ("index", "index±1", "scan", "unverified-index", or "no-evidence").
    """
    gold: set[PageKey] = set()
    methods: list[str] = []
    for ev in record.evidence:
        pages = pages_by_doc.get(ev.doc_name)
        if not pages:
            continue
        snippet = _norm(ev.evidence_text)[:80]
        resolved: int | None = None
        method = "unresolved"

        if snippet:
            stated = ev.evidence_page_num
            for idx, tag in ((stated, "index"), (stated - 1, "index±1"), (stated + 1, "index±1")):
                if 0 <= idx < len(pages) and snippet in _norm(pages[idx].text):
                    resolved, method = idx, tag
                    break
            if resolved is None:
                # full scan: best token-overlap page for the evidence text
                ev_tokens = set(tokenize(ev.evidence_text))
                if ev_tokens:
                    best_idx, best_overlap = None, 0.0
                    for i, page in enumerate(pages):
                        page_tokens = set(tokenize(page.text))
                        if not page_tokens:
                            continue
                        overlap = len(ev_tokens & page_tokens) / len(ev_tokens)
                        if overlap > best_overlap:
                            best_idx, best_overlap = i, overlap
                    if best_idx is not None and best_overlap >= 0.6:
                        resolved, method = best_idx, "scan"

        if resolved is None and 0 <= ev.evidence_page_num < len(pages):
            # last resort: trust the stated index
            resolved, method = ev.evidence_page_num, "unverified-index"

        if resolved is not None:
            gold.add((ev.doc_name, resolved))
        methods.append(method)

    return gold, (methods[0] if methods else "no-evidence")


@dataclass
class PipelineScore:
    name: str
    recall: dict[int, list[float]] = field(default_factory=dict)
    mrr_scores: list[float] = field(default_factory=list)

    def add(self, ranked: list[PageKey], gold: set[PageKey], ks: tuple[int, ...]) -> None:
        for k in ks:
            self.recall.setdefault(k, []).append(recall_at_k(ranked, gold, k))
        self.mrr_scores.append(mrr(ranked, gold))

    def summary(self) -> dict:
        n = len(self.mrr_scores)
        return {
            "pipeline": self.name,
            "n": n,
            **{f"recall@{k}": (sum(v) / n if n else 0.0) for k, v in sorted(self.recall.items())},
            "mrr": (sum(self.mrr_scores) / n if n else 0.0),
        }


def make_visual_embedder(backend: str):
    if backend == "mock":
        return MockLateInteractionEmbedder()
    if backend == "colpali":
        from ..retrieval.colpali_embedder import ColPaliEmbedder

        return ColPaliEmbedder()
    raise ValueError(f"Unknown backend: {backend!r} (expected 'mock' or 'colpali')")


def embed_pages_cached(embedder, pages: list[Page], cfg: Config, verbose: bool = True) -> list[np.ndarray]:
    """Embed pages, caching per (backend, doc) so a crash downstream doesn't cost a re-embed.

    Page embeddings are the expensive part of a GPU run (minutes) and depend only on
    the page image and the model — so they survive any change to the eval logic.
    """
    cache_dir = cfg.index_dir / embedder.name
    cache_dir.mkdir(parents=True, exist_ok=True)
    by_doc: dict[str, list[Page]] = defaultdict(list)
    for page in pages:
        by_doc[page.doc_id].append(page)

    mats: dict[tuple[str, int], np.ndarray] = {}
    for doc_id, doc_pages in by_doc.items():
        path = cache_dir / f"{doc_id}.npz"
        if path.exists():
            with np.load(path) as z:
                cached = {int(k): z[k] for k in z.files}
            if all(p.page_num in cached for p in doc_pages):
                if verbose:
                    print(f"  embeddings cached: {doc_id} ({len(doc_pages)} pages)")
                mats.update({(doc_id, p.page_num): cached[p.page_num] for p in doc_pages})
                continue
        embedded = embedder.embed_pages(doc_pages)
        np.savez(path, **{str(p.page_num): m for p, m in zip(doc_pages, embedded)})
        mats.update({(doc_id, p.page_num): m for p, m in zip(doc_pages, embedded)})

    return [mats[p.key] for p in pages]


def run_ablation1(
    cfg: Config,
    backend: str = "mock",
    limit_questions: int | None = None,
    ks: tuple[int, ...] = (1, 5, 10),
    verbose: bool = True,
) -> dict:
    t0 = time.time()
    render_images = backend != "mock"

    records = fetch_questions(cfg.financebench_dir)
    available = {p.stem for p in cfg.pdf_dir.glob("*.pdf")}
    records = [
        r
        for r in records
        if r.doc_name in available and all(e.doc_name in available for e in r.evidence)
    ]
    if limit_questions:
        records = records[:limit_questions]
    if not records:
        raise RuntimeError(
            "No evaluable questions — download filings first: filinglens fetch-data --limit-docs 5"
        )

    doc_names = sorted({r.doc_name for r in records} | {e.doc_name for r in records for e in r.evidence})
    pages_by_doc: dict[str, list[Page]] = {}
    for doc in doc_names:
        pages_by_doc[doc] = load_or_render(
            cfg.pdf_dir / f"{doc}.pdf", cfg.pages_dir, doc_id=doc, render_images=render_images
        )
        if verbose:
            print(f"  ingested {doc}: {len(pages_by_doc[doc])} pages")
    all_pages = [p for pages in pages_by_doc.values() for p in pages]

    visual_embedder = make_visual_embedder(backend)
    store = MultiVectorStore()
    store.add_batch(all_pages, embed_pages_cached(visual_embedder, all_pages, cfg, verbose=verbose))

    text_embedder = HashedBowEmbedder()
    text_index = TextRagIndex(text_embedder)
    text_index.build(chunk_pages(all_pages))

    visual = PipelineScore(f"visual/{visual_embedder.name}")
    text = PipelineScore(f"text-rag/{text_embedder.name}")
    resolution_counts: Counter = Counter()
    top_k = max(ks)

    for i, record in enumerate(records):
        gold, method = resolve_gold_pages(record, pages_by_doc)
        resolution_counts[method] += 1
        if not gold:
            continue
        visual_ranked = [p.key for p, _ in store.search(visual_embedder.embed_query(record.question), top_k)]
        text_ranked = [key for key, _ in text_index.search_pages(record.question, top_k)]
        visual.add(visual_ranked, gold, ks)
        text.add(text_ranked, gold, ks)
        if verbose and (i + 1) % 10 == 0:
            print(f"  scored {i + 1}/{len(records)} questions")

    report = {
        "ablation": "visual late-interaction vs text-RAG (page recall on FinanceBench)",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus": {"docs": len(doc_names), "pages": len(all_pages)},
        "questions": len(records),
        "gold_resolution": dict(resolution_counts),
        "pipelines": [visual.summary(), text.summary()],
        "elapsed_s": round(time.time() - t0, 1),
        "caveat": (
            "Numbers from the 'mock' backend measure pipeline mechanics with "
            "hashed-token embeddings, NOT visual retrieval quality. Run with "
            "--backend colpali for reportable results."
            if backend == "mock"
            else None
        ),
    }

    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"ablation1_{backend}"
    (cfg.results_dir / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (cfg.results_dir / f"{stem}.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict) -> str:
    ks = sorted(
        int(key.split("@")[1]) for key in report["pipelines"][0] if key.startswith("recall@")
    )
    header = "| pipeline | n | " + " | ".join(f"recall@{k}" for k in ks) + " | MRR |"
    sep = "|" + "---|" * (len(ks) + 3)
    rows = [
        "| {} | {} | {} | {:.3f} |".format(
            p["pipeline"],
            p["n"],
            " | ".join(f"{p[f'recall@{k}']:.3f}" for k in ks),
            p["mrr"],
        )
        for p in report["pipelines"]
    ]
    lines = [
        f"# Ablation 1 — {report['ablation']}",
        "",
        f"- run: {report['timestamp']}  |  corpus: {report['corpus']['docs']} docs, "
        f"{report['corpus']['pages']} pages  |  questions: {report['questions']}  |  "
        f"elapsed: {report['elapsed_s']}s",
        f"- gold-page resolution: {report['gold_resolution']}",
        "",
        header,
        sep,
        *rows,
    ]
    if report.get("caveat"):
        lines += ["", f"> WARNING: {report['caveat']}"]
    return "\n".join(lines) + "\n"
