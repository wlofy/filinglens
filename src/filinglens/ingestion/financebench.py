"""FinanceBench open-source subset: gold QA over real SEC filing PDFs.

150 questions with evidence text + page numbers, and the 368 source PDFs,
straight from the patronus-ai/financebench GitHub repo. This gives us a
retrieval eval (recall@k against gold evidence pages) with zero labeling
work and no LLM in the loop.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import httpx

JSONL_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main/data/financebench_open_source.jsonl"
PDF_URL_TEMPLATE = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/{doc_name}.pdf"


@dataclass
class Evidence:
    doc_name: str
    evidence_text: str
    evidence_page_num: int
    evidence_text_full_page: str


@dataclass
class FinanceBenchRecord:
    financebench_id: str
    company: str
    doc_name: str
    question: str
    answer: str
    question_type: str
    evidence: list[Evidence]

    @classmethod
    def from_json(cls, d: dict) -> "FinanceBenchRecord":
        return cls(
            financebench_id=d["financebench_id"],
            company=d["company"],
            doc_name=d["doc_name"],
            question=d["question"],
            answer=d["answer"],
            question_type=d["question_type"],
            evidence=[
                Evidence(
                    doc_name=e["doc_name"],
                    evidence_text=e["evidence_text"],
                    evidence_page_num=e["evidence_page_num"],
                    evidence_text_full_page=e.get("evidence_text_full_page", ""),
                )
                for e in d["evidence"]
            ],
        )


def fetch_questions(financebench_dir: Path, force: bool = False) -> list[FinanceBenchRecord]:
    """Download (or reuse cached) open-source QA set."""
    financebench_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = financebench_dir / "financebench_open_source.jsonl"
    if force or not jsonl_path.exists():
        resp = httpx.get(JSONL_URL, follow_redirects=True, timeout=60)
        resp.raise_for_status()
        jsonl_path.write_bytes(resp.content)
    records = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(FinanceBenchRecord.from_json(json.loads(line)))
    return records


def fetch_pdfs(
    records: list[FinanceBenchRecord],
    pdf_dir: Path,
    limit_docs: int | None = None,
) -> list[str]:
    """Download the distinct filing PDFs referenced by `records`.

    Returns doc_names actually available locally after the call. With
    limit_docs=N, downloads the N docs covering the most questions first
    so a small corpus still yields a decent number of evaluable questions.
    """
    pdf_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    for r in records:
        counts[r.doc_name] = counts.get(r.doc_name, 0) + 1
    doc_names = sorted(counts, key=counts.get, reverse=True)
    if limit_docs is not None:
        doc_names = doc_names[:limit_docs]

    available: list[str] = []
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for doc_name in doc_names:
            dest = pdf_dir / f"{doc_name}.pdf"
            if dest.exists() and dest.stat().st_size > 0:
                available.append(doc_name)
                continue
            resp = client.get(PDF_URL_TEMPLATE.format(doc_name=doc_name))
            if resp.status_code != 200:
                print(f"  ! skipping {doc_name}: HTTP {resp.status_code}")
                continue
            dest.write_bytes(resp.content)
            available.append(doc_name)
            print(f"  downloaded {doc_name}.pdf ({len(resp.content) / 1e6:.1f} MB)")
    return available
