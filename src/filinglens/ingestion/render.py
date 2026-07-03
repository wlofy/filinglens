"""Render PDF pages to images and extract per-page text via PyMuPDF.

Results are cached under pages_dir/{doc_id}/: a pages.jsonl with text +
metadata, and page_NNNN.png images when rendering is requested. Text-only
ingestion (render_images=False) is much faster and is all the mock backend
and the text-RAG baseline need; the ColPali backend needs images.
"""
from __future__ import annotations

import json
from pathlib import Path

import fitz  # PyMuPDF

from ..retrieval.base import Page


def render_pdf(
    pdf_path: Path,
    pages_dir: Path,
    doc_id: str | None = None,
    dpi: int = 120,
    render_images: bool = True,
) -> list[Page]:
    doc_id = doc_id or pdf_path.stem
    out_dir = pages_dir / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)

    pages: list[Page] = []
    with fitz.open(pdf_path) as doc:
        for i, fpage in enumerate(doc):
            image_path = None
            if render_images:
                image_path = str(out_dir / f"page_{i:04d}.png")
                pix = fpage.get_pixmap(dpi=dpi)
                pix.save(image_path)
            pages.append(
                Page(doc_id=doc_id, page_num=i, text=fpage.get_text(), image_path=image_path)
            )

    with (out_dir / "pages.jsonl").open("w", encoding="utf-8") as f:
        for page in pages:
            f.write(json.dumps(page.to_dict()) + "\n")
    return pages


def load_pages(pages_dir: Path, doc_id: str) -> list[Page] | None:
    """Load cached pages for a doc, or None if not ingested yet."""
    path = pages_dir / doc_id / "pages.jsonl"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return [Page.from_dict(json.loads(line)) for line in f if line.strip()]


def load_or_render(
    pdf_path: Path,
    pages_dir: Path,
    doc_id: str | None = None,
    render_images: bool = False,
) -> list[Page]:
    doc_id = doc_id or pdf_path.stem
    cached = load_pages(pages_dir, doc_id)
    if cached is not None:
        # Cache hit is only valid if it satisfies the image requirement.
        if not render_images or all(p.image_path and Path(p.image_path).exists() for p in cached):
            return cached
    return render_pdf(pdf_path, pages_dir, doc_id=doc_id, render_images=render_images)
