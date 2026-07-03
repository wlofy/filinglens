"""Text-RAG baseline: extract -> chunk -> single-vector embed -> cosine search.

This is the pipeline visual retrieval has to beat. Search results are
aggregated to page level (max chunk score per page) so recall@k is directly
comparable with the visual pipeline's page ranking.

Embedders: HashedBowEmbedder is the offline mock (mean of hashed token
vectors — same caveat as the retrieval mock: pipeline mechanics, not real
quality). SentenceTransformerEmbedder (extras: .[st]) is the real baseline,
e.g. BAAI/bge-small-en-v1.5.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..retrieval.base import Page
from ..retrieval.mock_embedder import MockLateInteractionEmbedder, tokenize


@dataclass
class Chunk:
    doc_id: str
    page_num: int
    text: str

    @property
    def page_key(self) -> tuple[str, int]:
        return (self.doc_id, self.page_num)


def chunk_pages(pages: list[Page], chunk_chars: int = 1200, overlap: int = 200) -> list[Chunk]:
    """Fixed-size character chunks that never cross page boundaries.

    Keeping chunks page-local preserves the page provenance needed for the
    eval — and conveniently reproduces the classic failure mode we want to
    measure: tables sliced mid-row lose their header context.
    """
    if overlap >= chunk_chars:
        raise ValueError("overlap must be smaller than chunk_chars")
    chunks: list[Chunk] = []
    step = chunk_chars - overlap
    for page in pages:
        text = page.text.strip()
        if not text:
            continue
        for start in range(0, len(text), step):
            piece = text[start : start + chunk_chars]
            if piece.strip():
                chunks.append(Chunk(doc_id=page.doc_id, page_num=page.page_num, text=piece))
            if start + chunk_chars >= len(text):
                break
    return chunks


class HashedBowEmbedder:
    """Mean-of-hashed-token-vectors sentence embedding. Offline mock."""

    name = "mock-bow"

    def __init__(self, dim: int = 64):
        self.dim = dim
        self._token_source = MockLateInteractionEmbedder(dim=dim)

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            if not tokens:
                continue
            vecs = np.stack([self._token_source._token_vec(t) for t in tokens])
            mean = vecs.mean(axis=0)
            norm = np.linalg.norm(mean)
            if norm > 0:
                out[i] = mean / norm
        return out


class SentenceTransformerEmbedder:
    """Real baseline embeddings. Requires extras: pip install -e .[st]"""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError("text embedder needs extras: pip install -e .[st]") from e
        self.name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


class TextRagIndex:
    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray | None = None

    def build(self, chunks: list[Chunk], batch_size: int = 256) -> None:
        self.chunks = chunks
        parts = [
            self.embedder.encode([c.text for c in chunks[i : i + batch_size]])
            for i in range(0, len(chunks), batch_size)
        ]
        self.matrix = np.vstack(parts) if parts else np.zeros((0, self.embedder.dim), np.float32)

    def search_pages(self, query: str, top_k: int = 10) -> list[tuple[tuple[str, int], float]]:
        """Page-level ranking: max cosine over each page's chunks."""
        if self.matrix is None or len(self.chunks) == 0:
            return []
        qvec = self.embedder.encode([query])[0]
        scores = self.matrix @ qvec
        best: dict[tuple[str, int], float] = {}
        for chunk, score in zip(self.chunks, scores):
            key = chunk.page_key
            if score > best.get(key, -np.inf):
                best[key] = float(score)
        ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
