"""Core types for late-interaction (multi-vector) page retrieval.

A page is embedded as a *matrix* of L2-normalized vectors (ColBERT/ColPali
style): vision patches for a real visual model, hashed text tokens for the
offline mock. Query-page relevance is MaxSim: for each query vector take the
max dot product over page vectors, then sum.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass
class Page:
    doc_id: str
    page_num: int  # 0-indexed physical PDF page
    text: str
    image_path: str | None = None  # set only when images were rendered

    @property
    def key(self) -> tuple[str, int]:
        return (self.doc_id, self.page_num)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Page":
        return cls(**d)


class PageEmbedder(Protocol):
    """Embeds pages and queries into multi-vector representations."""

    name: str
    dim: int

    def embed_pages(self, pages: list[Page]) -> list[np.ndarray]:
        """One (n_vectors, dim) float32 matrix per page, rows L2-normalized."""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """(n_query_vectors, dim) float32 matrix, rows L2-normalized."""
        ...


def maxsim(query_mat: np.ndarray, page_mat: np.ndarray) -> float:
    """Late-interaction score: sum over query vectors of max cosine sim."""
    if query_mat.size == 0 or page_mat.size == 0:
        return 0.0
    return float((query_mat @ page_mat.T).max(axis=1).sum())
