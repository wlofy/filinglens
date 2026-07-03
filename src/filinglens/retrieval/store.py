"""Brute-force multi-vector store with disk persistence.

Deliberately simple for week-1 scale (hundreds to low-thousands of pages):
score every page with MaxSim and sort. The `search` interface is the contract;
swapping in Qdrant multi-vector (two-stage recall -> late-interaction rerank)
is the month-3 scalability step and touches nothing outside this module.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .base import Page, maxsim


class MultiVectorStore:
    def __init__(self) -> None:
        self.pages: list[Page] = []
        self.mats: list[np.ndarray] = []

    def add_batch(self, pages: list[Page], mats: list[np.ndarray]) -> None:
        if len(pages) != len(mats):
            raise ValueError(f"pages ({len(pages)}) and mats ({len(mats)}) length mismatch")
        self.pages.extend(pages)
        self.mats.extend(mats)

    def search(self, query_mat: np.ndarray, top_k: int = 10) -> list[tuple[Page, float]]:
        scored = [(page, maxsim(query_mat, mat)) for page, mat in zip(self.pages, self.mats)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def save(self, dir_path: Path) -> None:
        dir_path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dir_path / "vectors.npz",
            **{f"m{i}": mat for i, mat in enumerate(self.mats)},
        )
        meta = [p.to_dict() for p in self.pages]
        (dir_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, dir_path: Path) -> "MultiVectorStore":
        store = cls()
        meta = json.loads((dir_path / "meta.json").read_text(encoding="utf-8"))
        store.pages = [Page.from_dict(d) for d in meta]
        with np.load(dir_path / "vectors.npz") as npz:
            store.mats = [npz[f"m{i}"] for i in range(len(store.pages))]
        return store
