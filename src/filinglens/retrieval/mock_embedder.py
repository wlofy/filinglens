"""Deterministic offline embedder for developing the retrieval pipeline.

Mechanics-faithful, quality-placeholder: this exercises the exact
multi-vector MaxSim path that ColPali uses, but embeds *hashed text tokens*
instead of vision patches. Every token maps to a fixed random unit vector
(seeded by md5, so identical across processes/machines), which makes MaxSim
behave like weighted lexical overlap.

Use it to develop and test the pipeline without a GPU. Do NOT present
retrieval numbers from this backend as visual-retrieval results — swap in
`ColPaliEmbedder` (extras: `pip install -e .[colpali]`) for real ablations.
Eval reports always carry the backend name for this reason.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

from .base import Page

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*|[$%]")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class MockLateInteractionEmbedder:
    name = "mock-late-interaction"

    def __init__(self, dim: int = 64, max_page_tokens: int = 2048, max_query_tokens: int = 64):
        self.dim = dim
        self.max_page_tokens = max_page_tokens
        self.max_query_tokens = max_query_tokens
        self._cache: dict[str, np.ndarray] = {}

    def _token_vec(self, token: str) -> np.ndarray:
        vec = self._cache.get(token)
        if vec is None:
            seed = int.from_bytes(hashlib.md5(token.encode("utf-8")).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            vec = rng.standard_normal(self.dim).astype(np.float32)
            vec /= np.linalg.norm(vec)
            self._cache[token] = vec
        return vec

    def _embed_tokens(self, tokens: list[str]) -> np.ndarray:
        if not tokens:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._token_vec(t) for t in tokens])

    def embed_pages(self, pages: list[Page]) -> list[np.ndarray]:
        mats = []
        for page in pages:
            # Dedupe page-side tokens: MaxSim takes a max over page vectors,
            # so duplicates never change the score — dropping them just
            # shrinks the index.
            tokens = list(dict.fromkeys(tokenize(page.text)))[: self.max_page_tokens]
            mats.append(self._embed_tokens(tokens))
        return mats

    def embed_query(self, query: str) -> np.ndarray:
        # Query-side duplicates are kept: ColBERT-style scoring sums over all
        # query tokens, so repeats legitimately up-weight a term.
        tokens = tokenize(query)[: self.max_query_tokens]
        return self._embed_tokens(tokens)
