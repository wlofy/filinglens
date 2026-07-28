"""Real visual retrieval backend: ColQwen2 via transformers' first-party classes.

Requires the `colpali` extra: pip install -e .[colpali]
GPU strongly recommended; CPU works for tiny corpora but is painfully slow.
First run downloads ~5GB of weights from HuggingFace.

NOTE: uses transformers.ColQwen2ForRetrieval (transformers >=5.0), NOT the
separate colpali-engine package. colpali-engine pins torch<2.7, which makes it
uninstallable on current GPU images; the model is maintained in transformers
itself now. The weights repo differs accordingly: the transformers-native
classes load the `-hf` variant.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import Page

_MODEL_NAME = "vidore/colqwen2-v1.0-hf"


class ColPaliEmbedder:
    name = "colqwen2-v1.0"

    def __init__(self, model_name: str = _MODEL_NAME, device: str | None = None, batch_size: int = 4):
        try:
            import torch
            from transformers import ColQwen2ForRetrieval, ColQwen2Processor
        except ImportError as e:
            raise ImportError(
                "colpali backend needs extras: pip install -e .[colpali]"
            ) from e

        self._torch = torch
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # bf16 needs Ampere+ (sm_80). On Turing (T4) it is emulated and much slower, so use fp16.
        if self.device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        self.model = ColQwen2ForRetrieval.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self.processor = ColQwen2Processor.from_pretrained(model_name)

    def _to_numpy(self, embeddings) -> list[np.ndarray]:
        out = []
        for emb in embeddings:
            mat = emb.to(self._torch.float32).cpu().numpy()
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            out.append((mat / norms).astype(np.float32))
        return out

    def embed_pages(self, pages: list[Page]) -> list[np.ndarray]:
        from PIL import Image

        missing = [p for p in pages if not p.image_path or not Path(p.image_path).exists()]
        if missing:
            raise ValueError(
                f"{len(missing)} pages have no rendered image (first: {missing[0].key}). "
                "Re-run ingestion with images enabled — the visual backend embeds pixels, not text."
            )

        mats: list[np.ndarray] = []
        for i in range(0, len(pages), self.batch_size):
            batch = pages[i : i + self.batch_size]
            images = [Image.open(p.image_path) for p in batch]
            # flush: notebooks block-buffer stdout, so progress would otherwise appear only at the end
            print(f"\r  embedding pages {i + len(batch)}/{len(pages)}", end="", flush=True)
            inputs = self.processor.process_images(images).to(self.device)
            with self._torch.no_grad():
                embs = self.model(**inputs).embeddings
            mats.extend(self._to_numpy(embs))
        print()
        return mats

    def embed_query(self, query: str) -> np.ndarray:
        inputs = self.processor.process_queries([query]).to(self.device)
        with self._torch.no_grad():
            embs = self.model(**inputs).embeddings
        return self._to_numpy(embs)[0]
