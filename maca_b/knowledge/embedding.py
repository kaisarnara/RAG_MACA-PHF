from __future__ import annotations

import numpy as np


class Embedder:
    """Pembungkus Sentence Transformers. Vektor dinormalisasi -> inner product = cosine."""

    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_embedding_dimension()
        
    def _prefix(self, kind: str) -> str:
        # Keluarga model e5 membutuhkan prefix; MiniLM tidak.
        if "e5" in self.model_name.lower():
            return "query: " if kind == "query" else "passage: "
        return ""

    def _encode(self, texts: list[str], kind: str) -> np.ndarray:
        p = self._prefix(kind)
        vecs = self.model.encode(
            [p + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 64,
        )
        return np.ascontiguousarray(vecs, dtype="float32")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "passage")

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "query")