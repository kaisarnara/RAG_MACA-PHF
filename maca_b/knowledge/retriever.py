from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ..settings import DEFAULT_PACK, INDEX_DIR
from .embedding import Embedder
from .schemas import Chunk, RetrievedChunk


class Retriever:
    def __init__(self, pack: str, index_dir: Path = INDEX_DIR, embedder: Embedder | None = None):
        import faiss

        d = index_dir / pack
        if not (d / "index.faiss").exists():
            raise FileNotFoundError(
                f"Indeks untuk pack '{pack}' belum ada. Jalankan: python -m maca_b.knowledge.index --pack {pack}"
            )
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(d / "index.faiss"))
        self.chunks = [
            Chunk.model_validate_json(line)
            for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if self.index.ntotal != len(self.chunks):
            raise ValueError("Jumlah vektor di FAISS tidak sama dengan jumlah chunk; bangun ulang indeks.")
        self.embedder = embedder or Embedder(self.meta["embedding_model"])
        if self.embedder.model_name != self.meta["embedding_model"]:
            raise ValueError("Model embedding query berbeda dari model saat indeks dibangun.")

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        k = max(1, min(k, len(self.chunks)))
        q = self.embedder.encode_queries([query])
        scores, ids = self.index.search(q, k)
        return [
            RetrievedChunk(rank=r, score=float(s), chunk=self.chunks[i])
            for r, (s, i) in enumerate(zip(scores[0], ids[0]), start=1)
            if i != -1
        ]


@lru_cache(maxsize=4)
def _get_retriever(pack: str) -> Retriever:
    return Retriever(pack)


def retrieve(query: str, k: int = 5, pack: str = DEFAULT_PACK) -> list[RetrievedChunk]:
    """Fungsi publik B-M1. Retriever di-cache per pack agar model tidak dimuat ulang."""
    return _get_retriever(pack).retrieve(query, k)