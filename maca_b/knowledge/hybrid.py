"""Hybrid retrieval (Reciprocal Rank Fusion) dan reranker cross-encoder.

Semua retriever memakai antarmuka yang sama: search(query, k) -> list[(chunk_id, score)].
Konfigurasi dikunci SEBELUM evaluasi (tanpa tuning): RRF k=60 (nilai baku dari literatur), kedalaman 50,
reranker memeriksa 30 kandidat teratas dari rrf3.
"""
from __future__ import annotations

from typing import Callable, Protocol, Sequence

from .schemas import Chunk


class Searcher(Protocol):
    def search(self, query: str, k: int) -> list[tuple[str, float]]: ...


class RRFRetriever:
    """score(d) = sum_r 1 / (k_rrf + rank_r(d)); rank mulai dari 1. Seri diputus oleh urutan anggota lalu chunk_id."""

    def __init__(self, name: str, members: Sequence[Searcher], k_rrf: int = 60, depth: int = 50):
        if not members:
            raise ValueError("RRFRetriever butuh minimal satu anggota")
        self.name, self.members, self.k_rrf, self.depth = name, list(members), k_rrf, depth

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        score: dict[str, float] = {}
        first_seen: dict[str, tuple[int, int]] = {}
        for mi, m in enumerate(self.members):
            for rank, (cid, _) in enumerate(m.search(query, self.depth), start=1):
                score[cid] = score.get(cid, 0.0) + 1.0 / (self.k_rrf + rank)
                first_seen.setdefault(cid, (mi, rank))
        order = sorted(score, key=lambda c: (-score[c], first_seen[c], c))
        return [(c, score[c]) for c in order[:k]]


Scorer = Callable[[str, list[str]], list[float]]


class CrossEncoderScorer:
    """Skor relevansi (query, passage) dengan cross-encoder multibahasa. Model diunduh saat pertama dipakai."""

    def __init__(self, model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", batch_size: int = 16):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)
        self.batch_size = batch_size

    def __call__(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(x) for x in self.model.predict([(query, p) for p in passages], batch_size=self.batch_size)]


class RerankRetriever:
    def __init__(self, name: str, base: Searcher, chunks: Sequence[Chunk], scorer: Scorer, depth: int = 30):
        self.name, self.base, self.scorer, self.depth = name, base, scorer, depth
        self.by_id = {c.chunk_id: c for c in chunks}

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        cand = self.base.search(query, max(self.depth, k))
        ids = [cid for cid, _ in cand]
        scores = self.scorer(query, [self.by_id[c].text for c in ids])
        if len(scores) != len(ids):
            raise ValueError("scorer mengembalikan jumlah skor yang tidak sama dengan jumlah kandidat")
        order = sorted(range(len(ids)), key=lambda i: (-scores[i], i))   # seri: pertahankan urutan basis
        return [(ids[i], float(scores[i])) for i in order[:k]]


def build_extended(pack: str, with_rerank: bool = True) -> dict:
    """Retriever dasar dari build_all ditambah varian hybrid (dikunci, tanpa tuning)."""
    from .retrievers import build_all, load_chunks
    base = build_all(pack)
    out = dict(base)
    out["rrf2"] = RRFRetriever("rrf2", [base["bm25"], base["minilm"]])
    out["rrf3"] = RRFRetriever("rrf3", [base["bm25"], base["minilm"], base["e5"]])
    if with_rerank:
        chunks, _ = load_chunks(pack)
        out["rerank"] = RerankRetriever("rerank", out["rrf3"], chunks, CrossEncoderScorer())
    return out