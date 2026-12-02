from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter

import numpy as np

from ..settings import INDEX_DIR, ROOT
from .embedding import Embedder
from .schemas import Chunk

MINI = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
E5 = "intfloat/multilingual-e5-base"


def load_chunks(pack: str) -> tuple[list[Chunk], dict]:
    d = INDEX_DIR / pack
    chunks = [
        Chunk.model_validate_json(line)
        for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return chunks, meta


class DenseRetriever:
    def __init__(self, name: str, chunks: list[Chunk], meta: dict, model_name: str, with_section: bool):
        self.name = name
        self.ids = [c.chunk_id for c in chunks]
        self.embedder = Embedder(model_name)
        key = hashlib.sha256(f"{model_name}|{with_section}|{meta['chunks_sha']}".encode()).hexdigest()[:12]
        cache = ROOT / "data" / "emb_cache" / f"{key}.npy"
        if cache.exists():
            self.doc = np.load(cache)
        else:
            texts = [f"{c.section}. {c.text}" if (with_section and c.section) else c.text for c in chunks]
            self.doc = self.embedder.encode_passages(texts)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.doc)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        q = self.embedder.encode_queries([query])[0]
        s = self.doc @ q
        top = np.argsort(-s)[:k]
        return [(self.ids[i], float(s[i])) for i in top]


_STOP = set(
    "a an the of to in on for and or is are was were be been it this that with as at by from "
    "my i you your we our can how why what which when should do does not".split()
)


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def _tok(s: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-zA-Z]+", s.lower()) if w not in _STOP and len(w) > 1]


class BM25Retriever:
    """BM25 sederhana dengan stemming akhiran kasar. Query Indonesia tidak akan cocok (sumber Inggris);
    itu perilaku yang diharapkan dan ikut dilaporkan per bahasa."""

    def __init__(self, name: str, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.name, self.k1, self.b = name, k1, b
        self.ids = [c.chunk_id for c in chunks]
        self.tf = [Counter(_tok(f"{c.section or ''} {c.text}")) for c in chunks]
        self.len = np.array([sum(t.values()) for t in self.tf], dtype=float)
        self.avg = self.len.mean()
        n = len(chunks)
        df = Counter(w for t in self.tf for w in t)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        q = _tok(query)
        scores = np.zeros(len(self.ids))
        for i, t in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            for w in q:
                f = t.get(w, 0)
                if f:
                    scores[i] += self.idf.get(w, 0.0) * f * (self.k1 + 1) / (f + norm)
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]


def build_all(pack: str) -> dict:
    chunks, meta = load_chunks(pack)
    return {
        "bm25": BM25Retriever("bm25", chunks),
        "minilm": DenseRetriever("minilm", chunks, meta, MINI, False),
        "minilm_sec": DenseRetriever("minilm_sec", chunks, meta, MINI, True),
        "e5": DenseRetriever("e5", chunks, meta, E5, False),
        "e5_sec": DenseRetriever("e5_sec", chunks, meta, E5, True),
    }