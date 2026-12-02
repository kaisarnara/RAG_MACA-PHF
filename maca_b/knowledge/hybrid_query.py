"""Cek kualitatif: python -m maca_b.knowledge.hybrid_query "Why is my chart too cluttered?" --mode rrf3 --k 5"""
from __future__ import annotations

import argparse
import time

from .hybrid import build_extended
from .retrievers import load_chunks

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("--pack", default="storytelling_with_data")
ap.add_argument("--mode", default="rrf3", choices=["bm25", "minilm", "e5", "rrf2", "rrf3", "rerank"])
ap.add_argument("--k", type=int, default=5)
a = ap.parse_args()

chunks, _ = load_chunks(a.pack)
by_id = {c.chunk_id: c for c in chunks}
rets = build_extended(a.pack, with_rerank=(a.mode == "rerank"))
r = rets[a.mode]
r.search(a.query, a.k)                       # pemanasan (muat model)
t0 = time.perf_counter()
res = r.search(a.query, a.k)
ms = (time.perf_counter() - t0) * 1000
print(f"mode={a.mode} k={a.k} waktu={ms:.0f} ms")
for i, (cid, s) in enumerate(res, 1):
    c = by_id[cid]
    snippet = " ".join(c.text.split())[:110]
    print(f"{i}. {cid[-5:]} skor={s:.4f} hlm {c.page_start}-{c.page_end} | {c.section} | {snippet}...")