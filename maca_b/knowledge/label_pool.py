"""Buat file pelabelan (CSV, buka di Excel). Kandidat = gabungan top-N semua retriever, diacak,
tanpa menyebut retriever asalnya. Isi kolom 'grade': 0 = tidak relevan, 1 = terkait, 2 = menjawab langsung."""
from __future__ import annotations

import argparse
import csv
import random

from ..settings import GOLD_DIR, POOL_DIR
from .retrievers import build_all, load_chunks

ap = argparse.ArgumentParser()
ap.add_argument("--pack", default="storytelling_with_data")
ap.add_argument("--queries", default=str(GOLD_DIR / "queries.csv"))
ap.add_argument("--depth", type=int, default=8)
ap.add_argument("--out", default=str(POOL_DIR / "pool_A.csv"))
a = ap.parse_args()

chunks, _ = load_chunks(a.pack)
by_id = {c.chunk_id: c for c in chunks}
retrievers = build_all(a.pack)

with open(a.queries, encoding="utf-8-sig", newline="") as f:
    queries = list(csv.DictReader(f))

POOL_DIR.mkdir(parents=True, exist_ok=True)
n_rows = 0
with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["query_id", "query", "chunk_id", "section", "pages", "text", "grade"])
    for q in queries:
        pool = {cid for r in retrievers.values() for cid, _ in r.search(q["query"], a.depth)}
        order = sorted(pool)
        random.Random(q["query_id"]).shuffle(order)
        for cid in order:
            c = by_id[cid]
            w.writerow([q["query_id"], q["query"], cid, c.section, f"{c.page_start}-{c.page_end}", c.text, ""])
            n_rows += 1
print(f"{len(queries)} query, {n_rows} kandidat untuk dinilai ({n_rows / max(1, len(queries)):.1f}/query) -> {a.out}")