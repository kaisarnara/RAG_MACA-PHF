"""Diagnostik: di peringkat berapa chunk yang memuat kata kunci untuk sebuah query?"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ..settings import INDEX_DIR
from .embedding import Embedder

ap = argparse.ArgumentParser()
ap.add_argument("--pack", default="storytelling_with_data")
ap.add_argument("--query", default="Why is my chart too cluttered?")
ap.add_argument("--keyword", default="clutter")
ap.add_argument("--model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
ap.add_argument("--with-section", action="store_true")
a = ap.parse_args()

chunks = [json.loads(l) for l in open(INDEX_DIR / a.pack / "chunks.jsonl", encoding="utf-8")]
texts = [f"{c['section']}. {c['text']}" if (a.with_section and c["section"]) else c["text"] for c in chunks]

emb = Embedder(a.model)
doc = emb.encode_passages(texts)
q = emb.encode_queries([a.query])
order = np.argsort(-(doc @ q[0]))
rank = {int(i): r for r, i in enumerate(order, start=1)}

hits = [i for i, c in enumerate(chunks) if a.keyword in c["text"].lower()]
print(f"model={a.model} with_section={a.with_section} query={a.query!r}")
print(f"{len(hits)} chunk memuat '{a.keyword}'; peringkat dari {len(chunks)}:")
for i in sorted(hits, key=lambda i: rank[i]):
    print(f"  rank {rank[i]:4d}  {chunks[i]['chunk_id'][-5:]}  {chunks[i]['section']!r}")