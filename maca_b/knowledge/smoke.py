"""Uji asap B-M1 dengan demo pack. Ini SANITY CHECK (7 query), bukan evaluasi retrieval."""
from __future__ import annotations

import time

from .index import build_pack_index
from .retriever import retrieve

CASES = [
    ("Why does my chart look too crowded and busy?", {"Clutter"}),
    ("Kenapa terlalu banyak warna membuat grafik sulit dipahami?", {"Color"}),
    ("Should I use a pie chart or a bar chart to compare categories?", {"Choosing a chart"}),
    ("Bagaimana cara menyorot satu pesan utama pada grafik saya?", {"Focus and emphasis", "Annotation and labels"}),
    ("Siapa audiens saya dan apa yang mereka butuhkan?", {"Audience and context"}),
    ("How do I arrange a presentation with a beginning, middle and end?", {"Story structure"}),
    ("Which elements should the eye see first?", {"Visual hierarchy"}),
]

if __name__ == "__main__":
    build_pack_index("demo_pack")
    hit1 = hit3 = 0
    for q, expected in CASES:
        t0 = time.perf_counter()
        res = retrieve(q, k=3, pack="demo_pack")
        ms = (time.perf_counter() - t0) * 1000
        secs = [r.chunk.section for r in res]
        h1, h3 = secs[0] in expected, any(s in expected for s in secs)
        hit1 += h1
        hit3 += h3
        print(f"[{'OK ' if h3 else 'MISS'}] top1={'Y' if h1 else 'N'} {ms:6.0f} ms | {q}\n        -> {secs} (score top1={res[0].score:.3f})")
    n = len(CASES)
    print(f"\nHit@1={hit1}/{n}  Hit@3={hit3}/{n}  (n kecil: hanya cek pipeline jalan, bukan klaim kualitas)")