"""Daftar bagian (section) buku beserta rentang halaman dan jumlah chunk.

Hanya judul, halaman, dan jumlah chunk yang ditulis (bukan isi buku). Dipakai untuk menyusun graf konsep.
Jalankan: python -m maca_b.knowledge.graph_inventory
Keluaran: data/graph/sections.tsv
"""
from __future__ import annotations

import argparse
import json

from ..settings import INDEX_DIR, ROOT
from .schemas import Chunk

ap = argparse.ArgumentParser()
ap.add_argument("--pack", default="storytelling_with_data")
a = ap.parse_args()

path = INDEX_DIR / a.pack / "chunks.jsonl"
chunks = [Chunk.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

rows: list[dict] = []          # urutan kemunculan; bagian yang sama berurutan digabung
for c in chunks:
    sec = (c.section or "(tanpa judul)").strip()
    if rows and rows[-1]["section"] == sec:
        r = rows[-1]
        r["n"] += 1
        r["p1"] = max(r["p1"], c.page_end)
    else:
        rows.append({"section": sec, "p0": c.page_start, "p1": c.page_end, "n": 1, "first": c.chunk_id[-5:]})

out = ROOT / "data" / "graph"
out.mkdir(parents=True, exist_ok=True)
with open(out / "sections.tsv", "w", encoding="utf-8") as f:
    f.write("no\tsection\tpages\tn_chunks\tfirst_chunk\n")
    for i, r in enumerate(rows, 1):
        f.write(f"{i}\t{r['section']}\t{r['p0']}-{r['p1']}\t{r['n']}\t{r['first']}\n")
print(f"{len(chunks)} chunk, {len(rows)} bagian -> {out / 'sections.tsv'}")