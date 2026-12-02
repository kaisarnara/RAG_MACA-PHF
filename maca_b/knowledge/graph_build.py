"""Bangun dan periksa graf konsep.

  python -m maca_b.knowledge.graph_build
  python -m maca_b.knowledge.graph_build --show CLUTTER
Keluaran: data/graph/graph.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

from ..settings import INDEX_DIR, PACKS_DIR, ROOT
from .graph import GraphBuildError, NetworkxGraphStore, build_graph, load_spec, to_json
from .schemas import Chunk

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ap = argparse.ArgumentParser()
ap.add_argument("--pack", default="storytelling_with_data")
ap.add_argument("--spec", default=None)
ap.add_argument("--show", default=None, help="tampilkan ringkasan satu konsep/contoh/bab")
a = ap.parse_args()

spec_path = a.spec or str(PACKS_DIR / a.pack / "graph.yaml")
chunks = [Chunk.model_validate_json(l) for l in
          (INDEX_DIR / a.pack / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
meta = json.loads((INDEX_DIR / a.pack / "meta.json").read_text(encoding="utf-8"))

try:
    spec = load_spec(spec_path)
    g, rep = build_graph(spec, chunks)
except GraphBuildError as e:
    print(f"GAGAL: {len(e.problems)} masalah:")
    for p in e.problems:
        print("  -", p)
    raise SystemExit(1)
except ValueError as e:
    print("GAGAL: spesifikasi graf tidak valid:\n", e)
    raise SystemExit(1)

out = ROOT / "data" / "graph"
out.mkdir(parents=True, exist_ok=True)
spec_sha = hashlib.sha256(open(spec_path, "rb").read()).hexdigest()[:12]
(out / "graph.json").write_text(
    json.dumps(to_json(g, {"pack": a.pack, "chunks_sha": meta["chunks_sha"], "spec_sha": spec_sha}), ensure_ascii=False),
    encoding="utf-8")

print(f"Graf OK: {len(spec.concepts)} konsep, {len(spec.examples)} contoh, {len(spec.chapters)} bab, {rep['n_chunks']} chunk")
print("Sisi:", rep["sisi"])
pct = lambda n: f"{100 * n / rep['n_chunks']:.0f}%"
print(f"Chunk tercakup >=1 konsep: {rep['n_chunk_tercakup_konsep']} ({pct(rep['n_chunk_tercakup_konsep'])}); "
      f"konsep atau contoh: {rep['n_chunk_tercakup_konsep_atau_contoh']} ({pct(rep['n_chunk_tercakup_konsep_atau_contoh'])}); "
      f"di >1 konsep: {rep['n_chunk_di_banyak_konsep']}; di luar semua bab: {rep['n_tanpa_bab']}")
print("Konsep terisolasi (tanpa relasi):", rep["konsep_terisolasi"] or "-", "| komponen terhubung:", rep["komponen_terhubung_konsep"])
print("\nPer bab (chunk yang TIDAK tercakup konsep/contoh):")
for ch, r in rep["per_bab"].items():
    print(f"  {ch:<13} {r['n']:>3} chunk, tak tercakup {r['tak_tercakup']:>3}" +
          (f"  [{r['rentang_tak_tercakup']}]" if r["tak_tercakup"] else ""))
print("\nUkuran konsep (jumlah chunk):", dict(sorted(rep["ukuran_konsep"].items(), key=lambda kv: -kv[1])))
print(f"\nTersimpan di {out / 'graph.json'}")

if a.show:
    st = NetworkxGraphStore(g)
    name = a.show
    ids = st.chunks_of(name)
    print(f"\n== {name}: {len(ids)} chunk ==")
    for cid in ids:
        d = g.nodes[cid]
        print(f"  {cid[-5:]} hlm {d['p0']}-{d['p1']} | {d['section']}")
    if name in st.concepts():
        print("prasyarat (langsung):", st.prerequisites(name, 1) or "-")
        print("prasyarat (sampai 3 langkah):", st.prerequisites(name, 3) or "-")
        print("menjadi prasyarat bagi:", st.dependents(name, 1) or "-")
        print("terkait:", st.related(name) or "-")
        print("contoh:", st.examples_of(name) or "-")