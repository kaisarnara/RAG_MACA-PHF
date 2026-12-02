"""Coba Graph RAG dari terminal dan lihat jalur penalarannya.

  python -m maca_b.knowledge.graph_query "bar charts must have a zero baseline" --mode graph
  python -m maca_b.knowledge.graph_query "how do I reduce clutter" --mode graph_hybrid --base minilm
"""
from __future__ import annotations

import argparse
import sys

from .graph_retrieval import GraphConfig, build_graph_retrievers, load_store
from .retrievers import build_all

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("--pack", default="storytelling_with_data")
ap.add_argument("--base", default="minilm")
ap.add_argument("--mode", default="graph", choices=["graph", "graph_hybrid"])
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--seeds", type=int, default=2)
a = ap.parse_args()

store = load_store(a.pack)
base = build_all(a.pack)[a.base]
rets = build_graph_retrievers(base, store, GraphConfig(n_seeds=a.seeds), a.base)
ex = rets["graph"].explain(a.query)
print("Seed konsep:", [(c, round(v, 3)) for c, v in ex["seeds"]] or "TIDAK ADA (graf tidak menjawab)")
for n, d in ex["ekspansi"].items():
    print(f"  {n:<26} bobot {d['bobot']:.1f}  {d['alasan']:<28} {d['n_chunk']} chunk")
print(f"\nHasil {a.mode} (k={a.k}):")
for cid, s in rets[a.mode].search(a.query, a.k):
    d = store.g.nodes[cid]
    print(f"  {cid[-5:]} {s:.3f} hlm {d['p0']}-{d['p1']} | {d['section']} | konsep: {store.concepts_of_chunk(cid) or '-'}")