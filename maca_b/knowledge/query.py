from __future__ import annotations

import argparse

from .retriever import retrieve

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--pack", default="demo_pack")
    ap.add_argument("-k", type=int, default=3)
    a = ap.parse_args()
    for r in retrieve(a.query, a.k, a.pack):
        c = r.chunk
        print(f"#{r.rank} score={r.score:.3f} id={c.chunk_id} section={c.section!r} hal={c.page_start}-{c.page_end}")
        print("   ", c.text[:160].replace("\n", " "), "...")