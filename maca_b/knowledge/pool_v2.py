"""Pool pelabelan untuk query gold v2: gabungan top-N dari B1 (minilm, plus e5 dan bm25 sebagai pembanding),
B2 (graph) dan B3 (graph_hybrid). Urutan diacak per query dan asal sistem DISEMBUNYIKAN dari berkas pelabelan;
asalnya disimpan terpisah (pool_v2_origin.csv) untuk analisis bias pool setelah pelabelan selesai.

  python -m maca_b.knowledge.pool_v2 --depth 5
Menolak menimpa berkas yang sudah berisi grade (kecuali --force).
Isi kolom 'grade': 0 = tidak relevan, 1 = terkait tetapi tidak menjawab, 2 = menjawab langsung.
"""
from __future__ import annotations

import csv
import random
from collections import Counter

FIELDS = ["query_id", "query", "chunk_id", "section", "pages", "text", "grade"]


def make_pool(queries, systems, info, depth):
    """queries: [{'query_id','query'}]; systems: nama -> objek dengan search(q,k); info: chunk_id -> (section, pages, text).
    Mengembalikan (baris pelabelan, baris asal)."""
    rows, origin = [], []
    for q in queries:
        found: dict[str, list[str]] = {}
        for name, s in systems.items():
            for cid, _ in s.search(q["query"], depth):
                found.setdefault(cid, []).append(name)
        order = sorted(found)
        random.Random(q["query_id"]).shuffle(order)
        for cid in order:
            sec, pages, text = info[cid]
            rows.append({"query_id": q["query_id"], "query": q["query"], "chunk_id": cid, "section": sec,
                         "pages": pages, "text": text, "grade": ""})
            origin.append({"query_id": q["query_id"], "chunk_id": cid, "systems": ";".join(found[cid])})
    return rows, origin


def unique_contribution(origin):
    """Berapa kandidat yang hanya berasal dari satu sistem, per sistem."""
    c = Counter()
    for o in origin:
        s = o["systems"].split(";")
        if len(s) == 1:
            c[s[0]] += 1
    return dict(c)


def has_grades(path) -> bool:
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            return any((r.get("grade") or "").strip() for r in csv.DictReader(f))
    except FileNotFoundError:
        return False


def main():
    import argparse

    from ..settings import POOL_DIR
    from .graph_retrieval import build_graph_retrievers, load_store
    from .retrievers import build_all, load_chunks

    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="storytelling_with_data")
    ap.add_argument("--queries", default="datasets/gold_v2/queries_v2.csv")
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--base", default="minilm")
    ap.add_argument("--out", default=str(POOL_DIR / "pool_v2.csv"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if has_grades(a.out) and not a.force:
        raise SystemExit(f"{a.out} sudah berisi grade. Tidak ditimpa. Pakai --out lain, atau --force bila memang yakin.")
    chunks, _ = load_chunks(a.pack)
    info = {c.chunk_id: (c.section, f"{c.page_start}-{c.page_end}", c.text) for c in chunks}
    R = build_all(a.pack)
    systems = {n: R[n] for n in ("bm25", "minilm", "e5")}
    systems.update(build_graph_retrievers(R[a.base], load_store(a.pack), base_name=a.base))
    with open(a.queries, encoding="utf-8-sig", newline="") as f:
        queries = list(csv.DictReader(f))
    rows, origin = make_pool(queries, systems, info, a.depth)
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    op = str(a.out).replace(".csv", "_origin.csv")
    with open(op, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query_id", "chunk_id", "systems"])
        w.writeheader()
        w.writerows(origin)
    per_q = Counter(r["query_id"] for r in rows)
    print(f"{len(queries)} query, {len(rows)} kandidat ({len(rows) / len(queries):.1f}/query; min {min(per_q.values())}, maks {max(per_q.values())}) -> {a.out}")
    print("Kandidat yang hanya berasal dari satu sistem:", unique_contribution(origin))
    print(f"Asal sistem disimpan terpisah di {op} (jangan dibuka sebelum selesai melabeli).")


if __name__ == "__main__":
    main()