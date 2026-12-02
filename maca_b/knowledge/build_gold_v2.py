"""Gabungkan queries_v2.csv + pool_v2.csv yang sudah dinilai -> datasets/gold_v2/gold_v2.jsonl

Hanya query yang SEMUA kandidatnya sudah dinilai yang dimasukkan (yang setengah jadi dilaporkan, bukan dipakai).
Evaluasi: python -m maca_b.knowledge.eval_retrieval --gold datasets\\gold_v2\\gold_v2.jsonl --split test --extended --graph
"""
from __future__ import annotations

import csv
from collections import defaultdict


def collect(pool_rows):
    """-> (grades[qid] = {chunk_id: grade}, ungraded[qid] = jumlah sel kosong)."""
    grades, ungraded = defaultdict(dict), defaultdict(int)
    for r in pool_rows:
        g = (r.get("grade") or "").strip()
        if g == "":
            ungraded[r["query_id"]] += 1
            continue
        if g not in {"0", "1", "2"}:
            raise ValueError(f"Grade tidak valid {g!r} pada {r['query_id']}/{r['chunk_id']}")
        grades[r["query_id"]][r["chunk_id"]] = int(g)
    return grades, ungraded


def build_rows(qrows, pool_rows):
    grades, ungraded = collect(pool_rows)
    out, partial, no_rel2, not_started = [], {}, [], []
    for r in qrows:
        qid = r["query_id"]
        if qid not in grades and not ungraded.get(qid):
            not_started.append(qid)
            continue
        if ungraded.get(qid):
            if qid in grades:
                partial[qid] = ungraded[qid]
            else:
                not_started.append(qid)
            continue
        g = grades[qid]
        rel = {c: v for c, v in g.items() if v > 0}
        if not any(v == 2 for v in rel.values()):
            no_rel2.append(qid)
        out.append({"query_id": qid, "query": r["query"], "lang": r["lang"],
                    "concepts": [c.strip() for c in r["concepts"].split(";") if c.strip()],
                    "relevance": rel, "judged": list(g)})
    return out, {"partial": partial, "not_started": not_started, "no_grade2": no_rel2}


def main():
    import argparse
    import hashlib
    import json
    from pathlib import Path

    from ..settings import INDEX_DIR, POOL_DIR
    from .schemas import GoldQuery

    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="storytelling_with_data")
    ap.add_argument("--queries", default="datasets/gold_v2/queries_v2.csv")
    ap.add_argument("--pool", default=str(POOL_DIR / "pool_v2.csv"))
    ap.add_argument("--out", default="datasets/gold_v2/gold_v2.jsonl")
    a = ap.parse_args()
    with open(a.queries, encoding="utf-8-sig", newline="") as f:
        qrows = list(csv.DictReader(f))
    with open(a.pool, encoding="utf-8-sig", newline="") as f:
        pool = list(csv.DictReader(f))
    rows, rep = build_rows(qrows, pool)
    meta = json.loads((INDEX_DIR / a.pack / "meta.json").read_text(encoding="utf-8"))
    gold = [GoldQuery(query_id=r["query_id"], query=r["query"], lang=r["lang"], concepts=r["concepts"],
                      expected_action=None, split="test", relevance=r["relevance"], judged=r["judged"]) for r in rows]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(g.model_dump_json() for g in gold) + "\n", encoding="utf-8")
    out.with_name("gold_v2_meta.json").write_text(json.dumps({
        "pack": a.pack, "chunks_sha": meta["chunks_sha"],
        "queries_sha": hashlib.sha256(open(a.queries, "rb").read()).hexdigest()[:12],
        "pool_sha": hashlib.sha256(open(a.pool, "rb").read()).hexdigest()[:12]}, indent=2), encoding="utf-8")
    print(f"{len(gold)} query masuk gold_v2 -> {out}")
    print("Belum dimulai:", rep["not_started"] or "-")
    print("Setengah jadi (jumlah sel kosong), TIDAK dimasukkan:", rep["partial"] or "-")
    print("Tanpa chunk grade 2 (otomatis dikeluarkan eval):", rep["no_grade2"] or "-")


if __name__ == "__main__":
    main()  