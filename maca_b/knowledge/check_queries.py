"""Periksa berkas query gold v2 terhadap graf konsep (tanpa memuat model).

  python -m maca_b.knowledge.check_queries
  python -m maca_b.knowledge.check_queries --old datasets\\gold\\queries.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path


def tok(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.casefold()))


def jaccard(a: str, b: str) -> float:
    x, y = tok(a), tok(b)
    return len(x & y) / len(x | y) if x | y else 0.0


def check(rows: list[dict], concepts: set[str], old: list[str], thr: float = 0.6) -> dict:
    problems, warns = [], []
    ids = Counter(r["query_id"] for r in rows)
    problems += [f"query_id ganda: {i}" for i, n in ids.items() if n > 1]
    cov = Counter()
    for r in rows:
        if r["lang"] not in {"en", "id"}:
            problems.append(f"{r['query_id']}: lang harus en/id, bukan {r['lang']!r}")
        cs = [c.strip() for c in r["concepts"].split(";") if c.strip()]
        if not cs:
            problems.append(f"{r['query_id']}: konsep kosong")
        for c in cs:
            if c not in concepts:
                problems.append(f"{r['query_id']}: konsep tidak ada di graf: {c}")
            cov[c] += 1
        if not r["query"].strip():
            problems.append(f"{r['query_id']}: query kosong")
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if jaccard(a["query"], b["query"]) >= thr:
                warns.append(f"mirip antar-query: {a['query_id']} ~ {b['query_id']}")
    for r in rows:
        for q in old:
            if jaccard(r["query"], q) >= thr:
                warns.append(f"mirip query lama: {r['query_id']} ~ {q!r}")
    return {"problems": problems, "warns": warns, "uncovered": sorted(concepts - set(cov)),
            "langs": dict(Counter(r["lang"] for r in rows)), "n_multi": sum(";" in r["concepts"] for r in rows)}


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    from ..settings import PACKS_DIR
    from .graph import load_spec
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="storytelling_with_data")
    ap.add_argument("--queries", default="datasets/gold_v2/queries_v2.csv")
    ap.add_argument("--old", default="datasets/gold/queries.csv")
    a = ap.parse_args()
    concepts = set(load_spec(PACKS_DIR / a.pack / "graph.yaml").concepts)
    with open(a.queries, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    old = []
    if Path(a.old).exists():
        with open(a.old, encoding="utf-8-sig", newline="") as f:
            old = [r["query"] for r in csv.DictReader(f)]
    rep = check(rows, concepts, old)
    print(f"{len(rows)} query | bahasa {rep['langs']} | {rep['n_multi']} query multi-konsep | {len(concepts)} konsep di graf")
    print("Konsep tanpa query:", rep["uncovered"] or "-")
    for w in rep["warns"]:
        print("  PERINGATAN:", w)
    for p in rep["problems"]:
        print("  MASALAH:", p)
    if rep["problems"]:
        raise SystemExit(1)
    print("OK")


if __name__ == "__main__":
    main()