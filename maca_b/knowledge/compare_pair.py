"""Perbandingan berpasangan dua retriever dari per_query.csv: selisih, CI bootstrap 95%, per bahasa, query terbaik/terburuk.

  python -m maca_b.knowledge.compare_pair --csv data\\results\\retrieval_XXXX\\per_query.csv --a graph --b minilm --metric p@3
Opsional: --gold datasets\\gold_v2\\gold_v2.jsonl untuk menampilkan konsep tiap query.
Eksploratif: tidak ada koreksi untuk banyak perbandingan. Bagian per bahasa memakai n kecil.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def paired_ci(d, n_boot=10000, seed=0, alpha=0.05):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def load_pair(path, a, b, metric):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
    if rows and metric not in rows[0]:
        raise ValueError(f"metrik {metric!r} tidak ada; tersedia: {[k for k in rows[0] if '@' in k]}")
    da = {r["query_id"]: (float(r[metric]), r["lang"]) for r in rows if r["retriever"] == a}
    db = {r["query_id"]: (float(r[metric]), r["lang"]) for r in rows if r["retriever"] == b}
    if not da or not db:
        raise ValueError(f"retriever tidak ditemukan: {a if not da else b}")
    ids = sorted(set(da) & set(db))
    return ids, np.array([da[i][0] for i in ids]), np.array([db[i][0] for i in ids]), [da[i][1] for i in ids]


def main():
    import argparse
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", default="minilm")
    ap.add_argument("--metric", default="p@3")
    ap.add_argument("--gold", default=None)
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    ids, x, y, langs = load_pair(a.csv, a.a, a.b, a.metric)
    d = x - y
    m, lo, hi = paired_ci(d)
    print(f"{a.metric}: {a.a} - {a.b}  n={len(d)}  selisih={m:+.3f}  CI95 bootstrap [{lo:+.3f}, {hi:+.3f}]  "
          f"menang/kalah/seri={int((d > 0).sum())}/{int((d < 0).sum())}/{int((d == 0).sum())}")
    print(f"  rata-rata {a.a}={x.mean():.3f}  {a.b}={y.mean():.3f}")
    print("\nPer bahasa (eksploratif):")
    for l in sorted(set(langs)):
        sel = np.array([g == l for g in langs])
        m, lo, hi = paired_ci(d[sel])
        print(f"  [{l}] n={int(sel.sum()):>2}  selisih={m:+.3f}  CI95 [{lo:+.3f}, {hi:+.3f}]")
    conc = {}
    if a.gold and Path(a.gold).exists():
        for line in open(a.gold, encoding="utf-8"):
            if line.strip():
                g = json.loads(line)
                conc[g["query_id"]] = ";".join(g.get("concepts", []))
    order = np.argsort(d)
    print(f"\n{a.top} query paling merugikan {a.a}:")
    for i in order[: a.top]:
        print(f"  {ids[i]} [{langs[i]}] {d[i]:+.3f}  ({a.a}={x[i]:.2f}, {a.b}={y[i]:.2f})  {conc.get(ids[i], '')}")
    print(f"{a.top} query paling menguntungkan {a.a}:")
    for i in order[::-1][: a.top]:
        print(f"  {ids[i]} [{langs[i]}] {d[i]:+.3f}  ({a.a}={x[i]:.2f}, {a.b}={y[i]:.2f})  {conc.get(ids[i], '')}")


if __name__ == "__main__":
    main()