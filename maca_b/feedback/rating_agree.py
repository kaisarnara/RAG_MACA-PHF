"""Kesepakatan antar-penilai: kappa berbobot kuadratik dengan interval bootstrap, persen setuju, matriks konfusi.

  python -m maca_b.feedback.rating_agree --a data\\rating\\ratings_R1.csv --b data\\rating\\ratings_R2.csv

Kappa tidak stabil bila jumlah item kecil atau sebaran nilai sangat miring (satu nilai >80%): ini ditandai di keluaran.
Untuk groundedness hanya item yang dinilai angka oleh KEDUA penilai yang dihitung; ketidaksepakatan "tidak dapat dinilai" dilaporkan terpisah.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import Counter

CATS = (0, 1, 2)


def read_ratings(path) -> dict:
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            g = (r.get("groundedness") or "").strip()
            out[r["item_id"]] = {"r": int(r["relevance"]), "g": None if g in ("", "n") else int(g)}
    return out


def weighted_kappa(a: list[int], b: list[int], cats=CATS) -> float:
    k, n = len(cats), len(a)
    if n == 0:
        return float("nan")
    idx = {c: i for i, c in enumerate(cats)}
    O = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        O[idx[x]][idx[y]] += 1 / n
    pa = [sum(O[i]) for i in range(k)]
    pb = [sum(O[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) / (k - 1)) ** 2
            num += w * O[i][j]
            den += w * pa[i] * pb[j]
    return float("nan") if den == 0 else 1 - num / den


def bootstrap_ci(a, b, n_boot=2000, seed=0, alpha=0.05):
    rng, n, vals = random.Random(seed), len(a), []
    for _ in range(n_boot):
        ix = [rng.randrange(n) for _ in range(n)]
        v = weighted_kappa([a[i] for i in ix], [b[i] for i in ix])
        if not math.isnan(v):
            vals.append(v)
    if len(vals) < 20:
        return float("nan"), float("nan")
    vals.sort()
    return vals[int(alpha / 2 * len(vals))], vals[int((1 - alpha / 2) * len(vals)) - 1]


def report(name: str, a: list[int], b: list[int]):
    n = len(a)
    print(f"\n--- {name}: n={n} item")
    if n == 0:
        print("  tidak ada item yang dinilai kedua penilai")
        return
    exact = sum(x == y for x, y in zip(a, b)) / n
    near = sum(abs(x - y) <= 1 for x, y in zip(a, b)) / n
    k = weighted_kappa(a, b)
    lo, hi = bootstrap_ci(a, b)
    print(f"  setuju persis {exact:.2f} | selisih paling banyak 1: {near:.2f} | kappa berbobot kuadratik {k:.2f} (bootstrap95 [{lo:.2f}, {hi:.2f}])")
    print("  matriks konfusi (baris = penilai A, kolom = penilai B), nilai 0/1/2:")
    for i in CATS:
        print("   ", i, [sum(1 for x, y in zip(a, b) if x == i and y == j) for j in CATS])
    skew = max(Counter(a + b).values()) / (2 * n)
    if n < 30 or skew > 0.8:
        print(f"  PERINGATAN: kappa kurang andal (n={n}; nilai terbanyak {skew:.0%}). Baca bersama persen setuju dan matriks.")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    a = ap.parse_args()
    A, B = read_ratings(a.a), read_ratings(a.b)
    common = sorted(set(A) & set(B))
    print(f"item dinilai A: {len(A)}, B: {len(B)}, keduanya: {len(common)}")
    report("Relevansi", [A[i]["r"] for i in common], [B[i]["r"] for i in common])
    both = [i for i in common if A[i]["g"] is not None and B[i]["g"] is not None]
    report("Groundedness (hanya item bernilai angka pada kedua penilai)", [A[i]["g"] for i in both], [B[i]["g"] for i in both])
    diff_n = sum((A[i]["g"] is None) != (B[i]["g"] is None) for i in common)
    print(f"\nitem yang satu penilai menilai angka dan yang lain 'tidak dapat dinilai': {diff_n}")


if __name__ == "__main__":
    main()