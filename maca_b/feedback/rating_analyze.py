"""Analisis akhir penilaian: relevansi dan groundedness per sistem, selisih berpasangan per QUERY, Wilcoxon eksak + Holm.

  python -m maca_b.feedback.rating_analyze --ratings data\\rating\\ratings_nara.csv --key data\\rating\\items_key.csv ^
      --note "I001-I040 dinilai peneliti; I041-I120 dinilai ChatGPT (keterangan peneliti, tidak dapat diverifikasi dari berkas)" ^
      --out data\\results\\rating_analysis.csv

Unit analisis = query (30 query; tiap sistem satu jawaban per query). Selisih A-B dihitung per query lalu diuji berpasangan.
Groundedness hanya untuk jawaban yang punya bagian buku (B1-B3); B0b "tidak dapat dinilai" dan tidak dibandingkan.
Holm berlaku dalam satu keluarga = (metrik, cakupan bahasa). Berkas --out ditimpa bila ada.
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics as st
import sys
from collections import Counter, defaultdict

REL_PAIRS = [("B1", "B0b"), ("B2", "B0b"), ("B3", "B0b"), ("B2", "B1"), ("B3", "B1"), ("B3", "B2")]
GRD_PAIRS = [("B2", "B1"), ("B3", "B1"), ("B3", "B2")]
SYSTEMS = ["B0b", "B1", "B2", "B3"]
FIELDS = ["metric", "scope", "A", "B", "n_pairs", "n_nonzero", "A_gt_B", "A_lt_B", "mean_diff", "sd_diff",
          "ci_lo", "ci_hi", "p", "p_holm"]


def wilcoxon_exact(d: list[int]) -> float:
    """Wilcoxon signed-rank dua sisi, distribusi eksak (nol dibuang, peringkat rata-rata untuk seri)."""
    d = [x for x in d if x != 0]
    n = len(d)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    r2 = [0] * n                                  # peringkat digandakan agar bilangan bulat
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            r2[order[k]] = (i + 1) + (j + 1)
        i = j + 1
    t2 = sum(r2)
    obs = sum(r2[i] for i in range(n) if d[i] > 0)
    counts = {0: 1}
    for w in r2:
        new: dict[int, int] = defaultdict(int)
        for s, c in counts.items():
            new[s] += c
            new[s + w] += c
        counts = new
    dev = abs(2 * obs - t2)
    p = sum(c for s, c in counts.items() if abs(2 * s - t2) >= dev) / 2 ** n
    return min(1.0, p)


def holm(ps: list[float]) -> list[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    out, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return out


def boot_ci(d: list[float], n_boot=2000, seed=0):
    if len(d) < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    ms = sorted(st.fmean(rng.choice(d) for _ in d) for _ in range(n_boot))
    return ms[int(0.025 * n_boot)], ms[int(0.975 * n_boot) - 1]


def load(ratings_path, key_path):
    with open(key_path, encoding="utf-8-sig", newline="") as f:
        key = {r["item_id"]: r for r in csv.DictReader(f)}
    rows = []
    with open(ratings_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = key.get(r["item_id"].strip())
            if k is None:
                raise SystemExit(f"item_id {r['item_id']!r} tidak ada di berkas kunci")
            g = (r.get("groundedness") or "").strip()
            rows.append({"q": k["query_id"], "s": k["system"], "lang": k["lang"], "r": int(r["relevance"]),
                         "g": None if g in ("", "n") else int(g)})
    if len(rows) != len(key):
        print(f"PERINGATAN: {len(rows)} nilai untuk {len(key)} item pada kunci")
    return rows


def values(rows, metric):
    key = "r" if metric == "relevance" else "g"
    return {(x["s"], x["q"]): x[key] for x in rows if x[key] is not None}


def describe(vals, systems, qids):
    out = {}
    for s in systems:
        v = [vals[(s, q)] for q in qids if (s, q) in vals]
        out[s] = (len(v), st.fmean(v) if v else float("nan"), st.stdev(v) if len(v) > 1 else float("nan"),
                  Counter(v))
    return out


def compare(vals, qids, a, b):
    d = [vals[(a, q)] - vals[(b, q)] for q in qids if (a, q) in vals and (b, q) in vals]
    lo, hi = boot_ci(d)
    return {"A": a, "B": b, "n_pairs": len(d), "n_nonzero": sum(x != 0 for x in d), "A_gt_B": sum(x > 0 for x in d),
            "A_lt_B": sum(x < 0 for x in d), "mean_diff": st.fmean(d) if d else float("nan"),
            "sd_diff": st.stdev(d) if len(d) > 1 else float("nan"), "ci_lo": lo, "ci_hi": hi,
            "p": wilcoxon_exact(d) if d else float("nan")}


def run(rows):
    lang = {x["q"]: x["lang"] for x in rows}
    scopes = {"semua": sorted(lang), "en": sorted(q for q, l in lang.items() if l == "en"),
              "id": sorted(q for q, l in lang.items() if l == "id")}
    desc, tests = [], []
    for metric, pairs in (("relevance", REL_PAIRS), ("groundedness", GRD_PAIRS)):
        vals = values(rows, metric)
        for scope, qids in scopes.items():
            for s, (n, m, sd, cnt) in describe(vals, SYSTEMS, qids).items():
                desc.append({"metric": metric, "scope": scope, "system": s, "n": n, "mean": m, "sd": sd,
                             "dist": {k: cnt.get(k, 0) for k in (0, 1, 2)}})
            fam = [dict(compare(vals, qids, a, b), metric=metric, scope=scope) for a, b in pairs]
            ok = [i for i, t in enumerate(fam) if t["n_pairs"] > 0]
            adj = holm([fam[i]["p"] for i in ok]) if ok else []
            for i, p in zip(ok, adj):
                fam[i]["p_holm"] = p
            for t in fam:
                t.setdefault("p_holm", float("nan"))
            tests.extend(fam)
    return desc, tests


def f(x, nd=2):
    return "-" if x != x else f"{x:.{nd}f}"


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default="data/results/rating_analysis.csv")
    a = ap.parse_args()
    rows = load(a.ratings, a.key)
    desc, tests = run(rows)
    print(f"item: {len(rows)} | query: {len({x['q'] for x in rows})}")
    if a.note:
        print(f"asal penilaian (keterangan peneliti): {a.note}")
    top = sum(x["r"] == 2 for x in rows) / len(rows)
    print(f"relevansi bernilai 2: {top:.0%} dari semua jawaban" + ("  <-- efek langit-langit, daya pembeda rendah" if top > 0.8 else ""))
    print("\n=== Deskriptif (rerata ± SD, sebaran 0/1/2) ===")
    for d in desc:
        if d["n"] == 0:
            print(f"{d['metric']:12s} {d['scope']:6s} {d['system']:4s} tidak berlaku")
            continue
        c = d["dist"]
        print(f"{d['metric']:12s} {d['scope']:6s} {d['system']:4s} n={d['n']:2d}  {f(d['mean'])} ± {f(d['sd'])}   0/1/2 = {c[0]}/{c[1]}/{c[2]}")
    print("\n=== Selisih berpasangan per query (A - B), Wilcoxon eksak, Holm dalam (metrik, bahasa) ===")
    for t in tests:
        if t["n_pairs"] == 0:
            continue
        print(f"{t['metric']:12s} {t['scope']:6s} {t['A']:3s}-{t['B']:3s} n={t['n_pairs']:2d} bukan-nol={t['n_nonzero']:2d} "
              f"A>B {t['A_gt_B']:2d} A<B {t['A_lt_B']:2d}  selisih {f(t['mean_diff'])} ± {f(t['sd_diff'])} "
              f"[{f(t['ci_lo'])}, {f(t['ci_hi'])}]  p={f(t['p'], 3)} p_Holm={f(t['p_holm'], 3)}")
    with open(a.out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for t in tests:
            w.writerow({k: t[k] for k in FIELDS})
    print(f"\nditulis: {a.out}")


if __name__ == "__main__":
    main()