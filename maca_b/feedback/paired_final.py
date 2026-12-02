"""Analisis berpasangan hasil run akhir umpan balik (B1-B3) per bahasa, dari pemeriksa otomatis.

  python -m maca_b.feedback.paired_final --csv data\\results\\final_7b.csv --model ollama:qwen2.5:7b-instruct

Yang dihitung: proporsi lolos pemeriksa per sistem dan bahasa (interval Wilson 95%), uji McNemar eksak dua sisi untuk tiap pasang
sistem, koreksi Holm di dalam satu bahasa, dan query yang berbeda hasilnya (selisih per kasus).
PENTING: untuk lang=id "lolos" hanya validitas format (sitasi/kutipan); untuk lang=en ia mencakup dukungan leksikal. Ini mengukur
kesetiaan jawaban pada bukti yang diambil, BUKAN relevansi bukti dan bukan penilaian ahli. B0 tidak diuji karena gagal menurut konstruksi.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from itertools import combinations


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    ph, d = k / n, 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(path, model=None):
    data = defaultdict(dict)   # (system, lang) -> {query_id: (lolos, cite_coverage)}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if model and r["model"] != model:
                continue
            cc = float(r["cite_coverage"]) if r.get("cite_coverage") not in (None, "") else None
            data[(r["system"], r["lang"])][r["query_id"]] = (r["grounded"] == "True", cc)
    return data


def pair_table(data, lang, systems):
    rows = []
    for a, b in combinations(systems, 2):
        A, B = data.get((a, lang), {}), data.get((b, lang), {})
        common = sorted(set(A) & set(B))
        a_only = [q for q in common if A[q][0] and not B[q][0]]
        b_only = [q for q in common if B[q][0] and not A[q][0]]
        rows.append({"a": a, "b": b, "n": len(common), "a_only": a_only, "b_only": b_only,
                     "both": sum(A[q][0] and B[q][0] for q in common), "p": mcnemar_exact(len(a_only), len(b_only))})
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = ph
    return rows


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--systems", default="B1,B2,B3")
    a = ap.parse_args()
    systems = [s.strip() for s in a.systems.split(",")]
    data = load(a.csv, a.model)
    for lang, note in (("en", "pemeriksa penuh (sitasi + kutipan + dukungan leksikal)"),
                       ("id", "HANYA validitas format; dukungan leksikal dilewati")):
        print(f"\n=== lang={lang}: {note}")
        for s in systems:
            d = data.get((s, lang), {})
            k, n = sum(v[0] for v in d.values()), len(d)
            lo, hi = wilson(k, n)
            cc = [v[1] for v in d.values() if v[1] is not None]
            print(f"  {s}: lolos {k}/{n} = {k / max(n, 1):.2f} (Wilson95 [{lo:.2f}, {hi:.2f}]) | cite_coverage rerata "
                  f"{(sum(cc) / len(cc)) if cc else float('nan'):.2f} (n={len(cc)})")
        for r in pair_table(data, lang, systems):
            print(f"  {r['a']} vs {r['b']}: n={r['n']} | {r['a']} saja {len(r['a_only'])}, {r['b']} saja {len(r['b_only'])}, "
                  f"keduanya {r['both']} | McNemar eksak p={r['p']:.3f}, p_Holm={r['p_holm']:.3f}")
            if r["a_only"]:
                print(f"      hanya {r['a']} lolos: {', '.join(r['a_only'])}")
            if r["b_only"]:
                print(f"      hanya {r['b']} lolos: {', '.join(r['b_only'])}")


if __name__ == "__main__":
    main()