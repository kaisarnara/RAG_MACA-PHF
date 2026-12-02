"""Menjalankan pembangkit umpan balik untuk banyak query dan sistem (B0-B3), lalu merangkum hasil pemeriksa.

  python -m maca_b.feedback.run_batch --queries datasets\\gold\\queries.csv --split dev --systems B0,B1 --limit 6 --llm mock
  python -m maca_b.feedback.run_batch --queries datasets\\gold\\queries.csv --split dev --systems B1,B3 --model qwen2.5:7b-instruct --out data\\results\\fb_v3_7b.csv

B0 = tanpa retrieval (prompt beku); B0b = tanpa retrieval dengan prompt polos tanpa aturan sitasi (perbaikan post-hoc untuk
kontradiksi pada B0, lihat catatan amandemen); B1 = minilm; B2 = graph; B3 = graph_hybrid. Aksi dibuat tetap (default
EXPLAIN_CONCEPT) agar yang berbeda antar-sistem hanya bukti yang diambil. gate=False dan retries=0 supaya semua sistem
diperlakukan sama dan keluaran model tidak diganti fallback. Bisa dihentikan dan dilanjutkan: pasangan (model, sistem, query)
yang sudah ada dilewati (gunakan --out baru bila prompt/kode berubah, karena berkas lama punya kolom berbeda).
Ini mengukur pemeriksaan otomatis (sitasi/kutipan), BUKAN relevansi atau groundedness menurut ahli. Untuk lang=id,
pemeriksaan leksikal dilewati (buku berbahasa Inggris), sehingga "lolos" hanya berarti sitasi/kutipan valid.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

SYSTEMS = {"B0": None, "B0b": None, "B1": "minilm", "B2": "graph", "B3": "graph_hybrid"}
FIELDS = ["model", "system", "query_id", "lang", "action", "mode", "grounded", "n_citations", "n_quotes",
          "n_quotes_verified", "support", "support_checked", "cite_coverage", "issues", "attempts", "latency_s",
          "evidence", "text"]
CATEGORIES = [("sitasi tidak valid", "invalid_citation"), ("kutipan terlalu panjang", "quote_too_long"),
              ("kutipan tidak ditemukan", "quote_not_found"), ("wajib punya minimal satu sitasi", "no_citation"),
              ("tidak ada bukti", "no_evidence"), ("dukungan leksikal", "low_support"), ("keluaran kosong", "empty")]


def categorize(issue: str) -> str:
    for needle, cat in CATEGORIES:
        if needle in issue:
            return cat
    return "other"


def done_keys(path, model: str) -> set:
    p = Path(path)
    if not p.exists():
        return set()
    with open(p, encoding="utf-8-sig", newline="") as f:
        return {(r["system"], r["query_id"]) for r in csv.DictReader(f) if r["model"] == model}


def append_row(path, row: dict):
    p = Path(path)
    new = not p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w" if new else "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def summarize(rows: list[dict], by_lang: bool = False) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[f"{r['system']}/{r['lang']}" if by_lang else r["system"]].append(r)
    out = {}
    for s, rs in by.items():
        n = len(rs)
        cats = Counter(c for r in rs for c in filter(None, r["issues"].split(";")))
        sup = [float(r["support"]) for r in rs if r["support"] not in ("", None)]
        out[s] = {"n": n, "grounded": sum(r["grounded"] == "True" for r in rs) / n,
                  "mean_citations": sum(float(r["n_citations"]) for r in rs) / n,
                  "mean_latency_s": sum(float(r["latency_s"]) for r in rs) / n,
                  "mean_support": (sum(sup) / len(sup)) if sup else None, "issues": dict(cats)}
    return out


def main():
    import argparse
    import dataclasses
    import sys
    import time
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    from .generate import FeedbackConfig, FeedbackGenerator
    from .llm import DEFAULT_MODEL, MockLLMClient, OllamaClient

    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="storytelling_with_data")
    ap.add_argument("--queries", required=True)
    ap.add_argument("--split", default=None, help="dev/test bila berkas query punya kolom split")
    ap.add_argument("--systems", default="B0,B1,B2,B3")
    ap.add_argument("--action", default="EXPLAIN_CONCEPT")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--llm", choices=["mock", "ollama"], default="ollama")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--retries", type=int, default=0)
    ap.add_argument("--out", default="data/results/feedback_runs.csv")
    a = ap.parse_args()

    with open(a.queries, encoding="utf-8-sig", newline="") as f:
        queries = [r for r in csv.DictReader(f) if not a.split or r.get("split") == a.split]
    if a.limit:
        queries = queries[:a.limit]
    systems = [s.strip() for s in a.systems.split(",")]
    for s in systems:
        if s not in SYSTEMS:
            raise SystemExit(f"sistem tidak dikenal: {s} (pilih dari {list(SYSTEMS)})")

    from ..knowledge.retrievers import build_all, load_chunks
    chunks, _ = load_chunks(a.pack)
    R = build_all(a.pack)
    if any(SYSTEMS[s] in ("graph", "graph_hybrid") for s in systems):
        from ..knowledge.graph_retrieval import build_graph_retrievers, load_store
        R.update(build_graph_retrievers(R["minilm"], load_store(a.pack)))
    llm = MockLLMClient("grounded") if a.llm == "mock" else OllamaClient(a.model, timeout=a.timeout)
    model = llm.name
    cfg = FeedbackConfig(gate=False, retries=a.retries)
    cfg_plain = dataclasses.replace(cfg, no_evidence_prompt="plain")
    done = done_keys(a.out, model)
    total = len(queries) * len(systems)
    k = 0
    t0 = time.perf_counter()
    for s in systems:
        gen = FeedbackGenerator(R[SYSTEMS[s]] if SYSTEMS[s] else None, chunks, llm, cfg_plain if s == "B0b" else cfg)
        for q in queries:
            k += 1
            if (s, q["query_id"]) in done:
                continue
            ql = (q.get("lang") or "").strip().lower()
            r = gen.generate(action=a.action, student_text=q["query"], concept=None, lang=ql if ql in ("en", "id") else None)
            g = r.grounding
            cats = sorted({categorize(i) for i in g["issues"]})
            append_row(a.out, {
                "model": model, "system": s, "query_id": q["query_id"], "lang": r.meta.get("lang"), "action": a.action,
                "mode": r.mode, "grounded": g["passed"], "n_citations": g["n_citations"], "n_quotes": g["n_quotes"],
                "n_quotes_verified": g["n_quotes_verified"], "support": "" if g["support"] is None else round(g["support"], 3),
                "support_checked": g.get("support_checked", True),
                "cite_coverage": "" if g.get("cite_coverage") is None else round(g["cite_coverage"], 3),
                "issues": ";".join(cats), "attempts": r.meta.get("attempts"),
                "latency_s": r.meta.get("llm_latency_s", 0.0), "evidence": ";".join(c[-5:] for c in r.meta.get("evidence", [])),
                "text": r.text})
            print(f"[{k}/{total}] {s} {q['query_id']} mode={r.mode} grounded={g['passed']} {r.meta.get('llm_latency_s', 0)}s "
                  f"{','.join(cats)}", flush=True)
    with open(a.out, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == model]
    print(f"\nRingkasan untuk {model} (semua baris di {a.out}); total {time.perf_counter() - t0:.0f}s sesi ini")
    print("  (lang=id: 'lolos' hanya berarti sitasi/kutipan valid; kata Indonesia tidak bisa dicocokkan dengan buku berbahasa Inggris)")
    for s, v in sorted(summarize(rows, by_lang=True).items()):
        print(f"  {s}: n={v['n']} lolos pemeriksa={v['grounded']:.2f} rerata sitasi={v['mean_citations']:.2f} "
              f"dukungan={v['mean_support'] if v['mean_support'] is None else round(v['mean_support'], 2)} "
              f"latensi={v['mean_latency_s']:.1f}s masalah={v['issues']}")


if __name__ == "__main__":
    main()