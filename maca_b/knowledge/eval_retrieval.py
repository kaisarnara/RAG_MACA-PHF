from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime

import numpy as np
from scipy import stats

from ..settings import GOLD_DIR, INDEX_DIR, RESULTS_DIR
from .retrievers import build_all
from .schemas import GoldQuery

ap = argparse.ArgumentParser()
ap.add_argument("--pack", default="storytelling_with_data")
ap.add_argument("--gold", default=str(GOLD_DIR / "gold.jsonl"))
ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
ap.add_argument("--ks", default="1,3,5,10")
ap.add_argument("--baseline", default="minilm")
ap.add_argument("--legacy", action="store_true",
                help="ambang relevan = grade>=1 (versi lama); default grade>=2")
ap.add_argument("--extended", action="store_true", help="tambah varian hybrid RRF dan reranker")
ap.add_argument("--graph", action="store_true", help="tambahkan graph dan graph_hybrid (basis minilm)")
a = ap.parse_args()
KS = [int(x) for x in a.ks.split(",")]
KMAX = max(KS)
THR = 1 if a.legacy else 2
PRIMARY = ["p@3", "mrr@10", "ndcg@10"]
DISPLAY = ["p@1", "p@3", "p@5", "recall@5", "ndcg@10", "mrr@10"]
assert all(m.split("@")[1].isdigit() and int(m.split("@")[1]) in KS + [KMAX] for m in DISPLAY), \
    "DISPLAY memakai K yang tidak ada di --ks"

gold = [GoldQuery.model_validate_json(l) for l in open(a.gold, encoding="utf-8") if l.strip()]
gold = [g for g in gold if g.relevance and (a.split == "all" or g.split == a.split)]
dropped = [g.query_id for g in gold if not any(v >= THR for v in g.relevance.values())]
gold = [g for g in gold if g.query_id not in dropped]
if dropped:
    print(f"Dikeluarkan (tidak ada chunk dengan grade>={THR}): {dropped}")
if not gold:
    raise SystemExit("Tidak ada query berlabel pada split ini.")

gmeta = json.loads((GOLD_DIR / "gold_meta.json").read_text(encoding="utf-8"))
imeta = json.loads((INDEX_DIR / a.pack / "meta.json").read_text(encoding="utf-8"))
if gmeta["chunks_sha"] != imeta["chunks_sha"]:
    raise SystemExit("Indeks berubah sejak gold dibuat (chunks_sha beda); ID chunk gold tidak valid. Bangun ulang gold.")


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def score(ranked: list[str], rel: dict[str, int]) -> dict[str, float]:
    """P@K, recall@K, MRR memakai ambang THR; nDCG memakai gradasi penuh (gain 2^g-1)."""
    strict = {c for c, g in rel.items() if g >= THR}
    ideal_all = sorted(((2 ** g) - 1 for g in rel.values()), reverse=True)
    out = {}
    for k in KS:
        top = ranked[:k]
        hit = sum(c in strict for c in top)
        out[f"p@{k}"] = hit / k
        out[f"recall@{k}"] = hit / len(strict)
        out[f"ndcg@{k}"] = dcg([(2 ** rel.get(c, 0)) - 1 for c in top]) / dcg(ideal_all[:k])
    rr = 0.0
    for i, c in enumerate(ranked[:KMAX]):
        if c in strict:
            rr = 1 / (i + 1)
            break
    out[f"mrr@{KMAX}"] = rr
    return out


def sd(x: np.ndarray) -> float:
    return float(x.std(ddof=1)) if len(x) > 1 else 0.0


if a.extended:
    from .hybrid import build_extended
    retrievers = build_extended(a.pack)
else:
    retrievers = build_all(a.pack)

if a.graph:
    from .graph_retrieval import build_graph_retrievers, load_store
    retrievers.update(build_graph_retrievers(retrievers["minilm"], load_store(a.pack)))

rows, M = [], {}
for name, r in retrievers.items():
    per = [score([cid for cid, _ in r.search(g.query, KMAX)], g.relevance) for g in gold]
    for g, s in zip(gold, per):
        n_rel = sum(v >= THR for v in g.relevance.values())
        rows.append({"retriever": name, "query_id": g.query_id, "lang": g.lang, "split": g.split,
                     "n_rel": n_rel, "threshold": THR, **s})
    M[name] = {m: np.array([s[m] for s in per]) for m in per[0]}

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out_dir = RESULTS_DIR / f"retrieval_{stamp}"
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "per_query.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

langs = sorted({g.lang for g in gold})
print(f"\nsplit={a.split} n_query={len(gold)} ({', '.join(f'{l}={sum(g.lang == l for g in gold)}' for l in langs)})")
nrel = [sum(v >= THR for v in g.relevance.values()) for g in gold]
print(f"Ambang relevan: grade>={THR}. Chunk relevan per query: min={min(nrel)} median={int(np.median(nrel))} maks={max(nrel)}.")
print("Catatan: chunk di luar pool dianggap tidak relevan. Rata-rata ± simpangan baku antar query.")
print("recall@K dibatasi jumlah chunk relevan; metrik utama: " + ", ".join(PRIMARY) + "\n")
print(f"{'retriever':<12}" + "".join(f"{m:>15}" for m in DISPLAY))
for name in M:
    print(f"{name:<12}" + "".join(f"{M[name][m].mean():>8.3f}±{sd(M[name][m]):.2f}" for m in DISPLAY))

print("\nPer bahasa (metrik utama, rata-rata):")
for l in langs:
    idx = np.array([g.lang == l for g in gold])
    print(f"[{l}] n={int(idx.sum())} " + " | ".join(f"{n}: " + " ".join(f"{M[n][m][idx].mean():.3f}" for m in PRIMARY) for n in M))
print(f"      urutan metrik: {PRIMARY}")


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj, prev = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = prev
    return adj


print(f"\nUji berpasangan vs baseline '{a.baseline}' (Wilcoxon signed-rank, koreksi Holm per metrik):")
others = [n for n in M if n != a.baseline]
for m in PRIMARY:
    ps, diffs = [], []
    for n in others:
        d = M[n][m] - M[a.baseline][m]
        diffs.append(d)
        try:
            ps.append(float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
        except ValueError:
            ps.append(1.0)
    for n, d, p, pa in zip(others, diffs, ps, holm(ps)):
        print(f"  {m:<9} {n:<11} selisih rata-rata={d.mean():+.3f}  menang/kalah/seri={int((d > 0).sum())}/{int((d < 0).sum())}/{int((d == 0).sum())}  p={p:.4f}  p_Holm={pa:.4f}")
    if len(M) >= 3 and len(gold) >= 2:
        fr = stats.friedmanchisquare(*[M[n][m] for n in M])
        print(f"  Friedman {m}: chi2={fr.statistic:.2f}, p={fr.pvalue:.4f}")
print(f"\nPer-query tersimpan di {out_dir / 'per_query.csv'}")