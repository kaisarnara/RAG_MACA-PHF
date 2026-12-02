"""Diagnostik bias pool: seberapa banyak hasil top-10 tiap retriever yang pernah dinilai?

Chunk di luar pool dianggap tidak relevan oleh eval_retrieval. Retriever yang mengembalikan banyak chunk
tak-bernilai (mis. graf) dirugikan. Skrip ini melaporkan (a) proporsi top-10 yang sudah dinilai, dan
(b) nDCG@10 / MRR@10 pada "daftar terkondensasi" (chunk tak-bernilai dibuang sebelum diurutkan ulang), sebagai
batas atas yang adil-tapi-optimistis. Hanya diagnostik; bukan pengganti pool gabungan.

  python -m maca_b.knowledge.judged_coverage --split dev
"""
from __future__ import annotations

import math


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at(ranked, rel, k=10):
    ideal = sorted(((2 ** g) - 1 for g in rel.values()), reverse=True)
    return dcg([(2 ** rel.get(c, 0)) - 1 for c in ranked[:k]]) / dcg(ideal[:k])


def mrr_at(ranked, rel, k=10):
    for i, c in enumerate(ranked[:k]):
        if c in rel:
            return 1 / (i + 1)
    return 0.0


def judged_fraction(ranked, judged, k=10):
    top = ranked[:k]
    return sum(c in judged for c in top) / len(top) if top else 0.0


def condensed(ranked, judged):
    js = set(judged)
    return [c for c in ranked if c in js]


def main():
    import argparse

    import numpy as np
    from scipy import stats

    from ..settings import GOLD_DIR
    from .graph_retrieval import build_graph_retrievers, load_store
    from .retrievers import build_all
    from .schemas import GoldQuery

    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="storytelling_with_data")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--baseline", default="minilm")
    a = ap.parse_args()
    gold = [GoldQuery.model_validate_json(l) for l in open(GOLD_DIR / "gold.jsonl", encoding="utf-8") if l.strip()]
    gold = [g for g in gold if g.relevance and (a.split == "all" or g.split == a.split)]
    R = build_all(a.pack)
    R.update(build_graph_retrievers(R[a.baseline], load_store(a.pack)))
    res = {}
    for name, r in R.items():
        jf, nd, mr, ndc, mrc = [], [], [], [], []
        for g in gold:
            ranked = [c for c, _ in r.search(g.query, 200)]
            jf.append(judged_fraction(ranked, g.judged))
            nd.append(ndcg_at(ranked, g.relevance))
            mr.append(mrr_at(ranked, g.relevance))
            cr = condensed(ranked, g.judged)
            ndc.append(ndcg_at(cr, g.relevance))
            mrc.append(mrr_at(cr, g.relevance))
        res[name] = {k: np.array(v) for k, v in dict(jf=jf, nd=nd, mr=mr, ndc=ndc, mrc=mrc).items()}
    print(f"split={a.split} n={len(gold)}  (judged@10 = proporsi top-10 yang pernah dinilai)\n")
    print(f"{'retriever':<14}{'judged@10':>11}{'ndcg@10':>10}{'ndcg@10 kond.':>15}{'mrr@10':>9}{'mrr@10 kond.':>14}")
    for n, d in res.items():
        print(f"{n:<14}{d['jf'].mean():>11.3f}{d['nd'].mean():>10.3f}{d['ndc'].mean():>15.3f}{d['mr'].mean():>9.3f}{d['mrc'].mean():>14.3f}")
    print(f"\nnDCG@10 terkondensasi vs '{a.baseline}' (Wilcoxon, p mentah; Holm di bawah):")
    names = [n for n in res if n != a.baseline]
    ps, ds = [], []
    for n in names:
        d = res[n]["ndc"] - res[a.baseline]["ndc"]
        ds.append(d)
        try:
            ps.append(float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
        except ValueError:
            ps.append(1.0)
    order = np.argsort(ps)
    adj, prev = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = prev
    for n, d, p, pa in zip(names, ds, ps, adj):
        print(f"  {n:<14} selisih={d.mean():+.3f} menang/kalah/seri={int((d > 0).sum())}/{int((d < 0).sum())}/{int((d == 0).sum())} p={p:.4f} p_Holm={pa:.4f}")


if __name__ == "__main__":
    main()