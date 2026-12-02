"""Graph RAG (B2) dan Hybrid vektor+graf (B3) tanpa LLM dan tanpa Neo4j.

B2, tiga langkah yang bisa dijelaskan:
  1. Pemetaan query -> konsep (seed): retriever vektor mengambil `link_depth` chunk teratas; tiap chunk memberi suara
     1/(10+peringkat) kepada konsep yang mencakupnya. `n_seeds` konsep teratas jadi seed. Tanpa LLM, tanpa daftar alias.
  2. Ekspansi lewat graf: seed (bobot 1.0), prasyarat langsung, konsep terkait, dan contoh yang mengilustrasikan seed.
     Konsep yang dicapai lewat beberapa jalur memakai bobot terbesar.
  3. Pengumpulan chunk: semua chunk konsep hasil ekspansi, diurutkan menurut bobot konsep lalu peringkat vektor.
B3 = RRF(retriever vektor, B2) memakai RRFRetriever yang sama dengan hybrid vektor.
Semua bobot dikunci di GraphConfig; jangan di-tuning pada test set.
"""
from __future__ import annotations

from dataclasses import dataclass

from .graph import NetworkxGraphStore
from .hybrid import RRFRetriever, Searcher


@dataclass(frozen=True)
class GraphConfig:
    link_depth: int = 10        # chunk vektor teratas yang dipakai untuk memetakan konsep
    n_seeds: int = 2            # jumlah konsep seed
    w_seed: float = 1.0
    w_prereq: float = 0.5       # prasyarat langsung
    w_related: float = 0.5      # relasi RELATED_TO
    w_example: float = 0.4      # contoh yang mengilustrasikan seed
    dense_depth: int = 300      # kedalaman peringkat vektor untuk mengurutkan di dalam konsep
    vote_c: int = 10


class GraphRetriever:
    def __init__(self, name: str, base: Searcher, store: NetworkxGraphStore, cfg: GraphConfig = GraphConfig()):
        self.name, self.base, self.store, self.cfg = name, base, store, cfg

    # ---- langkah 1
    def seeds(self, query: str) -> list[tuple[str, float]]:
        votes: dict[str, float] = {}
        for rank, (cid, _) in enumerate(self.base.search(query, self.cfg.link_depth), start=1):
            for c in self.store.concepts_of_chunk(cid):
                votes[c] = votes.get(c, 0.0) + 1.0 / (self.cfg.vote_c + rank)
        order = sorted(votes, key=lambda c: (-votes[c], c))
        return [(c, votes[c]) for c in order[: self.cfg.n_seeds]]

    # ---- langkah 2
    def expand(self, seeds: list[str]) -> dict[str, tuple[float, str]]:
        """node (konsep atau contoh) -> (bobot, alasan)."""
        cfg, out = self.cfg, {}

        def put(node, w, why):
            if node not in out or w > out[node][0]:
                out[node] = (w, why)

        for s in seeds:
            put(s, cfg.w_seed, "seed")
        for s in seeds:
            for p in self.store.prerequisites(s, 1):
                put(p, cfg.w_prereq, f"prasyarat {s}")
            for r in self.store.related(s):
                put(r, cfg.w_related, f"terkait {s}")
            for e in self.store.examples_of(s):
                put(e, cfg.w_example, f"contoh {s}")
        return out

    # ---- langkah 3
    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        seeds = [c for c, _ in self.seeds(query)]
        if not seeds:
            return []
        nodes = self.expand(seeds)
        dense = {cid: r for r, (cid, _) in enumerate(self.base.search(query, self.cfg.dense_depth), start=1)}
        miss = self.cfg.dense_depth + 1
        best: dict[str, float] = {}
        for node, (w, _) in nodes.items():
            for cid in self.store.chunks_of(node):
                if w > best.get(cid, -1.0):
                    best[cid] = w
        order = sorted(best, key=lambda c: (-best[c], dense.get(c, miss), c))
        # bonus peringkat vektor < 0.01, jadi tidak pernah membalik urutan bobot (selisih bobot >= 0.1)
        return [(c, best[c] + 1.0 / (100 + dense.get(c, miss))) for c in order[:k]]

    def explain(self, query: str) -> dict:
        sd = self.seeds(query)
        nodes = self.expand([c for c, _ in sd])
        return {"seeds": sd, "ekspansi": {n: {"bobot": w, "alasan": why, "n_chunk": len(self.store.chunks_of(n))}
                                          for n, (w, why) in nodes.items()}}


def build_graph_retrievers(base: Searcher, store: NetworkxGraphStore, cfg: GraphConfig = GraphConfig(),
                           base_name: str = "minilm") -> dict:
    """Mengembalikan {'graph': B2, 'graph_hybrid': B3} di atas retriever vektor `base`."""
    g = GraphRetriever(f"graph[{base_name}]", base, store, cfg)
    h = RRFRetriever(f"graph_hybrid[{base_name}]", [base, g], k_rrf=60, depth=50)
    return {"graph": g, "graph_hybrid": h}


def load_store(pack: str):
    """Muat graph.json dan tolak bila indeks chunk berubah sejak graf dibangun."""
    import json

    from ..settings import INDEX_DIR, ROOT
    from .graph import from_json
    obj = json.loads((ROOT / "data" / "graph" / "graph.json").read_text(encoding="utf-8"))
    meta = json.loads((INDEX_DIR / pack / "meta.json").read_text(encoding="utf-8"))
    if obj["meta"]["chunks_sha"] != meta["chunks_sha"]:
        raise RuntimeError("graph.json dibangun dari indeks yang berbeda; jalankan ulang: python -m maca_b.knowledge.graph_build")
    return NetworkxGraphStore(from_json(obj))