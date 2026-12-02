import copy

from maca_b.knowledge.graph import GraphSpec, NetworkxGraphStore, build_graph
from maca_b.knowledge.graph_retrieval import GraphConfig, GraphRetriever, build_graph_retrievers
from maca_b.knowledge.schemas import Chunk


def mk(no, section="S"):
    return Chunk(chunk_id=f"pack-pack-{no:05d}", pack="pack", source_file="f", section=section,
                 page_start=1, page_end=1, text="x", n_words=1)


CHUNKS = [mk(n) for n in range(10, 41)]
SPEC = {
    "version": 0, "pack": "pack",
    "chapters": {"CH_A": [10, 24], "CH_B": [25, 40]},
    "concepts": {"A": {"ranges": [[20, 24]]}, "B": {"ranges": [[30, 35]]},
                 "C": {"ranges": [[26, 29], [36, 38]]}, "D": {"ranges": [[11, 12]]}},
    "examples": {"EX": {"ranges": [[39, 40]], "illustrates": ["B"]}},
    "relations": {"prerequisite": [["A", "B"], ["B", "C"]], "related": [["A", "C"]]},
}


def store():
    return NetworkxGraphStore(build_graph(GraphSpec.model_validate(copy.deepcopy(SPEC)), CHUNKS)[0])


def cid(n):
    return f"pack-pack-{n:05d}"


class FakeBase:
    def __init__(self, nos):
        self.ids = [cid(n) for n in nos]

    def search(self, q, k):
        return [(c, 1.0 - i * 0.01) for i, c in enumerate(self.ids[:k])]


def test_seed_votes_and_n_seeds():
    r = GraphRetriever("g", FakeBase([31, 32, 21]), store())
    assert [c for c, _ in r.seeds("q")] == ["B", "A"]
    r1 = GraphRetriever("g", FakeBase([31, 32, 21]), store(), GraphConfig(n_seeds=1))
    assert [c for c, _ in r1.seeds("q")] == ["B"]


def test_expand_weights():
    r = GraphRetriever("g", FakeBase([31]), store(), GraphConfig(n_seeds=1))
    e = r.expand(["B"])
    assert e == {"B": (1.0, "seed"), "A": (0.5, "prasyarat B"), "EX": (0.4, "contoh B")}   # C = dependen, tidak ikut


def test_expand_takes_max_weight():
    r = GraphRetriever("g", FakeBase([31]), store())
    e = r.expand(["A", "C"])           # C: seed (1.0) walau juga terkait A (0.5)
    assert e["C"][0] == 1.0 and e["A"][0] == 1.0 and e["B"][0] == 0.5


def test_search_order_and_scores():
    r = GraphRetriever("g", FakeBase([32, 31, 33]), store(), GraphConfig(n_seeds=1))
    res = r.search("q", 50)
    ids = [c for c, _ in res]
    assert ids[:3] == [cid(32), cid(31), cid(33)]                 # seed: urut peringkat vektor
    assert ids[3:6] == [cid(30), cid(34), cid(35)]                # sisanya: urut chunk_id
    assert set(ids[6:11]) == {cid(n) for n in range(20, 25)}      # prasyarat A
    assert ids[11:] == [cid(39), cid(40)]                         # contoh
    sc = [s for _, s in res]
    assert sc == sorted(sc, reverse=True) and len(ids) == 13 == len(set(ids))
    assert [c for c, _ in r.search("q", 4)] == ids[:4]


def test_no_seed_returns_empty():
    r = GraphRetriever("g", FakeBase([15, 10]), store())          # chunk di luar semua konsep
    assert r.search("q", 5) == [] and r.explain("q")["seeds"] == []


def test_hybrid_fuses_and_falls_back_to_base():
    base = FakeBase([15, 32, 31])
    rets = build_graph_retrievers(base, store(), GraphConfig(n_seeds=1))
    h = [c for c, _ in rets["graph_hybrid"].search("q", 5)]
    assert h[0] == cid(32) and cid(15) in h and cid(30) in h      # dasar + graf sama-sama tampil
    none = build_graph_retrievers(FakeBase([15, 10]), store())["graph_hybrid"].search("q", 5)
    assert [c for c, _ in none] == [cid(15), cid(10)]             # graf kosong -> mengikuti dasar


def test_explain_structure():
    ex = GraphRetriever("g", FakeBase([31]), store(), GraphConfig(n_seeds=1)).explain("q")
    assert ex["seeds"][0][0] == "B" and ex["ekspansi"]["A"]["n_chunk"] == 5