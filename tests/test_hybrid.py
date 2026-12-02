import pytest

from maca_b.knowledge.hybrid import RRFRetriever, RerankRetriever
from maca_b.knowledge.schemas import Chunk


class Fake:
    def __init__(self, ids):
        self.ids = ids
        self.calls = []

    def search(self, q, k):
        self.calls.append(k)
        return [(c, 1.0 / (i + 1)) for i, c in enumerate(self.ids[:k])]


def test_rrf_formula_and_order():
    a, b = Fake(["x", "y", "z"]), Fake(["y", "x", "w"])
    r = RRFRetriever("t", [a, b], k_rrf=60, depth=10)
    res = dict(r.search("q", 10))
    assert res["x"] == pytest.approx(1 / 61 + 1 / 62)
    assert res["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert res["z"] == pytest.approx(1 / 63) and res["w"] == pytest.approx(1 / 63)
    order = [c for c, _ in r.search("q", 10)]
    assert order[:2] == ["x", "y"]            # seri x,y: x lebih dulu muncul di anggota pertama
    assert order[2:] == ["z", "w"]            # seri z,w: z lebih dulu (anggota pertama)


def test_rrf_depth_k_and_determinism():
    a = Fake(list("abcdef"))
    r = RRFRetriever("t", [a], depth=3)
    assert [c for c, _ in r.search("q", 10)] == ["a", "b", "c"]
    assert a.calls == [3]
    assert r.search("q", 2) == r.search("q", 2) and len(r.search("q", 2)) == 2


def test_rrf_rewards_agreement():
    a, b = Fake(["p", "q", "r"]), Fake(["s", "q", "t"])
    assert RRFRetriever("t", [a, b]).search("x", 1)[0][0] == "q"


def test_rrf_requires_members():
    with pytest.raises(ValueError):
        RRFRetriever("t", [])


def mk(cid, text):
    return Chunk(chunk_id=cid, pack="p", source_file="f", section="s", page_start=1, page_end=1, text=text, n_words=1)


def test_rerank_reorders_and_limits():
    chunks = [mk("a", "alpha"), mk("b", "beta"), mk("c", "gamma")]
    base = Fake(["a", "b", "c"])
    scorer = lambda q, ps: [{"alpha": 0.1, "beta": 0.9, "gamma": 0.5}[p] for p in ps]
    r = RerankRetriever("rr", base, chunks, scorer, depth=3)
    assert [c for c, _ in r.search("q", 2)] == ["b", "c"]


def test_rerank_ties_keep_base_order_and_checks_length():
    chunks = [mk("a", "x"), mk("b", "y")]
    base = Fake(["a", "b"])
    assert [c for c, _ in RerankRetriever("rr", base, chunks, lambda q, ps: [0.5, 0.5]).search("q", 2)] == ["a", "b"]
    with pytest.raises(ValueError):
        RerankRetriever("rr", base, chunks, lambda q, ps: [0.5]).search("q", 2)


def test_rerank_depth_at_least_k():
    chunks = [mk(c, c) for c in "abcde"]
    base = Fake(list("abcde"))
    RerankRetriever("rr", base, chunks, lambda q, ps: [0.0] * len(ps), depth=2).search("q", 4)
    assert base.calls == [4]