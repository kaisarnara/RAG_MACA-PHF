import pytest

from maca_b.knowledge.build_gold_v2 import build_rows, collect
from maca_b.knowledge.pool_v2 import has_grades, make_pool, unique_contribution


class Fake:
    def __init__(self, ids):
        self.ids = ids

    def search(self, q, k):
        return [(c, 1.0) for c in self.ids[:k]]


INFO = {c: ("S", "1-1", "t") for c in "abcdef"}
Q = [{"query_id": "N1", "query": "q1"}, {"query_id": "N2", "query": "q2"}]


def test_pool_union_dedup_hidden_origin_and_deterministic():
    systems = {"s1": Fake(list("abc")), "s2": Fake(list("cde"))}
    rows, origin = make_pool(Q, systems, INFO, 3)
    n1 = [r["chunk_id"] for r in rows if r["query_id"] == "N1"]
    assert sorted(n1) == list("abcde") and len(n1) == 5
    assert all(set(r) == {"query_id", "query", "chunk_id", "section", "pages", "text", "grade"} for r in rows)
    assert all(r["grade"] == "" for r in rows)
    assert [o["systems"] for o in origin if o["query_id"] == "N1" and o["chunk_id"] == "c"] == ["s1;s2"]
    assert make_pool(Q, systems, INFO, 3)[0] == rows
    assert unique_contribution(origin) == {"s1": 4, "s2": 4}


def test_has_grades(tmp_path):
    p = tmp_path / "p.csv"
    assert not has_grades(p)
    p.write_text("query_id,grade\nN1,\n", encoding="utf-8")
    assert not has_grades(p)
    p.write_text("query_id,grade\nN1,2\n", encoding="utf-8")
    assert has_grades(p)


def test_build_rows_full_partial_and_missing():
    qrows = [{"query_id": f"N{i}", "query": "x", "lang": "en", "concepts": "A;B"} for i in range(1, 5)]
    pool = [
        {"query_id": "N1", "chunk_id": "a", "grade": "2"}, {"query_id": "N1", "chunk_id": "b", "grade": "0"},
        {"query_id": "N2", "chunk_id": "a", "grade": "1"}, {"query_id": "N2", "chunk_id": "b", "grade": "0"},
        {"query_id": "N3", "chunk_id": "a", "grade": "2"}, {"query_id": "N3", "chunk_id": "b", "grade": ""},
        {"query_id": "N4", "chunk_id": "a", "grade": ""},
    ]
    out, rep = build_rows(qrows, pool)
    assert [r["query_id"] for r in out] == ["N1", "N2"]
    assert out[0]["relevance"] == {"a": 2} and out[0]["judged"] == ["a", "b"] and out[0]["concepts"] == ["A", "B"]
    assert rep == {"partial": {"N3": 1}, "not_started": ["N4"], "no_grade2": ["N2"]}


def test_invalid_grade():
    with pytest.raises(ValueError):
        collect([{"query_id": "N1", "chunk_id": "a", "grade": "3"}])