from maca_b.knowledge.judged_coverage import condensed, judged_fraction, mrr_at, ndcg_at


def test_condensed_and_fraction():
    ranked = ["u1", "a", "u2", "b", "c"]
    judged = ["a", "b", "c", "z"]
    assert condensed(ranked, judged) == ["a", "b", "c"]
    assert judged_fraction(ranked, judged, 5) == 0.6
    assert judged_fraction([], judged) == 0.0


def test_condensed_never_lowers_scores():
    rel = {"a": 2, "b": 1}
    ranked = ["u1", "u2", "a", "b"]
    assert mrr_at(ranked, rel) == 1 / 3 and mrr_at(condensed(ranked, ["a", "b"]), rel) == 1.0
    assert ndcg_at(condensed(ranked, ["a", "b"]), rel) == 1.0 > ndcg_at(ranked, rel)