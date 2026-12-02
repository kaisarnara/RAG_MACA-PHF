import pytest

from maca_b.feedback.rating_split import num, span, split


def r(i, ts=""):
    return {"item_id": f"I{i:03d}", "relevance": "1", "groundedness": "1", "timestamp": ts}


def test_split_by_id_and_duplicates():
    rows = [r(5), r(41), r(40), r(2), r(5)]
    h, o, dup = split(rows, 40)
    assert [x["item_id"] for x in h] == ["I002", "I005", "I040"] and [x["item_id"] for x in o] == ["I041"] and dup == [5]


def test_bad_id_and_span():
    with pytest.raises(SystemExit):
        num("X1")
    assert span([r(1, "2026-01-01"), r(2, ""), r(3, "2026-01-02")]) == ("2026-01-01", "2026-01-02", 2)
    assert span([r(1)]) == ("-", "-", 0)