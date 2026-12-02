import numpy as np
import pytest

from maca_b.knowledge.compare_pair import load_pair, paired_ci


def test_paired_ci_covers_mean_and_is_deterministic():
    d = np.array([0.3, 0.0, 0.3, -0.3, 0.3, 0.0, 0.3, 0.3])
    m, lo, hi = paired_ci(d)
    assert lo <= m <= hi and (m, lo, hi) == paired_ci(d)
    assert paired_ci(np.zeros(5)) == (0.0, 0.0, 0.0)


def test_load_pair(tmp_path):
    p = tmp_path / "pq.csv"
    p.write_text("retriever,query_id,lang,split,p@3\n" + "\n".join(
        f"{r},N{i},{'en' if i % 2 else 'id'},test,{v}" for r, vals in (("a", [1, 0, 1]), ("b", [0, 0, 1]))
        for i, v in enumerate(vals, 1)), encoding="utf-8")
    ids, x, y, langs = load_pair(p, "a", "b", "p@3")
    assert ids == ["N1", "N2", "N3"] and list(x - y) == [1, 0, 0] and langs == ["en", "id", "en"]
    with pytest.raises(ValueError, match="metrik"):
        load_pair(p, "a", "b", "zzz")
    with pytest.raises(ValueError, match="tidak ditemukan"):
        load_pair(p, "a", "nope", "p@3")