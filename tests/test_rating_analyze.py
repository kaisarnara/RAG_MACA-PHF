import math

from maca_b.feedback.rating_analyze import holm, run, wilcoxon_exact


def test_wilcoxon_exact_known_values():
    assert abs(wilcoxon_exact([1, 2, 3, 4, 5]) - 2 / 32) < 1e-12
    assert abs(wilcoxon_exact([1, -2, 3]) - 0.75) < 1e-12
    assert wilcoxon_exact([0, 0, 0]) == 1.0
    assert abs(wilcoxon_exact([1, 1, 1]) - 0.25) < 1e-12          # seri: tiga selisih sama, semua positif -> 2/8


def test_holm_monotone_and_known():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06] or all(
        abs(x - y) < 1e-12 for x, y in zip(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]))


def mk(q, s, r, g=None, lang="en"):
    return {"q": q, "s": s, "lang": lang, "r": r, "g": g}


def test_run_pairs_by_query_and_skips_b0b_groundedness():
    rows = []
    for q in ("N01", "N02", "N03"):
        rows += [mk(q, "B0b", 1), mk(q, "B1", 2, 2), mk(q, "B2", 2, 1), mk(q, "B3", 2, 1)]
    desc, tests = run(rows)
    t = next(x for x in tests if x["metric"] == "relevance" and x["scope"] == "semua" and (x["A"], x["B"]) == ("B1", "B0b"))
    assert t["n_pairs"] == 3 and t["A_gt_B"] == 3 and abs(t["p"] - 0.25) < 1e-12
    g0 = next(x for x in desc if x["metric"] == "groundedness" and x["scope"] == "semua" and x["system"] == "B0b")
    assert g0["n"] == 0
    tg = next(x for x in tests if x["metric"] == "groundedness" and x["scope"] == "semua" and (x["A"], x["B"]) == ("B2", "B1"))
    assert tg["A_lt_B"] == 3 and math.isclose(tg["mean_diff"], -1.0)