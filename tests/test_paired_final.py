from maca_b.feedback.paired_final import holm, load, mcnemar_exact, pair_table, wilson


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(4, 0) == 0.125 and mcnemar_exact(3, 0) == 0.25
    assert mcnemar_exact(5, 5) == 1.0
    assert abs(mcnemar_exact(9, 1) - 0.021484375) < 1e-12


def test_holm_and_wilson():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    lo, hi = wilson(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77
    assert wilson(0, 0)[0] != wilson(0, 0)[0]   # NaN


def test_pair_table_from_csv(tmp_path):
    p = tmp_path / "r.csv"
    rows = ["model,system,query_id,lang,grounded,cite_coverage"]
    for q, (b1, b2) in {"N01": (True, False), "N02": (True, False), "N03": (True, True), "N04": (False, False)}.items():
        rows += [f"m,B1,{q},en,{b1},0.5", f"m,B2,{q},en,{b2},"]
    p.write_text("\n".join(rows), encoding="utf-8")
    d = load(p, "m")
    t = pair_table(d, "en", ["B1", "B2"])[0]
    assert t["n"] == 4 and t["a_only"] == ["N01", "N02"] and t["b_only"] == [] and t["both"] == 1
    assert t["p"] == 0.5 and t["p_holm"] == 0.5
    assert d[("B2", "en")]["N01"][1] is None