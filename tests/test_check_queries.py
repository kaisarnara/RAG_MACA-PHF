from maca_b.knowledge.check_queries import check, jaccard

C = {"A", "B", "C"}


def row(i, q, lang="en", c="A"):
    return {"query_id": i, "query": q, "lang": lang, "concepts": c}


def test_ok_and_uncovered():
    r = check([row("N1", "what is alpha"), row("N2", "apa itu beta", "id", "B;A")], C, [])
    assert not r["problems"] and r["uncovered"] == ["C"] and r["n_multi"] == 1 and r["langs"] == {"en": 1, "id": 1}


def test_problems():
    r = check([row("N1", "q one"), row("N1", "q two", "fr", "Z"), row("N3", " ", "en", "")], C, [])
    t = " | ".join(r["problems"])
    assert "ganda" in t and "lang harus" in t and "tidak ada di graf: Z" in t and "konsep kosong" in t and "query kosong" in t


def test_similarity_warnings():
    assert jaccard("why bar charts start at zero", "why bar charts start at zero") == 1.0
    r = check([row("N1", "why must bar charts start at zero"), row("N2", "why must bar charts start at zero?")],
              C, ["why must bar charts start at zero"])
    assert len(r["warns"]) == 3