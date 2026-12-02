from maca_b.feedback.run_batch import FIELDS, append_row, categorize, done_keys, summarize


def row(system, qid, grounded, issues="", cites=1, support="1.0", lat=1.0, model="m"):
    return {"model": model, "system": system, "query_id": qid, "lang": "en", "action": "EXPLAIN_CONCEPT", "mode": "llm_ungated",
            "grounded": grounded, "n_citations": cites, "n_quotes": 0, "n_quotes_verified": 0, "support": support,
            "issues": issues, "attempts": 1, "latency_s": lat, "evidence": "00001", "text": "t, with comma\nand newline"}


def test_categorize():
    assert categorize("sitasi tidak valid: [E9]") == "invalid_citation"
    assert categorize("kutipan terlalu panjang (22 kata > 20)") == "quote_too_long"
    assert categorize('kutipan tidak ditemukan di bukti: "x"') == "quote_not_found"
    assert categorize("aksi ini wajib punya minimal satu sitasi valid") == "no_citation"
    assert categorize("tidak ada bukti (retrieval kosong...)") == "no_evidence"
    assert categorize("dukungan leksikal rendah (0/1 kalimat bersitasi)") == "low_support"
    assert categorize("lain") == "other"


def test_append_resume_and_roundtrip(tmp_path):
    p = tmp_path / "r.csv"
    assert done_keys(p, "m") == set()
    append_row(p, row("B1", "N01", True))
    append_row(p, row("B0", "N01", False, "no_evidence;no_citation", cites=0, support=""))
    append_row(p, row("B1", "N02", True, model="other"))
    assert done_keys(p, "m") == {("B1", "N01"), ("B0", "N01")} and done_keys(p, "other") == {("B1", "N02")}
    text = p.read_text(encoding="utf-8-sig")
    assert text.count("\ufeff") == 0 and text.splitlines()[0].split(",") == FIELDS


def test_summarize():
    rows = [row("B1", "N01", "True"), row("B1", "N02", "False", "low_support", support="0.0", lat=3.0),
            row("B0", "N01", "False", "no_evidence;no_citation", cites=0, support="")]
    s = summarize(rows)
    assert s["B1"]["n"] == 2 and s["B1"]["grounded"] == 0.5 and s["B1"]["mean_latency_s"] == 2.0
    assert s["B1"]["mean_support"] == 0.5 and s["B1"]["issues"] == {"low_support": 1}
    assert s["B0"]["mean_support"] is None and s["B0"]["issues"] == {"no_evidence": 1, "no_citation": 1}

def test_summarize_by_lang_separates_languages():
    a = row("B1", "N01", "True"); b = row("B1", "N02", "True"); b["lang"] = "id"
    s = summarize([a, b], by_lang=True)
    assert set(s) == {"B1/en", "B1/id"} and s["B1/en"]["n"] == 1