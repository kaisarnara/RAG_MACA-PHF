import json
import math
from types import SimpleNamespace

from maca_b.feedback.rating_agree import bootstrap_ci, read_ratings, weighted_kappa
from maca_b.feedback.rating_build import build_html, build_items, passages, to_display


def ch(no, text):
    return SimpleNamespace(chunk_id=f"p-p-{no:05d}", text=text, page_start=1, page_end=2, section="Bab")


BY = {"00001": ch(1, "word " * 200), "00002": ch(2, "short passage text")}


def row(system, q, text, ev):
    return {"system": system, "query_id": q, "lang": "en", "model": "m", "text": text, "evidence": ev}


def test_display_and_passages_truncate_like_the_model_saw():
    assert to_display("A [E1] b [E2].") == "A [S1] b [S2]."
    ps = passages("00001;00002", BY)
    assert [p["tag"] for p in ps] == ["S1", "S2"] and ps[0]["truncated"] and not ps[1]["truncated"]
    assert len(ps[0]["text"].split()) == 141 and ps[0]["text"].endswith("...")      # 140 kata + "..."
    assert passages("", BY) == []


def test_blinding_order_and_determinism():
    rows = {(s, q): row(s, q, f"reply {q} v{('B0b', 'B1').index(s)} [E1]", "00001" if s != "B0b" else "")
            for s in ("B0b", "B1") for q in ("N01", "N02", "N03")}
    queries = {"N01": "q1", "N02": "q2", "N03": "q3"}
    args = (rows, queries, BY, ["B0b", "B1"], ["N01", "N02", "N03"])
    b1, k1 = build_items(*args, seed=7)
    b2, k2 = build_items(*args, seed=7)
    assert b1 == b2 and k1 == k2 and len(b1) == 6
    blob = json.dumps(b1)
    assert "B0b" not in blob and "B1" not in blob and '"system"' not in blob and "[E1]" not in blob
    assert [k["item_id"] for k in k1] == [b["item_id"] for b in b1]
    sysmap = {k["item_id"]: k["system"] for k in k1}
    assert all(b["has_passages"] == (sysmap[b["item_id"]] != "B0b") for b in b1)
    b3, _ = build_items(*args, seed=8)
    assert [b["answer"] for b in b1] != [b["answer"] for b in b3]


def test_html_embeds_safely():
    blind = [{"item_id": "I001", "query": "x </script> y", "answer": "a [S1]", "passages": [], "has_passages": False}]
    html, bid = build_html(blind, "T")
    assert "x <\\/script> y" in html and html.count("</script>") == 2 and bid and "B0b" not in html


def test_weighted_kappa_known_values():
    assert weighted_kappa([0, 1, 2, 2, 1, 0], [0, 1, 2, 2, 1, 0]) == 1.0
    assert abs(weighted_kappa([0, 2, 0, 2], [2, 0, 2, 0]) - (-1.0)) < 1e-12
    assert math.isnan(weighted_kappa([1, 1, 1], [1, 1, 1]))            # tanpa variasi: tak terdefinisi
    a, b = [0, 1, 2, 2, 1, 0] * 5, [0, 1, 2, 1, 1, 0] * 5
    lo, hi = bootstrap_ci(a, b, n_boot=300, seed=1)
    assert lo <= hi and (lo, hi) == bootstrap_ci(a, b, n_boot=300, seed=1)


def test_read_ratings_handles_not_assessable(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text("item_id,rater,relevance,groundedness,comment,timestamp\nI001,R1,2,n,,t\nI002,R1,1,0,\"a,b\",t\n", encoding="utf-8-sig")
    r = read_ratings(p)
    assert r["I001"] == {"r": 2, "g": None} and r["I002"] == {"r": 1, "g": 0}