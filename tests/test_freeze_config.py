import hashlib

from maca_b.feedback.freeze_config import diff, hash_files, sha256_file


def test_hash_and_diff(tmp_path):
    a = tmp_path / "a.txt"
    a.write_text("satu", encoding="utf-8")
    assert sha256_file(a) == hashlib.sha256(b"satu").hexdigest() and sha256_file(tmp_path / "none") is None
    h1 = hash_files({"a": a, "x": tmp_path / "none"})
    assert h1["x"] is None and diff(h1, hash_files({"a": a, "x": tmp_path / "none"})) == []
    a.write_text("dua", encoding="utf-8")
    d = diff(h1, hash_files({"a": a, "x": tmp_path / "none"}))
    assert len(d) == 1 and d[0].startswith("a:")