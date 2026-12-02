"""Memisahkan berkas penilaian gabungan menjadi himpunan manusia (I001..I0NN) dan sisanya (penilai AI), dengan pemeriksaan.

  python -m maca_b.feedback.rating_split --src data\\rating\\ratings_nara.csv --n-human 40 --outdir data\\rating ^
      --human-name nara --ai-name chatgpt

Keluaran: ratings_<human>_human.csv dan ratings_<ai>_partial.csv. Tidak menimpa berkas yang ada.
Kolom `rater` diisi ulang sesuai nama. Skrip hanya memisahkan; ia tidak mengubah nilai.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

OUT_FIELDS = ["item_id", "rater", "relevance", "groundedness", "comment", "timestamp"]
ID_RE = re.compile(r"^I(\d{3})$")


def num(item_id: str) -> int:
    m = ID_RE.match((item_id or "").strip())
    if not m:
        raise SystemExit(f"item_id tidak dikenal: {item_id!r} (harus berbentuk I001)")
    return int(m.group(1))


def split(rows: list[dict], n_human: int):
    seen, dup = {}, []
    for r in rows:
        k = num(r["item_id"])
        if k in seen:
            dup.append(k)
        seen[k] = r
    human = [seen[k] for k in sorted(seen) if k <= n_human]
    other = [seen[k] for k in sorted(seen) if k > n_human]
    return human, other, sorted(set(dup))


def span(rows):
    ts = sorted(r.get("timestamp", "") or "" for r in rows)
    ts = [t for t in ts if t]
    return (ts[0], ts[-1], len(ts)) if ts else ("-", "-", 0)


def write(path: Path, rows, name):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({"item_id": r["item_id"].strip(), "rater": name, "relevance": r.get("relevance", ""),
                        "groundedness": r.get("groundedness", ""), "comment": r.get("comment", ""),
                        "timestamp": r.get("timestamp", "")})


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--n-human", type=int, default=40)
    ap.add_argument("--outdir", default="data/rating")
    ap.add_argument("--human-name", default="nara")
    ap.add_argument("--ai-name", default="chatgpt")
    a = ap.parse_args()
    with open(a.src, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"item_id", "relevance", "groundedness"}
    if not rows or not need <= set(rows[0]):
        raise SystemExit(f"kolom wajib tidak lengkap; ada: {list(rows[0]) if rows else 'kosong'}")
    human, other, dup = split(rows, a.n_human)
    info = Path(a.outdir) / "build_info.json"
    total = json.loads(info.read_text(encoding="utf-8"))["n_items"] if info.exists() else None
    ids = {num(r["item_id"]) for r in rows}
    print(f"baris: {len(rows)} | item unik: {len(ids)} | manusia (<= I{a.n_human:03d}): {len(human)} | sisanya: {len(other)}")
    if dup:
        print(f"PERINGATAN: item ganda (baris terakhir dipakai): {['I%03d' % d for d in dup]}")
    if total:
        miss = [f"I{i:03d}" for i in range(1, total + 1) if i not in ids]
        print(f"item yang belum ada nilainya ({len(miss)} dari {total}): {miss[:15]}{' ...' if len(miss) > 15 else ''}")
    for nm, grp in (("manusia", human), ("sisanya", other)):
        lo, hi, n = span(grp)
        print(f"cap waktu {nm}: terisi {n}/{len(grp)}, dari {lo} sampai {hi}")
    bad = [r["item_id"] for r in rows if (r.get("relevance") or "").strip() not in ("0", "1", "2")]
    badg = [r["item_id"] for r in rows if (r.get("groundedness") or "").strip() not in ("0", "1", "2", "n", "")]
    if bad or badg:
        print(f"PERINGATAN nilai di luar skala: relevansi {bad[:10]}, groundedness {badg[:10]}")
    out = Path(a.outdir)
    p1, p2 = out / f"ratings_{a.human_name}_human.csv", out / f"ratings_{a.ai_name}_partial.csv"
    if p1.exists() or p2.exists():
        raise SystemExit("keluaran sudah ada; hapus manual bila memang ingin mengulang")
    write(p1, human, a.human_name)
    write(p2, other, a.ai_name)
    print(f"ditulis: {p1}\nditulis: {p2}")


if __name__ == "__main__":
    main()