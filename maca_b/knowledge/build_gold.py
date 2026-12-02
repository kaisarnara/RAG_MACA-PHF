"""Gabungkan queries.csv + pool yang sudah dinilai -> datasets/gold/gold.jsonl"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

from ..settings import GOLD_DIR, INDEX_DIR, POOL_DIR
from .schemas import ACTIONS, GoldQuery

ap = argparse.ArgumentParser()
ap.add_argument("--pack", default="storytelling_with_data")
ap.add_argument("--queries", default=str(GOLD_DIR / "queries.csv"))
ap.add_argument("--pool", default=str(POOL_DIR / "pool_A_labeled.xlsx"))
a = ap.parse_args()

with open(a.queries, encoding="utf-8-sig", newline="") as f:
    qrows = {r["query_id"]: r for r in csv.DictReader(f)}


def _read_pool(path):
    if str(path).lower().endswith(".xlsx"):
        from openpyxl import load_workbook
        ws = load_workbook(path, read_only=True, data_only=True).active
        it = ws.iter_rows(values_only=True)
        header = [str(h).strip().lower() for h in next(it)]
        rows = []
        for row in it:
            r = dict(zip(header, row))
            if not r.get("query_id"):
                continue
            v = r.get("grade")
            if v is None:
                r["grade"] = ""
            elif isinstance(v, (int, float)) and float(v).is_integer():
                r["grade"] = str(int(v))
            else:
                r["grade"] = str(v).strip()
            rows.append(r)
        return rows
    text = open(path, encoding="utf-8-sig", newline="").read()
    rows = list(csv.DictReader(text.splitlines(), delimiter=","))
    clean = []
    for r in rows:
        r = {(k or "").strip().strip(";").strip().lower(): v for k, v in r.items() if k}
        clean.append(r)
    if clean and "grade" not in clean[0]:
        raise SystemExit(f"Kolom 'grade' tidak ditemukan. Kolom terbaca: {list(clean[0].keys())}")
    return clean


pool_rows = _read_pool(a.pool)
total = defaultdict(int)
for r in pool_rows:
    total[r["query_id"]] += 1

judged, rel = defaultdict(list), defaultdict(dict)
for r in pool_rows:
    g = (r["grade"] or "").strip().strip(";").strip().replace(",", ".")
    if g in {"0.0", "1.0", "2.0"}:
        g = g[0]
    if g == "":
        continue  # belum dinilai
    if g not in {"0", "1", "2"}:
        raise ValueError(f"Grade tidak valid {g!r} pada {r['query_id']}/{r['chunk_id']}")
    judged[r["query_id"]].append(r["chunk_id"])
    if g != "0":
        rel[r["query_id"]][r["chunk_id"]] = int(g)

meta = json.loads((INDEX_DIR / a.pack / "meta.json").read_text(encoding="utf-8"))
out, no_rel, skipped, incomplete = [], [], [], []
for qid, r in qrows.items():
    if qid not in judged:
        skipped.append(qid)
        continue
    if len(judged[qid]) < total[qid]:
        incomplete.append(f"{qid} ({len(judged[qid])}/{total[qid]})")
        continue
    act = (r.get("expected_action") or "").strip() or None
    if act and act not in ACTIONS:
        raise ValueError(f"expected_action tidak dikenal: {act}")
    if r["split"] not in {"dev", "test"}:
        raise ValueError(f"split harus dev/test: {qid}")
    gq = GoldQuery(
        query_id=qid, query=r["query"], lang=r["lang"],
        concepts=[c.strip() for c in r["concepts"].split(";") if c.strip()],
        expected_action=act, split=r["split"], relevance=rel[qid], judged=judged[qid],
    )
    if not gq.relevance:
        no_rel.append(qid)
    out.append(gq)

GOLD_DIR.mkdir(parents=True, exist_ok=True)
(GOLD_DIR / "gold.jsonl").write_text("\n".join(g.model_dump_json() for g in out) + "\n", encoding="utf-8")
(GOLD_DIR / "gold_meta.json").write_text(json.dumps({"pack": a.pack, "chunks_sha": meta["chunks_sha"]}, indent=2), encoding="utf-8")
print(f"{len(out)} query masuk gold; {len(skipped)} belum dinilai sama sekali; {len(no_rel)} tanpa chunk relevan: {no_rel}")
print(f"belum lengkap dinilai (dikeluarkan dari gold): {incomplete}")