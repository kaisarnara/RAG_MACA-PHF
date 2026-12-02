"""Diagnosis pemeriksa: mengapa sebuah kalimat bersitasi dianggap kurang didukung bukti?
Per kalimat ditampilkan: sitasi, kata isi, porsi yang ada di chunk, dan kata yang TIDAK ada (tanpa stemming:
"removing" tidak sama dengan "removed"). Ini alat baca, tidak mengubah apa pun.

  python -m maca_b.feedback.explain_check --chunk 00198 --text "The example in [E1] shows removing gridlines."
  python -m maca_b.feedback.explain_check --csv data\\results\\feedback_runs.csv --system B1 --limit 6
"""
from __future__ import annotations

import argparse
import csv
import re
import sys

from .grounding import CITE_RE, Evidence, check, content_tokens, tokens


def analyze(text: str, evidence: list[Evidence], sentence_threshold: float = 0.5) -> list[dict]:
    by_n = {e.eid: e for e in evidence}
    toks = {e.eid: set(tokens(e.text)) for e in evidence}
    out = []
    for s in [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]:
        raw = [int(x) for x in CITE_RE.findall(s)]
        sc = [c for c in raw if c in by_n]
        ct = content_tokens(CITE_RE.sub(" ", s))
        row = {"sentence": s, "cites": raw, "content": ct, "counted": bool(sc and ct)}
        if row["counted"]:
            ev = set(t for c in sc for t in toks[c])
            miss = [t for t in ct if t not in ev]
            row.update(overlap=1 - len(miss) / len(ct), missing=miss, supported=(1 - len(miss) / len(ct)) >= sentence_threshold)
        out.append(row)
    return out


def show(text: str, evidence: list[Evidence]):
    rep = check(text, evidence, "EXPLAIN_CONCEPT")
    print("teks   :", text)
    print("sitasi valid:", rep.n_citations, "| tidak valid:", rep.n_invalid_citations, "| masalah:", rep.issues)
    for r in analyze(text, evidence):
        if r["counted"]:
            print(f"  - dihitung, overlap={r['overlap']:.2f} {'OK' if r['supported'] else 'KURANG'} | kata tak ada di chunk: {r['missing']}")
        else:
            print(f"  - tidak dihitung (sitasi={r['cites']}, kata isi={len(r['content'])}): {r['sentence'][:70]}")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="storytelling_with_data")
    ap.add_argument("--chunk", default=None, help="nomor chunk (mis. 00198); E1 = chunk ini")
    ap.add_argument("--text", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--system", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=6)
    a = ap.parse_args()
    from ..knowledge.retrievers import load_chunks
    chunks, _ = load_chunks(a.pack)
    by_suffix = {c.chunk_id[-5:]: c for c in chunks}

    def ev_from(nums):
        return [Evidence(i, by_suffix[n].chunk_id, by_suffix[n].section or "", f"{by_suffix[n].page_start}-{by_suffix[n].page_end}",
                         by_suffix[n].text) for i, n in enumerate(nums, start=1) if n in by_suffix]

    if a.csv:
        k = 0
        with open(a.csv, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if (a.system and r["system"] != a.system) or (a.model and r["model"] != a.model):
                    continue
                k += 1
                print(f"\n=== {r['model']} {r['system']} {r['query_id']} mode={r['mode']} bukti={r['evidence']}")
                show(r["text"], ev_from([x for x in r["evidence"].split(";") if x]))
                if k >= a.limit:
                    break
    elif a.chunk and a.text:
        show(a.text, ev_from([a.chunk]))
    else:
        raise SystemExit("pakai --chunk dan --text, atau --csv")


if __name__ == "__main__":
    main()