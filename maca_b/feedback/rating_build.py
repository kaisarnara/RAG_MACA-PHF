"""Membangun lembar penilaian BUTA untuk penilai ahli (satu berkas HTML mandiri, tanpa instalasi) dari hasil run akhir.

  python -m maca_b.feedback.rating_build --csv data\\results\\final_7b.csv --queries datasets\\gold_v2\\queries_v2.csv ^
      --model ollama:qwen2.5:7b-instruct --systems B0b,B1,B2,B3 --outdir data\\rating

Keluaran di --outdir:
  rating_form.html  : berikan ke penilai (tidak memuat nama sistem/model; urutan jawaban diacak dan ID item tidak bocor)
  items_key.csv     : KUNCI rahasia (item_id -> query_id, system, lang, model). Jangan diberikan ke penilai.
  build_info.json   : parameter, benih acak, hash masukan (untuk laporan)
Tidak menimpa berkas yang sudah ada (agar urutan tidak berubah setelah penilaian dimulai).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from .prompt import truncate_words

CITE = re.compile(r"\[E(\d+)\]")
KEY_FIELDS = ["item_id", "query_id", "system", "lang", "model"]


def to_display(text: str) -> str:
    return CITE.sub(lambda m: f"[S{m.group(1)}]", text or "")


def passages(evidence_field: str, by_suffix: dict, max_words: int = 140) -> list[dict]:
    out = []
    for i, n in enumerate([x for x in (evidence_field or "").split(";") if x], start=1):
        ch = by_suffix[n]          # KeyError bila chunk tak ada: lebih baik gagal daripada diam-diam melewatkan
        full = " ".join(ch.text.split())
        out.append({"tag": f"S{i}", "pages": f"{ch.page_start}-{ch.page_end}", "section": ch.section or "",
                    "text": truncate_words(full, max_words), "truncated": len(full.split()) > max_words})
    return out


def read_rows(path, model: str | None, systems: list[str]) -> dict:
    rows = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if (model and r["model"] != model) or r["system"] not in systems:
                continue
            rows[(r["system"], r["query_id"])] = r
    return rows


def build_items(rows: dict, queries: dict, by_suffix: dict, systems: list[str], qids: list[str], seed: int):
    items = []
    for q in qids:
        for s in systems:
            r = rows.get((s, q))
            if r is None:
                raise SystemExit(f"hasil untuk sistem {s}, query {q} tidak ada di berkas hasil")
            ps = passages(r["evidence"], by_suffix)
            items.append({"query_id": q, "system": s, "lang": r["lang"], "model": r["model"],
                          "query": queries[q], "answer": to_display(r["text"]), "passages": ps, "has_passages": bool(ps)})
    items.sort(key=lambda x: (x["query_id"], x["system"]))
    random.Random(seed).shuffle(items)
    blind, key = [], []
    for i, it in enumerate(items, start=1):
        iid = f"I{i:03d}"
        blind.append({"item_id": iid, "query": it["query"], "answer": it["answer"], "passages": it["passages"],
                      "has_passages": it["has_passages"]})
        key.append({"item_id": iid, "query_id": it["query_id"], "system": it["system"], "lang": it["lang"], "model": it["model"]})
    return blind, key


HTML = r"""<!doctype html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#fafaf8;--fg:#1c1c1a;--mut:#6b6b66;--card:#fff;--line:#d9d8d2;--acc:#1f5fbf;--ok:#1a7f4b;--mark:#ffe9a8}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ecebe6;--mut:#a3a29b;--card:#1f1f1c;--line:#3a3a35;--acc:#7aa7f0;--ok:#5fcf93;--mark:#5a4a12}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,"Segoe UI",sans-serif}
main{max-width:900px;margin:0 auto;padding:16px}
h1{font-size:1.15rem;margin:0 0 4px}.mut{color:var(--mut);font-size:.9rem}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}
.lbl{font-size:.78rem;letter-spacing:.04em;text-transform:uppercase;color:var(--mut);margin:8px 0 4px}
.q{font-size:1.05rem;font-weight:600}.ans{white-space:pre-wrap}.ans mark{background:var(--mark);color:inherit;padding:0 2px;border-radius:3px}
.p{border-left:3px solid var(--line);padding:4px 10px;margin:8px 0;font-size:.93rem}.p b{color:var(--acc)}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden}.bar i{display:block;height:100%;background:var(--ok);width:0}
.row{display:flex;flex-wrap:wrap;gap:8px 18px;margin:6px 0}label.o{display:flex;align-items:center;gap:6px;cursor:pointer}
button{font:inherit;padding:8px 14px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.pri{background:var(--acc);color:#fff;border-color:var(--acc)}button:disabled{opacity:.45;cursor:default}
input[type=text],textarea{font:inherit;width:100%;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg)}
details{margin:8px 0}summary{cursor:pointer;color:var(--acc)}.na{color:var(--mut);font-style:italic}
</style></head><body><main>
<h1>__TITLE__</h1>
<div class="mut">Nilai setiap jawaban sistem untuk pertanyaan mahasiswa. Pekerjaan tersimpan otomatis di peramban ini; <b>unduh CSV secara berkala</b> dan kirim ke peneliti setelah selesai.</div>
<div class="card"><div class="row"><label>Kode/nama penilai: <input type="text" id="rater" style="width:220px"></label>
<button id="dl" class="pri">Unduh hasil (CSV)</button></div>
<div class="mut" id="prog"></div><div class="bar"><i id="barfill"></i></div></div>
<details class="card"><summary>Panduan penilaian (klik untuk membuka)</summary>
<p><b>Relevansi</b> (0 sampai 2): apakah jawaban menjawab pertanyaan mahasiswa dan berguna baginya?<br>
<b>2</b> = menjawab langsung dan berguna; <b>1</b> = menjawab sebagian, terlalu umum, atau ada bagian yang menyimpang; <b>0</b> = tidak menjawab atau salah arah.</p>
<p><b>Groundedness</b> (0 sampai 2): apakah klaim dalam jawaban didukung oleh <i>bagian buku</i> yang ditunjuk tag [S#]?<br>
<b>2</b> = semua klaim bersitasi didukung bagian yang ditunjuk; <b>1</b> = sebagian didukung, atau ada klaim tambahan di luar bagian itu, atau nomor sitasi keliru; <b>0</b> = klaim utama tidak didukung atau bertentangan dengan bagian buku.<br>
Bila jawaban tidak disertai bagian buku, kotak ini terisi otomatis "tidak dapat dinilai".</p>
<p>Nilai berdasarkan isi, bukan gaya bahasa. Jangan menebak sistem mana yang menghasilkan jawaban; nilai tiap jawaban terpisah. Bagian buku dipotong pada 140 kata, sama dengan yang dilihat sistem.</p></details>
<div id="item"></div>
<div class="row"><button id="prev">&larr; Sebelumnya</button><button id="next" class="pri">Berikutnya &rarr;</button><button id="jump">Ke yang belum dinilai</button></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const KEY='rating-'+D.build_id;
let S={rater:'',idx:0,ratings:{}};
try{const t=localStorage.getItem(KEY);if(t)S=Object.assign(S,JSON.parse(t));}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(S));}catch(e){}}
const $=id=>document.getElementById(id);
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
function done(it){const r=S.ratings[it.item_id];return !!r&&r.r!==undefined&&r.r!==''&&r.g!==undefined&&r.g!=='';}
function progress(){const n=D.items.filter(done).length;$('prog').textContent=n+' dari '+D.items.length+' jawaban sudah dinilai';$('barfill').style.width=(100*n/D.items.length)+'%';}
function radio(name,v,t,checked){const l=el('label','o');const i=document.createElement('input');i.type='radio';i.name=name;i.value=v;i.checked=!!checked;
  i.onchange=()=>set(D.items[S.idx],name,v);l.appendChild(i);l.appendChild(document.createTextNode(t));return l;}
function set(it,k,v){const r=S.ratings[it.item_id]||{};r[k]=v;r.ts=new Date().toISOString();S.ratings[it.item_id]=r;save();progress();}
function render(){
  const it=D.items[S.idx];const box=$('item');box.textContent='';
  const c=el('div','card');
  c.appendChild(el('div','lbl','Jawaban '+(S.idx+1)+' dari '+D.items.length));
  c.appendChild(el('div','lbl','Pertanyaan mahasiswa'));c.appendChild(el('div','q',it.query));
  c.appendChild(el('div','lbl','Jawaban yang dinilai'));
  const a=el('div','ans');it.answer.split(/(\[S\d+\])/).forEach(p=>{if(/^\[S\d+\]$/.test(p)){a.appendChild(el('mark','',p));}else{a.appendChild(document.createTextNode(p));}});
  c.appendChild(a);box.appendChild(c);
  const pc=el('div','card');pc.appendChild(el('div','lbl','Bagian buku yang tersedia bagi sistem'));
  if(it.has_passages){it.passages.forEach(p=>{const d=el('div','p');d.appendChild(el('b','',p.tag));
    d.appendChild(document.createTextNode(' (hlm '+p.pages+(p.section?', bagian: '+p.section:'')+'): '+p.text));pc.appendChild(d);});}
  else{pc.appendChild(el('div','na','Tidak ada bagian buku untuk jawaban ini.'));}
  box.appendChild(pc);
  if(!it.has_passages){set(it,'g','n');}
  const cur=S.ratings[it.item_id]||{};
  const fc=el('div','card');
  fc.appendChild(el('div','lbl','Relevansi terhadap pertanyaan'));const r1=el('div','row');
  [['2','2 menjawab langsung'],['1','1 sebagian/umum'],['0','0 tidak menjawab']].forEach(([v,t])=>r1.appendChild(radio('r',v,t,cur.r===v)));fc.appendChild(r1);
  fc.appendChild(el('div','lbl','Groundedness terhadap bagian buku'));const r2=el('div','row');
  [['2','2 didukung penuh'],['1','1 sebagian'],['0','0 tidak didukung'],['n','tidak dapat dinilai']].forEach(([v,t])=>{
    const l=radio('g',v,t,cur.g===v);if(!it.has_passages)l.querySelector('input').disabled=true;r2.appendChild(l);});fc.appendChild(r2);
  fc.appendChild(el('div','lbl','Catatan (opsional)'));const ta=el('textarea');ta.rows=2;ta.value=cur.c||'';
  ta.oninput=()=>{set(it,'c',ta.value);};fc.appendChild(ta);box.appendChild(fc);
  $('prev').disabled=S.idx===0;$('next').disabled=S.idx===D.items.length-1;progress();
}
function go(i){S.idx=Math.max(0,Math.min(D.items.length-1,i));save();render();window.scrollTo(0,0);}
$('prev').onclick=()=>go(S.idx-1);$('next').onclick=()=>go(S.idx+1);
$('jump').onclick=()=>{const k=D.items.findIndex(x=>!done(x));if(k<0)alert('Semua jawaban sudah dinilai.');else go(k);};
$('rater').value=S.rater;$('rater').oninput=()=>{S.rater=$('rater').value;save();};
function q(s){s=String(s==null?'':s);return /[",\n\r]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;}
function csvText(){
  const lines=['item_id,rater,relevance,groundedness,comment,timestamp'];
  D.items.forEach(it=>{const r=S.ratings[it.item_id];if(!r||r.r===undefined||r.r==='')return;
    lines.push([it.item_id,S.rater.trim(),r.r,r.g===undefined?'':r.g,r.c||'',r.ts||''].map(q).join(','));});
  return '\ufeff'+lines.join('\r\n')+'\r\n';
}
window.__csv=csvText;
$('dl').onclick=()=>{
  if(!S.rater.trim()){alert('Isi kode/nama penilai dulu.');return;}
  const n=D.items.filter(done).length;
  if(n<D.items.length&&!confirm('Baru '+n+' dari '+D.items.length+' jawaban dinilai. Tetap unduh?'))return;
  const blob=new Blob([csvText()],{type:'text/csv;charset=utf-8'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='ratings_'+S.rater.trim().replace(/[^A-Za-z0-9_-]/g,'_')+'.csv';document.body.appendChild(a);a.click();a.remove();
};
go(S.idx);
</script></main></body></html>"""


def build_html(blind: list[dict], title: str) -> tuple[str, str]:
    build_id = hashlib.sha256(json.dumps(blind, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    data = json.dumps({"build_id": build_id, "items": blind}, ensure_ascii=False).replace("</", "<\\/")
    return HTML.replace("__TITLE__", title).replace("__DATA__", data), build_id


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="storytelling_with_data")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--systems", default="B0b,B1,B2,B3")
    ap.add_argument("--n-queries", type=int, default=0, help="0 = semua query; >0 = subset acak sebanyak ini")
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--outdir", default="data/rating")
    ap.add_argument("--title", default="Lembar penilaian umpan balik pembelajaran")
    a = ap.parse_args()
    systems = [s.strip() for s in a.systems.split(",")]
    out = Path(a.outdir)
    targets = [out / "rating_form.html", out / "items_key.csv", out / "build_info.json"]
    if any(t.exists() for t in targets):
        raise SystemExit("Keluaran sudah ada. Jangan dibangun ulang setelah penilaian dimulai (urutan akan berubah); "
                         "hapus manual hanya bila belum ada penilai yang mulai.")
    from ..knowledge.retrievers import load_chunks
    chunks, _ = load_chunks(a.pack)
    by_suffix = {c.chunk_id[-5:]: c for c in chunks}
    with open(a.queries, encoding="utf-8-sig", newline="") as f:
        queries = {r["query_id"]: r["query"] for r in csv.DictReader(f)}
    rows = read_rows(a.csv, a.model, systems)
    qids = sorted({q for (_, q) in rows})
    if a.n_queries > 0:
        qids = sorted(random.Random(a.seed).sample(qids, min(a.n_queries, len(qids))))
    blind, key = build_items(rows, queries, by_suffix, systems, qids, a.seed)
    html, build_id = build_html(blind, a.title)
    out.mkdir(parents=True, exist_ok=True)
    targets[0].write_text(html, encoding="utf-8")
    with open(targets[1], "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEY_FIELDS)
        w.writeheader()
        w.writerows(key)
    info = {"build_id": build_id, "systems": systems, "n_queries": len(qids), "n_items": len(blind), "seed": a.seed,
            "model": a.model, "queries": qids, "source_csv_sha256": hashlib.sha256(Path(a.csv).read_bytes()).hexdigest()}
    targets[2].write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(blind)} item ({len(qids)} query x {len(systems)} sistem), build_id={build_id}")
    print(f"  untuk penilai : {targets[0]}")
    print(f"  KUNCI rahasia : {targets[1]}  (jangan dikirim ke penilai)")


if __name__ == "__main__":
    main()