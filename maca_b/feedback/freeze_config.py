"""Membekukan konfigurasi evaluasi umpan balik (B0-B3) SEBELUM menyentuh N01-N30, dan memeriksa bahwa tidak ada yang berubah.

Yang dicatat: tanggal, model Ollama (nama + digest), hash SHA-256 kode yang menentukan keluaran (prompt, generator, pemeriksa,
klien LLM, pelari batch), hash berkas graf dan berkas query, chunks_sha indeks, serta FeedbackConfig.

  python -m maca_b.feedback.freeze_config --write  --model qwen2.5:7b-instruct --queries datasets\\gold_v2\\queries_v2.csv
  python -m maca_b.feedback.freeze_config --verify                (jalankan sebelum dan sesudah run akhir)
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

CODE_FILES = ["prompt.py", "generate.py", "grounding.py", "llm.py", "run_batch.py"]
DEFAULT_OUT = "data/results/freeze_v1.json"


def sha256_file(path) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hash_files(paths: dict) -> dict:
    return {k: sha256_file(v) for k, v in paths.items()}


def diff(frozen: dict, now: dict) -> list[str]:
    out = []
    for k in sorted(set(frozen) | set(now)):
        if frozen.get(k) != now.get(k):
            out.append(f"{k}: beku={str(frozen.get(k))[:16]} sekarang={str(now.get(k))[:16]}")
    return out


def ollama_digest(model: str):
    try:
        import httpx
        base = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
        for m in httpx.get(f"{base}/api/tags", timeout=5).json().get("models", []):
            if m.get("name") == model or m.get("model") == model:
                return m.get("digest")
    except Exception:
        pass
    return None


def collect(model: str, queries: str | None, pack: str, graph: str) -> dict:
    from .generate import FeedbackConfig
    here = Path(__file__).parent
    cfg = dataclasses.asdict(FeedbackConfig(gate=False, retries=0))
    cfg["cite_required"] = sorted(cfg["cite_required"])
    chunks_sha = None
    try:
        from ..knowledge.retrievers import load_chunks
        _, chunks_sha = load_chunks(pack)
    except Exception:
        pass
    files = {f"code/{n}": here / n for n in CODE_FILES}
    files["graph_json"] = Path(graph)
    if queries:
        files["queries"] = Path(queries)
    return {"files": hash_files(files), "model": model, "model_digest": ollama_digest(model), "chunks_sha": chunks_sha,
            "config": cfg}


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--queries", default=None)
    ap.add_argument("--pack", default="storytelling_with_data")
    ap.add_argument("--graph", default="data/graph/graph.json")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    if a.write == a.verify:
        raise SystemExit("pilih satu: --write atau --verify")
    if a.write:
        p = Path(a.out)
        if p.exists():
            raise SystemExit(f"{p} sudah ada. Pembekuan tidak boleh ditimpa; hapus manual hanya bila Anda sadar akan konsekuensinya.")
        rec = collect(a.model, a.queries, a.pack, a.graph)
        rec["frozen_at"] = datetime.now().isoformat(timespec="seconds")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Dibekukan -> {p}")
        for k, v in rec["files"].items():
            print(f"  {k}: {str(v)[:16]}")
        print("  model:", rec["model"], "| digest:", str(rec["model_digest"])[:16], "| chunks_sha:", str(rec["chunks_sha"])[:16])
        if rec["model_digest"] is None:
            print("  PERINGATAN: digest model tidak terbaca (Ollama tidak aktif?). Jalankan lagi saat Ollama hidup.")
        return
    frozen = json.loads(Path(a.out).read_text(encoding="utf-8"))
    now = collect(frozen["model"], frozen["files"].get("queries") and a.queries, a.pack, a.graph)
    if "queries" in frozen["files"] and not a.queries:
        print("catatan: berkas query tidak diperiksa (tambahkan --queries untuk memeriksanya)")
        frozen["files"].pop("queries")
        now["files"].pop("queries", None)
    problems = diff(frozen["files"], now["files"])
    for k in ("model", "model_digest", "chunks_sha", "config"):
        if frozen.get(k) != now.get(k):
            problems.append(f"{k}: berubah")
    if problems:
        print("BERBEDA dari konfigurasi beku:")
        for x in problems:
            print("  -", x)
        raise SystemExit(1)
    print(f"OK: konfigurasi sama dengan yang dibekukan pada {frozen['frozen_at']}")


if __name__ == "__main__":
    main()