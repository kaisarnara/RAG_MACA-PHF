from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from ..settings import INDEX_DIR, PACKS_DIR
from .chunking import chunk_blocks, non_content_reason
from .embedding import Embedder
from .parsing import parse_source
from .schemas import KNOWLEDGE_SCHEMA_VERSION, Chunk, PackConfig


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()[:16]


def build_pack_index(pack: str, packs_dir: Path = PACKS_DIR, index_dir: Path = INDEX_DIR) -> Path:
    import faiss

    pack_dir = packs_dir / pack
    cfg = PackConfig.model_validate_json((pack_dir / "pack.json").read_text(encoding="utf-8"))

    chunks: list[Chunk] = []
    hashes: dict[str, str] = {}
    for fname in cfg.source_files:
        path = pack_dir / "source" / fname
        if not path.exists():
            raise FileNotFoundError(f"Sumber tidak ditemukan: {path}. Letakkan salinan sah di folder tersebut.")
        blocks = parse_source(path)
        n_head = sum(b.is_heading for b in blocks)
        print(f"[parse] {fname}: {len(blocks)} blok, {n_head} judul terdeteksi")
        heads = [b.text for b in blocks if b.is_heading][:10]
        print(f"[parse] contoh judul: {heads}")
        chunks += chunk_blocks(blocks, cfg, fname)
        hashes[fname] = _sha256(path)

    if not chunks:
        raise ValueError("Tidak ada chunk yang dihasilkan.")
    from collections import Counter
    reasons = {c.chunk_id: non_content_reason(c, cfg) for c in chunks}
    dropped = [c for c in chunks if reasons[c.chunk_id]]
    chunks = [c for c in chunks if not reasons[c.chunk_id]]
    print(f"[filter] {len(dropped)} dibuang {dict(Counter(reasons[c.chunk_id] for c in dropped))}; sisa {len(chunks)}")
    for c in dropped:
        if reasons[c.chunk_id] in {"short", "digits"}:
            print(f"   {reasons[c.chunk_id]} {c.chunk_id[-5:]} hal {c.page_start} {c.n_words} kata, section={c.section!a:.40}")
    words = [c.n_words for c in chunks]
    print(f"[chunk] {sum(w < 30 for w in words)} chunk < 30 kata")

    embedder = Embedder(cfg.embedding_model)
    def embed_text(c: Chunk) -> str:
        return f"{c.section}. {c.text}" if (cfg.embed_with_section and c.section) else c.text

    vecs = embedder.encode_passages([embed_text(c) for c in chunks])
    index = faiss.IndexFlatIP(embedder.dim)  # exact search, tanpa approximasi
    index.add(vecs)

    out = index_dir / pack
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "index.faiss"))
    (out / "chunks.jsonl").write_text(
        "\n".join(c.model_dump_json() for c in chunks) + "\n", encoding="utf-8"
    )
    meta = {
        "schema_version": KNOWLEDGE_SCHEMA_VERSION,
        "pack": cfg.name,
        "is_demo": cfg.is_demo,
        "embedding_model": cfg.embedding_model,
        "dim": embedder.dim,
        "n_chunks": len(chunks),
        "source_sha256": hashes,
        "chunks_sha": hashlib.sha256("\n".join(c.chunk_id + c.text for c in chunks).encode("utf-8")).hexdigest()[:16],
        "embed_with_section": cfg.embed_with_section,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[index] tersimpan di {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bangun indeks FAISS untuk satu knowledge pack")
    ap.add_argument("--pack", required=True)
    build_pack_index(ap.parse_args().pack)