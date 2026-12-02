from __future__ import annotations

import re
from pathlib import Path

from .schemas import Block, Chunk, PackConfig

_SENT = re.compile(
    r'(?<=[.!?])\s+(?=["“(]?[A-Z0-9])|(?<=[.!?]["”)])\s+(?=["“(]?[A-Z0-9])'
)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def chunk_blocks(blocks: list[Block], cfg: PackConfig, source_file: str) -> list[Chunk]:
    stem = Path(source_file).stem
    chunks: list[Chunk] = []
    section: str | None = None
    buf: list[tuple[str, int]] = []
    fresh = 0

    def n_words() -> int:
        return sum(len(s.split()) for s, _ in buf)

    def emit(carry: bool) -> None:
        nonlocal buf, fresh
        if fresh > 0 and buf:
            text = " ".join(s for s, _ in buf)
            pages = [p for _, p in buf]
            chunks.append(
                Chunk(
                    chunk_id=f"{cfg.name}-{stem}-{len(chunks):05d}",
                    pack=cfg.name,
                    source_file=source_file,
                    section=section,
                    page_start=min(pages) - cfg.page_offset,
                    page_end=max(pages) - cfg.page_offset,
                    text=text,
                    n_words=len(text.split()),
                )
            )
        ov = cfg.chunk_overlap_sentences
        buf = list(buf[-ov:]) if (carry and ov > 0 and fresh > 0) else []
        fresh = 0

    for blk in blocks:
        if blk.is_heading:
            emit(carry=False)
            section = blk.text
            continue
        for sent in split_sentences(blk.text):
            buf.append((sent, blk.page))
            fresh += 1
            if n_words() >= cfg.chunk_target_words:
                emit(carry=True)
    emit(carry=False)
    return chunks


def non_content_reason(c: Chunk, cfg: PackConfig, min_words: int = 20, max_digit_ratio: float = 0.25) -> str | None:
    """Alasan chunk dibuang, atau None bila dipertahankan.
    front/back: di luar rentang halaman isi (nomor cetak). short: terlalu pendek.
    digits: hampir seluruhnya angka (tabel data)."""
    if c.page_start < cfg.content_first_page:
        return "front"
    if c.page_start > cfg.content_last_page:
        return "back"
    if c.n_words < min_words:
        return "short"
    if sum(ch.isdigit() for ch in c.text) / max(1, len(c.text)) > max_digit_ratio:
        return "digits"
    return None


def is_non_content(c: Chunk, cfg: PackConfig) -> bool:
    return non_content_reason(c, cfg) is not None