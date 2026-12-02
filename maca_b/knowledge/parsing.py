from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .schemas import Block


def _join_lines(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        if not out:
            out = ln
        elif out.endswith("-") and ln[:1].islower():  # kata terpotong di akhir baris
            out = out[:-1] + ln
        else:
            out += " " + ln
    return out

def parse_pdf(path: Path) -> list[Block]:
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf

    MARGIN = 0.08  # 8% tinggi halaman di atas/bawah dianggap area header/footer
    raw: list[tuple[int, str, float]] = []
    size_chars: Counter = Counter()

    with pymupdf.open(path) as doc:
        n_pages = len(doc)
        for pno, page in enumerate(doc, start=1):
            H = page.rect.height
            for b in page.get_text("dict")["blocks"]:
                if b.get("type") != 0:
                    continue
                lines, sizes = [], []
                for ln in b["lines"]:
                    t = "".join(s["text"] for s in ln["spans"]).strip()
                    if not t:
                        continue
                    x0, y0, x1, y1 = ln["bbox"]
                    in_margin = y1 < H * MARGIN or y0 > H * (1 - MARGIN)
                    if in_margin and len(t) < 80:
                        continue
                    lines.append(t)
                    for s in ln["spans"]:
                        if s["text"].strip():
                            size_chars[round(s["size"], 1)] += len(s["text"])
                            sizes.append(s["size"])
                if lines:
                    raw.append((pno, _join_lines(lines), max(sizes)))

    total_chars = sum(len(t) for _, t, _ in raw)
    if n_pages == 0 or total_chars / n_pages < 150:
        raise ValueError(
            f"PDF {path.name} hampir tidak punya teks yang bisa diekstrak "
            f"({total_chars} karakter / {n_pages} halaman). Kemungkinan hasil scan; perlu OCR."
        )

    body_size = size_chars.most_common(1)[0][0]
    blocks: list[Block] = []
    for p, t, sz in raw:
        if t.isdigit():
            continue
        is_heading = sz >= body_size * 1.15 and len(t.split()) <= 14 and not t.endswith(".")
        blocks.append(Block(page=p, text=t, is_heading=is_heading))
    return blocks

def parse_text(path: Path) -> list[Block]:
    """Untuk .md/.txt (dipakai demo pack). Baris berawalan '#' = judul. Semua dianggap halaman 1."""
    blocks: list[Block] = []
    para: list[str] = []

    def flush():
        if para:
            blocks.append(Block(page=1, text=" ".join(para)))
            para.clear()

    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            flush()
        elif s.startswith("#"):
            flush()
            blocks.append(Block(page=1, text=s.lstrip("#").strip(), is_heading=True))
        else:
            para.append(s)
    flush()
    return blocks


def parse_source(path: Path) -> list[Block]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix in {".md", ".txt"}:
        return parse_text(path)
    raise ValueError(f"Format belum didukung: {suffix}")