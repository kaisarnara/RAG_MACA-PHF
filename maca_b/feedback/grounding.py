"""Pemeriksaan groundedness TANPA LLM (deterministik, CPU).

Yang diperiksa:
  1. sitasi [E#] harus menunjuk bukti yang ada;
  2. kutipan dalam tanda kutip harus muncul persis (urutan kata sama) di bukti, dan paling banyak max_quote_words kata;
  3. aksi tertentu wajib punya minimal satu sitasi;
  4. dukungan leksikal: kalimat yang bersitasi harus memakai kata isi yang juga ada di chunk yang disitir.
(4) hanyalah proksi kasar (tumpang-tindih kata), BUKAN pemeriksaan entailment: parafrase yang bagus bisa terlihat
lemah, dan kalimat yang meniru kata chunk tetapi salah makna bisa lolos. Penilaian ahli tetap acuan utama.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence


@dataclass(frozen=True)
class Evidence:
    eid: int
    chunk_id: str
    section: str
    pages: str
    text: str


CITE_REQUIRED = frozenset({"EXPLAIN_CONCEPT", "SHOW_EXAMPLE", "GIVE_HINT", "REQUEST_REVISION"})

STOP = set("""yang dan di ke dari untuk pada dengan ini itu atau adalah dalam akan agar juga karena bisa dapat saya kamu anda
kita tidak lebih sebagai oleh ada jika bila saat setiap para sudah belum hanya coba mari mereka kami dia
the and that this with from for are was were you your can will have has not but they their them what which when how why
also more than into about would could should there here then such been being does did make makes only each any""".split())

CITE_RE = re.compile(r"\[E(\d+)\]")
QUOTE_RE = re.compile(r'["“”„«»]([^"“”„«»]{2,}?)["“”„«»](\s*\[E(\d+)\])?')


def tokens(s: str) -> list[str]:
    s = unicodedata.normalize("NFKC", s or "")
    s = re.sub("[‐-―−]", "-", s)
    return re.findall(r"\w+", s.casefold())


def contains_seq(hay: Sequence[str], needle: Sequence[str]) -> bool:
    n = len(needle)
    if n == 0:
        return True
    return any(list(hay[i:i + n]) == list(needle) for i in range(len(hay) - n + 1))


def content_tokens(s: str) -> list[str]:
    return [t for t in tokens(s) if len(t) >= 4 and t not in STOP and not t.isdigit()]


@dataclass
class GroundingReport:
    passed: bool
    n_citations: int = 0
    n_invalid_citations: int = 0
    n_quotes: int = 0
    n_quotes_verified: int = 0
    n_quotes_too_long: int = 0
    n_cited_sentences: int = 0
    support: Optional[float] = None
    support_checked: bool = True            # False = dukungan leksikal TIDAK dinilai (jawaban beda bahasa dari bukti)
    cite_coverage: Optional[float] = None   # porsi kalimat deklaratif yang bersitasi (diagnostik, bukan gerbang)
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def split_sentences(text: str) -> list[str]:
    """Pecah kalimat; sitasi yang berdiri sendiri setelah tanda baca ("... audiens. [E1]") digabung ke kalimat sebelumnya."""
    sents: list[str] = []
    for frag in (f for f in re.split(r"(?<=[.!?])\s+|\n+", text) if f.strip()):
        if sents and not CITE_RE.sub("", frag).strip(" .,;:!?"):
            sents[-1] += " " + frag
        else:
            sents.append(frag)
    return sents


def check(text: str, evidence: Sequence[Evidence], action: str, *, max_quote_words: int = 20,
          support_threshold: float = 0.5, sentence_threshold: float = 0.5,
          cite_required: frozenset = CITE_REQUIRED, check_support: bool = True) -> GroundingReport:
    by_n = {e.eid: e for e in evidence}
    toks = {e.eid: tokens(e.text) for e in evidence}
    issues: list[str] = []
    cites = [int(m.group(1)) for m in CITE_RE.finditer(text)]
    bad = sorted({c for c in cites if c not in by_n})
    if bad:
        issues.append("sitasi tidak valid: " + ", ".join(f"[E{c}]" for c in bad))
    valid = [c for c in cites if c in by_n]

    quotes = list(QUOTE_RE.finditer(text))
    q_ok = q_long = 0
    for m in quotes:
        qt = tokens(m.group(1))
        if len(qt) > max_quote_words:
            q_long += 1
            issues.append(f"kutipan terlalu panjang ({len(qt)} kata > {max_quote_words})")
        if m.group(3) is not None and int(m.group(3)) in by_n:
            pool = [toks[int(m.group(3))]]
        else:
            pool = list(toks.values())
        if any(contains_seq(h, qt) for h in pool):
            q_ok += 1
        else:
            issues.append(f"kutipan tidak ditemukan di bukti: \"{m.group(1)[:60]}\"")

    if action in cite_required:
        if not evidence:
            issues.append("tidak ada bukti (retrieval kosong atau dimatikan) padahal aksi ini wajib bersitasi")
        elif not valid:
            issues.append("aksi ini wajib punya minimal satu sitasi valid")

    # dukungan leksikal untuk kalimat bersitasi. Dilewati bila jawaban beda bahasa dari bukti (buku berbahasa Inggris,
    # jawaban Indonesia): tumpang-tindih kata pasti ~0 sehingga hasilnya bukan sinyal kualitas.
    n_cited = n_sup = n_decl = n_decl_cited = 0
    for s in split_sentences(text):
        sc = [int(x) for x in CITE_RE.findall(s) if int(x) in by_n]
        ct = content_tokens(CITE_RE.sub(" ", s))
        if not s.rstrip().rstrip("]").rstrip().endswith("?") and len(ct) >= 3:
            n_decl += 1
            n_decl_cited += bool(sc)
        if not sc or not ct:
            continue
        ev = set(t for c in sc for t in toks[c])
        n_cited += 1
        if sum(t in ev for t in ct) / len(ct) >= sentence_threshold:
            n_sup += 1
    support = (n_sup / n_cited) if (n_cited and check_support) else None
    if support is not None and support < support_threshold:
        issues.append(f"dukungan leksikal rendah ({n_sup}/{n_cited} kalimat bersitasi)")

    return GroundingReport(passed=not issues, n_citations=len(valid), n_invalid_citations=len(cites) - len(valid),
                           n_quotes=len(quotes), n_quotes_verified=q_ok, n_quotes_too_long=q_long,
                           n_cited_sentences=n_cited, support=support, support_checked=check_support,
                           cite_coverage=(n_decl_cited / n_decl) if n_decl else None, issues=issues)