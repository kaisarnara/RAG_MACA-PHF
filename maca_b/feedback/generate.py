"""Pembangkit umpan balik berlandaskan bukti: retrieval -> prompt -> LLM -> pemeriksaan groundedness -> (fallback).

Mode hasil:
  llm            : keluaran LLM lolos pemeriksaan
  llm_ungated    : gate=False; keluaran LLM dikembalikan apa adanya beserta laporan (dipakai untuk eksperimen B0-B3)
  extractive     : fallback tanpa LLM: templat + kutipan pendek persis dari bukti
  template       : fallback tanpa bukti (tidak ada kutipan)
Fallback tidak pernah mengarang kutipan; kutipan selalu dipotong dari chunk dan ditunjuk dengan [E#].
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .grounding import CITE_REQUIRED, CITE_RE, Evidence, GroundingReport, check, tokens
from .llm import LLMClient
from .prompt import build_prompt, detect_lang, humanize


@dataclass
class FeedbackConfig:
    k_evidence: int = 3
    max_evidence_words: int = 140
    max_quote_words: int = 20
    max_sentences: int = 4
    max_tokens: int = 220
    temperature: float = 0.0
    seed: int = 0
    retries: int = 1              # percobaan ulang dengan catatan perbaikan bila gagal diperiksa
    gate: bool = True             # False = jangan ganti dengan fallback (untuk eksperimen)
    support_threshold: float = 0.5
    cite_required: frozenset = CITE_REQUIRED
    no_evidence_prompt: str = "frozen"   # "plain" = prompt tanpa aturan sitasi, hanya untuk varian B0b (bukti kosong)


@dataclass
class FeedbackResult:
    text: str
    mode: str
    citations: list[dict]
    grounding: dict
    meta: dict = field(default_factory=dict)


TEMPLATES = {
    "en": {
        "EXPLAIN_CONCEPT": 'Here is what the book says about {c}: "{q}" [E1]. Try restating it in your own words.',
        "SHOW_EXAMPLE": 'A relevant passage on {c}: "{q}" [E1]. How does it compare with your own chart?',
        "GIVE_HINT": 'Hint: reread this passage on {c}: "{q}" [E1]. Which part of your chart does it apply to?',
        "REQUEST_REVISION": 'Please revise your work with {c} in mind. The book notes: "{q}" [E1].',
        "ASK_QUESTION": "What is the main message you want your audience to take away about {c}?",
        "ASK_REFLECTION": "Looking back at your choices about {c}, what would you change, and why?",
        "INCREASE_DIFFICULTY": "You seem ready for more. Try applying {c} to a more complex chart.",
        "DECREASE_DIFFICULTY": "Let's step back and practice {c} on a simpler example first.",
    },
    "id": {
        "EXPLAIN_CONCEPT": 'Berikut isi buku tentang {c}: "{q}" [E1]. Coba jelaskan ulang dengan kata-katamu sendiri.',
        "SHOW_EXAMPLE": 'Bagian buku yang relevan tentang {c}: "{q}" [E1]. Apa bedanya dengan grafikmu?',
        "GIVE_HINT": 'Petunjuk: baca lagi bagian ini tentang {c}: "{q}" [E1]. Bagian mana dari grafikmu yang terkait?',
        "REQUEST_REVISION": 'Tolong revisi pekerjaanmu dengan memperhatikan {c}. Buku mencatat: "{q}" [E1].',
        "ASK_QUESTION": "Pesan utama apa yang ingin dibawa audiens tentang {c}?",
        "ASK_REFLECTION": "Melihat kembali pilihanmu tentang {c}, apa yang akan kamu ubah dan mengapa?",
        "INCREASE_DIFFICULTY": "Kamu tampak siap untuk tantangan lebih. Coba terapkan {c} pada grafik yang lebih kompleks.",
        "DECREASE_DIFFICULTY": "Mari mundur sejenak dan berlatih {c} pada contoh yang lebih sederhana.",
    },
}
NOQUOTE = {"en": "Review the book section on {c} [E1], then try again.",
           "id": "Baca kembali bagian buku tentang {c} [E1], lalu coba lagi."}
NOEVID = {"en": "I don't have a relevant book passage for this yet. What part of {c} are you unsure about?",
          "id": "Saya belum punya bagian buku yang relevan untuk ini. Bagian mana dari {c} yang masih membuatmu ragu?"}
DEFAULT_TOPIC = {"en": "this topic", "id": "topik ini"}


def best_quote(text: str, max_words: int) -> Optional[str]:
    """Kalimat pertama yang tampak seperti prosa (bukan label gambar), dipotong agar jumlah TOKEN (cara pemeriksa
    menghitung: "I've" = 2, "y-axis" = 2, "3.10" = 2) paling banyak max_words. Elipsis ditambahkan bila terpotong."""
    for s in re.split(r"(?<=[.!?])\s+", " ".join((text or "").split())):
        words = s.split()
        letters = sum(ch.isalpha() for ch in s)
        if len(words) >= 6 and letters / max(1, len(s)) >= 0.75:
            out, n = [], 0
            for w in words:
                n += len(tokens(w))
                if n > max_words:
                    break
                out.append(w)
            q = re.sub(r'["\u201c\u201d\u201e\u00ab\u00bb]', "", " ".join(out)).strip()
            return q + " \u2026" if len(out) < len(words) else q
    return None


class FeedbackGenerator:
    def __init__(self, retriever, chunks: Iterable, llm: Optional[LLMClient], cfg: Optional[FeedbackConfig] = None):
        self.retriever, self.llm, self.cfg = retriever, llm, cfg or FeedbackConfig()
        self.by_id = {c.chunk_id: c for c in chunks}

    # ---- retrieval
    def make_query(self, student_text: str, concept: Optional[str]) -> str:
        c, t = humanize(concept), " ".join((student_text or "").split())[:300]
        return f"{c}. {t}".strip(". ").strip() if c and t else (c or t)

    def retrieve(self, query: str) -> list[Evidence]:
        if self.retriever is None or not query:
            return []
        out = []
        for i, (cid, _) in enumerate(self.retriever.search(query, self.cfg.k_evidence), start=1):
            ch = self.by_id[cid]
            out.append(Evidence(i, cid, ch.section or "", f"{ch.page_start}-{ch.page_end}", ch.text))
        return out

    # ---- util
    def _citations(self, text: str, ev: list[Evidence]) -> list[dict]:
        used = sorted({int(x) for x in CITE_RE.findall(text)})
        by = {e.eid: e for e in ev}
        return [{"eid": n, "chunk_id": by[n].chunk_id, "section": by[n].section, "pages": by[n].pages}
                for n in used if n in by]

    def _check(self, text, ev, action, lang="en") -> GroundingReport:
        # bukti berbahasa Inggris: dukungan leksikal hanya bermakna untuk jawaban berbahasa Inggris
        return check(text, ev, action, max_quote_words=self.cfg.max_quote_words,
                     support_threshold=self.cfg.support_threshold, cite_required=self.cfg.cite_required,
                     check_support=(lang == "en"))

    def _fallback(self, action, concept, lang, ev, meta, reason) -> FeedbackResult:
        c = humanize(concept) or DEFAULT_TOPIC[lang]
        tpl = TEMPLATES[lang][action]
        cites_needed = "[E1]" in tpl
        if cites_needed and not ev:
            text, mode = NOEVID[lang].format(c=c), "template"
        elif cites_needed:
            q = best_quote(ev[0].text, self.cfg.max_quote_words)
            text = tpl.format(c=c, q=q) if q else NOQUOTE[lang].format(c=c)
            mode = "extractive"
        else:
            text, mode = tpl.format(c=c), "template"
        rep = self._check(text, ev, action, lang)
        meta = {**meta, "fallback_reason": reason}
        return FeedbackResult(text, mode, self._citations(text, ev), rep.to_dict(), meta)

    # ---- utama
    def generate(self, *, action: str, student_text: str, concept: Optional[str] = None, lang: Optional[str] = None,
                 affective: str = "Unknown", bloom: str = "Unknown") -> FeedbackResult:
        cfg, t0 = self.cfg, time.perf_counter()
        lang = lang or detect_lang(student_text)
        query = self.make_query(student_text, concept)
        ev = self.retrieve(query)
        meta = {"lang": lang, "query": query, "evidence": [e.chunk_id for e in ev], "attempts": 0,
                "model": getattr(self.llm, "name", None)}
        if self.llm is None:
            return self._fallback(action, concept, lang, ev, meta, "no_llm")
        issues, rep, text = None, None, ""
        for _ in range(1 + cfg.retries):
            system, user = build_prompt(action, concept, student_text, ev, lang, affective, bloom, cfg.max_sentences,
                                        cfg.max_quote_words, cfg.max_evidence_words, issues,
                                        plain_no_evidence=(cfg.no_evidence_prompt == "plain"))
            r = self.llm.generate(system, user, max_tokens=cfg.max_tokens, temperature=cfg.temperature, seed=cfg.seed)
            meta["attempts"] += 1
            meta["llm_latency_s"] = round(meta.get("llm_latency_s", 0.0) + r.latency_s, 3)
            if not r.ok:
                meta["llm_error"] = r.error
                return self._fallback(action, concept, lang, ev, meta, f"llm_error: {r.error}")
            text = " ".join(r.text.replace("**", "").split()).strip()
            rep = self._check(text, ev, action, lang) if text else GroundingReport(False, issues=["keluaran kosong"])
            if rep.passed or not ev:      # tanpa bukti, mengulang tidak akan membantu
                break
            issues = rep.issues
        meta["total_s"] = round(time.perf_counter() - t0, 3)
        if rep.passed:
            return FeedbackResult(text, "llm", self._citations(text, ev), rep.to_dict(), meta)
        if not cfg.gate:
            return FeedbackResult(text, "llm_ungated", self._citations(text, ev), rep.to_dict(), meta)
        res = self._fallback(action, concept, lang, ev, meta, "grounding_failed")
        res.meta["rejected_text"] = text
        res.meta["rejected_issues"] = rep.issues
        return res


def attach_feedback(out, res: FeedbackResult):
    """Salin BOutput dengan feedback terisi; rincian di meta['feedback'] (C boleh mengabaikannya)."""
    meta = {**out.meta, "feedback": {"mode": res.mode, "grounded": res.grounding.get("passed"),
                                     "citations": res.citations, "issues": res.grounding.get("issues", []),
                                     "model": res.meta.get("model"), "attempts": res.meta.get("attempts")}}
    return out.model_copy(update={"feedback": res.text, "meta": meta})


def pointer_text(text: str, citations: list[dict]) -> str:
    """Ganti [E#] dengan penunjuk sumber yang mudah dibaca, mis. [hlm 50-51, chunk 00120]."""
    m = {c["eid"]: f"[hlm {c['pages']}, chunk {c['chunk_id'][-5:]}]" for c in citations}
    return CITE_RE.sub(lambda g: m.get(int(g.group(1)), g.group(0)), text)