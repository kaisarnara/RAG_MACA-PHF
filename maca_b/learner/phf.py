"""Pemetaan respons A (+ perilaku + teks) ke PHF: bloom, affective, reflective.

SEMUA aturan di sini adalah heuristik v0 yang BELUM divalidasi. Ambangnya ada di PHFConfig
supaya transparan dan bisa diubah/di-ablasi. Output A bersifat sintetis dan bising.

Sumber tiap nilai:
- bloom      : meta.bloom dari A (label argmax). Tidak diturunkan dari 'knowledge' (tidak ada dasarnya).
- affective  : aturan dari engagement (A) + sinyal perilaku. A belum menyediakan label afektif.
- reflective : proksi leksikon dari teks mahasiswa (B memiliki head ini). Tidak bergantung pada A.
cognitive_load dan competence TIDAK dibaca (selalu null di A).
"""
from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel

from .contract import (BLOOM_LEVELS, AResult, LearnerStateRequest, PHFAnalysis, PHFOut)


class PHFConfig(BaseModel):
    engaged_min: float = 0.65        # engagement >= ini -> Engaged
    low_engagement_max: float = 0.35  # engagement <= ini -> Frustrated/Bored
    struggle_hints: int = 3          # hints >= ini dianggap kesulitan
    struggle_revisions: int = 3      # revisions >= ini dianggap kesulitan
    idle_bored_min: float = 0.5      # idle_ratio >= ini mendukung Bored
    reflect_len_words: int = 60      # panjang teks yang dianggap "penuh" (komponen panjang)
    w_length: float = 0.4
    w_justify: float = 0.3           # maks, 0.15 per penanda alasan (maks 2)
    w_design: float = 0.3            # maks, 0.15 per istilah penalaran desain (maks 2)


_JUSTIFY = [r"because", r"since", r"so that", r"therefore", r"in order to", r"which means", r"as a result",
            r"karena", r"sebab", r"supaya", r"agar", r"sehingga", r"oleh karena itu", r"artinya"]
_DESIGN = [r"audience", r"reader", r"message", r"focus", r"attention", r"clutter", r"clearer", r"emphasi[sz]\w*",
           r"audiens", r"pembaca", r"pesan", r"fokus", r"perhatian", r"lebih jelas", r"menekankan", r"berantakan"]
_JUSTIFY_RE = [re.compile(rf"\b{p}\b") for p in _JUSTIFY]
_DESIGN_RE = [re.compile(rf"\b{p}\b") for p in _DESIGN]


def reflective_proxy(text: str, cfg: PHFConfig) -> Optional[float]:
    t = (text or "").strip().lower()
    if not t:
        return None
    words = len(re.findall(r"\w+", t))
    length = min(words / cfg.reflect_len_words, 1.0)
    j = min(sum(bool(p.search(t)) for p in _JUSTIFY_RE), 2) / 2
    d = min(sum(bool(p.search(t)) for p in _DESIGN_RE), 2) / 2
    return round(cfg.w_length * length + cfg.w_justify * j + cfg.w_design * d, 4)


def affective_rule(engagement: Optional[float], req: LearnerStateRequest, cfg: PHFConfig) -> Optional[str]:
    if engagement is None:
        return None
    b = req.behavior
    struggling = b.hints >= cfg.struggle_hints or b.revisions >= cfg.struggle_revisions
    if engagement >= cfg.engaged_min:
        return "Engaged"
    if engagement <= cfg.low_engagement_max:
        return "Frustrated" if (struggling and b.idle_ratio < cfg.idle_bored_min) else "Bored"
    return "Confused" if struggling else "Neutral"


def map_to_phf(result: AResult, req: LearnerStateRequest, cfg: PHFConfig | None = None) -> PHFAnalysis:
    cfg = cfg or PHFConfig()
    notes: list[str] = []
    resp = result.response
    if resp is None:
        notes.append(f"A tidak memberi data sah ({result.error}); bloom dan affective Unknown.")

    # bloom: hanya dari label A
    bloom, bloom_src = "Unknown", "unavailable"
    if resp is not None:
        raw = str(resp.meta.get("bloom", "")).strip().capitalize()
        if raw in BLOOM_LEVELS:
            bloom, bloom_src = raw, "A_meta"
        elif raw:
            notes.append(f"meta.bloom tidak dikenal: {raw!r}")
        else:
            notes.append("meta.bloom tidak ada.")

    # affective: dari engagement
    eng = resp.cognitive_state.engagement if resp is not None else None
    aff = affective_rule(eng, req, cfg)
    if resp is not None and eng is None:
        notes.append("engagement null; affective Unknown.")

    # reflective: dari teks, tidak bergantung pada A
    refl = reflective_proxy(req.text, cfg)
    if refl is None:
        notes.append("teks kosong; reflective null.")

    phf = PHFOut(bloom=bloom, affective=aff or "Unknown", reflective=refl)  # type: ignore[arg-type]
    return PHFAnalysis(
        phf=phf,
        bloom_source=bloom_src,  # type: ignore[arg-type]
        affective_source="engagement_rule_v0" if aff else "unavailable",
        reflective_source="text_proxy_v0" if refl is not None else "unavailable",
        degraded=(resp is None or bloom_src == "unavailable" or aff is None),
        notes=notes,
    )