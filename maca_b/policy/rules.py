"""Aturan pedagogis v0 (urutan = prioritas, aturan pertama yang cocok menang).

SEMUA aturan dan ambang di sini adalah hipotesis desain, BELUM divalidasi pada mahasiswa.
Ambang ada di PolicyConfig agar bisa diubah dan di-ablasi. Output A sintetis dan bising.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from pydantic import BaseModel

from .schemas import Action, PolicyInput

LOW = {"Remember", "Understand"}
CAN_DO = {"Apply", "Analyze", "Evaluate", "Create"}
HIGH = {"Analyze", "Evaluate", "Create"}


class PolicyConfig(BaseModel):
    struggle_hints: int = 3          # hints_used >= ini: bantuan sudah banyak
    max_revisions: int = 3           # revisions_used >= ini: revisi tidak lagi efektif
    high_knowledge: float = 0.7
    reflective_low: float = 0.35
    reflective_high: float = 0.6
    repeat_window: int = 2           # aksi yang sama sebanyak ini berturut-turut -> diganti alternatif
    difficulty_min: Optional[int] = None   # None = batas dimatikan (format context belum disepakati)
    difficulty_max: Optional[int] = None


@dataclass(frozen=True)
class Rule:
    id: str
    action: Action
    desc: str
    test: Callable[[PolicyInput, PolicyConfig], bool]


def _ge(x: Optional[float], t: float) -> bool:
    return x is not None and x >= t


def _lt(x: Optional[float], t: float) -> bool:
    return x is not None and x < t


RULES: list[Rule] = [
    Rule("R00_no_signal", "ASK_QUESTION",
         "Tidak ada sinyal bloom maupun afektif (mis. A tidak aktif): ajukan pertanyaan untuk menggali.",
         lambda i, c: i.bloom == "Unknown" and i.affective == "Unknown"),
    Rule("R01_frustrated_exhausted", "DECREASE_DIFFICULTY",
         "Frustrasi dan bantuan sudah banyak dipakai: turunkan kesulitan.",
         lambda i, c: i.affective == "Frustrated" and i.hints_used >= c.struggle_hints),
    Rule("R02_frustrated", "GIVE_HINT",
         "Frustrasi tetapi bantuan belum banyak: beri petunjuk.",
         lambda i, c: i.affective == "Frustrated"),
    Rule("R03_bored_capable", "INCREASE_DIFFICULTY",
         "Bosan dan tampak mampu (bloom tinggi atau pengetahuan tinggi): naikkan kesulitan.",
         lambda i, c: i.affective == "Bored" and (i.bloom in HIGH or _ge(i.knowledge, c.high_knowledge))),
    Rule("R04_bored", "SHOW_EXAMPLE",
         "Bosan: tunjukkan contoh konkret.",
         lambda i, c: i.affective == "Bored"),
    Rule("R05_confused_low_bloom", "EXPLAIN_CONCEPT",
         "Bingung dengan bloom rendah: jelaskan konsep.",
         lambda i, c: i.affective == "Confused" and i.bloom in LOW),
    Rule("R06_confused", "SHOW_EXAMPLE",
         "Bingung: tunjukkan contoh.",
         lambda i, c: i.affective == "Confused"),
    Rule("R07_problem_revise", "REQUEST_REVISION",
         "Ada masalah desain dan mahasiswa mampu menerapkan: minta revisi (bukan memberi jawaban).",
         lambda i, c: i.problem_concept is not None and i.bloom in CAN_DO and i.revisions_used < c.max_revisions),
    Rule("R08_problem_low_bloom", "EXPLAIN_CONCEPT",
         "Ada masalah desain tetapi bloom rendah: jelaskan konsep dulu.",
         lambda i, c: i.problem_concept is not None and i.bloom in LOW),
    Rule("R09_problem_exhausted", "SHOW_EXAMPLE",
         "Ada masalah desain dan revisi sudah banyak: tunjukkan contoh perbaikan.",
         lambda i, c: i.problem_concept is not None and i.revisions_used >= c.max_revisions),
    Rule("R10_reflect_gap", "ASK_REFLECTION",
         "Mampu menerapkan tetapi skor reflektif rendah: minta mahasiswa menjelaskan alasannya.",
         lambda i, c: i.bloom in CAN_DO and _lt(i.reflective, c.reflective_low)),
    Rule("R11_strong", "INCREASE_DIFFICULTY",
         "Terlibat, pengetahuan dan refleksi tinggi: naikkan kesulitan.",
         lambda i, c: i.affective == "Engaged" and _ge(i.knowledge, c.high_knowledge)
         and _ge(i.reflective, c.reflective_high)),
    Rule("R12_low_bloom", "EXPLAIN_CONCEPT",
         "Bloom rendah tanpa sinyal lain: jelaskan konsep.",
         lambda i, c: i.bloom in LOW),
    Rule("R99_default", "ASK_QUESTION",
         "Tidak ada aturan lain yang cocok: ajukan pertanyaan.",
         lambda i, c: True),
]

# Pengganti bila aksi yang sama sudah diulang repeat_window kali berturut-turut.
ALTERNATIVE: dict[str, Action] = {
    "GIVE_HINT": "SHOW_EXAMPLE",
    "EXPLAIN_CONCEPT": "SHOW_EXAMPLE",
    "SHOW_EXAMPLE": "ASK_QUESTION",
    "ASK_QUESTION": "EXPLAIN_CONCEPT",
    "REQUEST_REVISION": "GIVE_HINT",
    "ASK_REFLECTION": "ASK_QUESTION",
    "INCREASE_DIFFICULTY": "ASK_REFLECTION",
    "DECREASE_DIFFICULTY": "EXPLAIN_CONCEPT",
}