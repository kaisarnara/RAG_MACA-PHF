"""Skema kebijakan pedagogis dan kontrak output lengkap B -> C."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from ..learner.contract import CONTRACT_VERSION, Affective, Bloom, PHFOut

ACTIONS = ["EXPLAIN_CONCEPT", "ASK_QUESTION", "GIVE_HINT", "REQUEST_REVISION",
           "SHOW_EXAMPLE", "ASK_REFLECTION", "INCREASE_DIFFICULTY", "DECREASE_DIFFICULTY"]
Action = Literal["EXPLAIN_CONCEPT", "ASK_QUESTION", "GIVE_HINT", "REQUEST_REVISION",
                 "SHOW_EXAMPLE", "ASK_REFLECTION", "INCREASE_DIFFICULTY", "DECREASE_DIFFICULTY"]


class PolicyInput(BaseModel):
    """Semua yang boleh dilihat kebijakan. cognitive_load dan competence sengaja TIDAK ada."""
    model_config = ConfigDict(extra="forbid")
    bloom: Bloom = "Unknown"
    affective: Affective = "Unknown"
    reflective: Optional[float] = Field(None, ge=0, le=1)
    knowledge: Optional[float] = Field(None, ge=0, le=1)   # dari A, sinyal bising
    hints_used: int = Field(0, ge=0)
    revisions_used: int = Field(0, ge=0)
    difficulty: Optional[int] = None                        # ID sintetis dari context.difficulty
    concept: Optional[str] = None                           # konsep yang sedang dibahas
    problem_concept: Optional[str] = None                   # konsep yang tampak dilanggar (mis. "clutter"); None = tidak diketahui
    recent_actions: list[Action] = Field(default_factory=list)  # yang terbaru di akhir


class PolicyDecision(BaseModel):
    action: Action
    rule_id: str
    rule_desc: str
    adjustments: list[str] = Field(default_factory=list)   # mis. batas kesulitan, penjaga pengulangan
    basis: dict[str, Any] = Field(default_factory=dict)    # nilai input yang dipakai untuk memutuskan


class KnowledgeRef(BaseModel):
    concept: Optional[str] = None
    source: str


class BOutput(BaseModel):
    """Kontrak ke C. 'feedback' diisi di B-M6; sampai itu null. 'meta' tambahan (C boleh mengabaikannya)."""
    contract_version: str = CONTRACT_VERSION
    phf: PHFOut
    knowledge: KnowledgeRef
    action: Action
    feedback: Optional[str] = None
    meta: dict[str, Any] = Field(default_factory=dict)