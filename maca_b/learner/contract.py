"""Skema Pydantic untuk komunikasi dengan API A dan kontrak output B -> C.

CONTRACT_VERSION dinaikkan setiap kali bentuk JSON yang dilihat C berubah.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

CONTRACT_VERSION = "phf-contract/0.1"

BLOOM_LEVELS = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
AFFECTIVE_LABELS = ["Engaged", "Neutral", "Confused", "Frustrated", "Bored"]

Bloom = Literal["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create", "Unknown"]
Affective = Literal["Engaged", "Neutral", "Confused", "Frustrated", "Bored", "Unknown"]


# ---------- Request ke A ----------
class Behavior(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hints: int = Field(0, ge=0)
    revisions: int = Field(0, ge=0)
    time_on_task: float = Field(0.0, ge=0)
    clicks: int = Field(0, ge=0)
    chart_type_changes: int = Field(0, ge=0)
    idle_ratio: float = Field(0.0, ge=0, le=1)
    seconds_since_previous: float = Field(0.0, ge=0)


class Context(BaseModel):
    """Masih format sintetis (ID). Format asli belum disepakati dengan A dan C."""
    model_config = ConfigDict(extra="forbid")
    topic: int = 0
    difficulty: int = 0
    task: int = 0


class LearnerStateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(min_length=1)
    interaction_id: str = Field(min_length=1)
    text: str = ""
    visualization: Optional[dict[str, Any]] = None
    behavior: Behavior = Field(default_factory=Behavior)
    context: Context = Field(default_factory=Context)


# ---------- Response dari A ----------
class CognitiveState(BaseModel):
    """Semua field boleh null. cognitive_load dan competence saat ini selalu null.

    extra='allow' agar field baru dari A (mis. bloom_probs atau vektor z) tidak membuat parsing gagal.
    """
    model_config = ConfigDict(extra="allow")
    knowledge: Optional[float] = Field(None, ge=0, le=1)
    engagement: Optional[float] = Field(None, ge=0, le=1)
    cognitive_load: Optional[float] = Field(None, ge=0, le=1)
    competence: Optional[float] = Field(None, ge=0, le=1)


class LearnerStateResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    session_id: str
    interaction_id: str
    cognitive_state: CognitiveState
    gating: Optional[dict[str, float]] = None
    meta: dict[str, Any] = Field(default_factory=dict)


class AResult(BaseModel):
    """Hasil satu panggilan ke A (atau mock). response=None berarti A tidak memberi data yang sah."""
    response: Optional[LearnerStateResponse] = None
    source: Literal["http", "mock", "fallback"]
    error: Optional[str] = None
    latency_ms: float = 0.0


# ---------- Output B ----------
class PHFOut(BaseModel):
    """Persis bagian "phf" pada kontrak ke C."""
    bloom: Bloom
    affective: Affective
    reflective: Optional[float] = Field(None, ge=0, le=1)


class PHFAnalysis(BaseModel):
    """PHFOut ditambah asal-usul tiap nilai, agar bisa diaudit dan dievaluasi."""
    contract_version: str = CONTRACT_VERSION
    phf: PHFOut
    bloom_source: Literal["A_meta", "unavailable"]
    affective_source: Literal["engagement_rule_v0", "unavailable"]
    reflective_source: Literal["text_proxy_v0", "unavailable"]
    degraded: bool
    notes: list[str] = Field(default_factory=list)