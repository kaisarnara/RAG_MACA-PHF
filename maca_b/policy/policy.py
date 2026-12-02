"""Kebijakan pedagogis berbasis aturan: PolicyInput -> PolicyDecision (dengan jejak aturan)."""
from __future__ import annotations

from typing import Optional, Sequence

from ..learner.contract import AResult, LearnerStateRequest, PHFAnalysis
from .rules import ALTERNATIVE, RULES, PolicyConfig
from .schemas import ACTIONS, BOutput, KnowledgeRef, PolicyDecision, PolicyInput


def decide(inp: PolicyInput, cfg: PolicyConfig | None = None) -> PolicyDecision:
    cfg = cfg or PolicyConfig()
    rule = next(r for r in RULES if r.test(inp, cfg))   # R99 selalu cocok
    action, adj = rule.action, []

    # batas kesulitan (hanya bila dikonfigurasi dan difficulty diketahui)
    if inp.difficulty is not None:
        if action == "INCREASE_DIFFICULTY" and cfg.difficulty_max is not None and inp.difficulty >= cfg.difficulty_max:
            action = "ASK_REFLECTION"
            adj.append(f"difficulty {inp.difficulty} >= max {cfg.difficulty_max}: INCREASE_DIFFICULTY -> ASK_REFLECTION")
        elif action == "DECREASE_DIFFICULTY" and cfg.difficulty_min is not None and inp.difficulty <= cfg.difficulty_min:
            action = "EXPLAIN_CONCEPT"
            adj.append(f"difficulty {inp.difficulty} <= min {cfg.difficulty_min}: DECREASE_DIFFICULTY -> EXPLAIN_CONCEPT")

    # penjaga pengulangan
    w = cfg.repeat_window
    if w > 0 and len(inp.recent_actions) >= w and all(a == action for a in inp.recent_actions[-w:]):
        alt = ALTERNATIVE[action]
        adj.append(f"{action} sudah {w}x berturut-turut: diganti {alt}")
        action = alt

    basis = {"bloom": inp.bloom, "affective": inp.affective, "reflective": inp.reflective,
             "knowledge": inp.knowledge, "hints_used": inp.hints_used, "revisions_used": inp.revisions_used,
             "difficulty": inp.difficulty, "problem_concept": inp.problem_concept}
    return PolicyDecision(action=action, rule_id=rule.id, rule_desc=rule.desc, adjustments=adj, basis=basis)  # type: ignore[arg-type]


def build_policy_input(a: AResult, req: LearnerStateRequest, analysis: PHFAnalysis,
                       concept: Optional[str] = None, problem_concept: Optional[str] = None,
                       recent_actions: Sequence[str] = ()) -> PolicyInput:
    knowledge = a.response.cognitive_state.knowledge if a.response is not None else None
    return PolicyInput(
        bloom=analysis.phf.bloom, affective=analysis.phf.affective, reflective=analysis.phf.reflective,
        knowledge=knowledge, hints_used=req.behavior.hints, revisions_used=req.behavior.revisions,
        difficulty=req.context.difficulty, concept=concept, problem_concept=problem_concept,
        recent_actions=list(recent_actions),  # type: ignore[arg-type]
    )


def build_output(analysis: PHFAnalysis, decision: PolicyDecision, concept: Optional[str] = None,
                 source: str = "Storytelling_with_Data", feedback: Optional[str] = None) -> BOutput:
    return BOutput(
        phf=analysis.phf,
        knowledge=KnowledgeRef(concept=concept, source=source),
        action=decision.action,
        feedback=feedback,
        meta={"rule_id": decision.rule_id, "adjustments": decision.adjustments,
              "degraded": analysis.degraded, "notes": analysis.notes},
    )


assert set(r.action for r in RULES) == set(ACTIONS), "setiap action harus bisa dicapai oleh minimal satu aturan"