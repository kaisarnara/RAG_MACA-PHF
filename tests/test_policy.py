import itertools

import pytest

from maca_b.learner.client import MockLearnerClient
from maca_b.learner.contract import Behavior, LearnerStateRequest
from maca_b.learner.phf import map_to_phf
from maca_b.policy.policy import build_output, build_policy_input, decide
from maca_b.policy.rules import ALTERNATIVE, RULES, PolicyConfig
from maca_b.policy.schemas import ACTIONS, PolicyInput

EXPECTED_ACTIONS = ["EXPLAIN_CONCEPT", "ASK_QUESTION", "GIVE_HINT", "REQUEST_REVISION",
                    "SHOW_EXAMPLE", "ASK_REFLECTION", "INCREASE_DIFFICULTY", "DECREASE_DIFFICULTY"]


def P(**kw):
    return PolicyInput(**kw)


def test_actions_match_project_list():
    assert ACTIONS == EXPECTED_ACTIONS
    assert set(ALTERNATIVE) == set(ACTIONS)
    assert all(ALTERNATIVE[a] != a for a in ACTIONS)


@pytest.mark.parametrize("kw,rule,action", [
    (dict(), "R00_no_signal", "ASK_QUESTION"),
    (dict(bloom="Understand", affective="Frustrated", hints_used=3), "R01_frustrated_exhausted", "DECREASE_DIFFICULTY"),
    (dict(bloom="Understand", affective="Frustrated", hints_used=2), "R02_frustrated", "GIVE_HINT"),
    (dict(bloom="Analyze", affective="Bored"), "R03_bored_capable", "INCREASE_DIFFICULTY"),
    (dict(bloom="Apply", affective="Bored", knowledge=0.9), "R03_bored_capable", "INCREASE_DIFFICULTY"),
    (dict(bloom="Apply", affective="Bored", knowledge=0.2), "R04_bored", "SHOW_EXAMPLE"),
    (dict(bloom="Remember", affective="Confused"), "R05_confused_low_bloom", "EXPLAIN_CONCEPT"),
    (dict(bloom="Apply", affective="Confused"), "R06_confused", "SHOW_EXAMPLE"),
    (dict(bloom="Apply", affective="Neutral", problem_concept="clutter"), "R07_problem_revise", "REQUEST_REVISION"),
    (dict(bloom="Understand", affective="Neutral", problem_concept="clutter"), "R08_problem_low_bloom", "EXPLAIN_CONCEPT"),
    (dict(bloom="Apply", affective="Neutral", problem_concept="clutter", revisions_used=3), "R09_problem_exhausted", "SHOW_EXAMPLE"),
    (dict(bloom="Apply", affective="Neutral", reflective=0.1), "R10_reflect_gap", "ASK_REFLECTION"),
    (dict(bloom="Apply", affective="Engaged", knowledge=0.8, reflective=0.8), "R11_strong", "INCREASE_DIFFICULTY"),
    (dict(bloom="Remember", affective="Neutral"), "R12_low_bloom", "EXPLAIN_CONCEPT"),
    (dict(bloom="Apply", affective="Neutral", reflective=0.5), "R99_default", "ASK_QUESTION"),
])
def test_each_rule_fires(kw, rule, action):
    d = decide(P(**kw))
    assert (d.rule_id, d.action) == (rule, action)


def test_every_rule_is_reachable_and_every_action_reachable():
    blooms = ["Unknown", "Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
    affs = ["Unknown", "Engaged", "Neutral", "Confused", "Frustrated", "Bored"]
    fired, acts = set(), set()
    for b, a, r, k, p, h, v in itertools.product(blooms, affs, [None, 0.1, 0.9], [None, 0.2, 0.9],
                                                 [None, "clutter"], [0, 4], [0, 4]):
        d = decide(P(bloom=b, affective=a, reflective=r, knowledge=k, problem_concept=p, hints_used=h, revisions_used=v))
        fired.add(d.rule_id); acts.add(d.action)
    assert fired == {r.id for r in RULES}
    assert acts == set(ACTIONS)


def test_pdf_example_is_request_revision():
    d = decide(P(bloom="Apply", affective="Engaged", reflective=0.5, knowledge=0.5, problem_concept="clutter"))
    assert d.action == "REQUEST_REVISION"


def test_deterministic_and_input_not_mutated():
    inp = P(bloom="Apply", affective="Confused", recent_actions=["GIVE_HINT"])
    snap = inp.model_dump()
    assert decide(inp) == decide(inp)
    assert inp.model_dump() == snap


def test_repeat_guard():
    base = dict(bloom="Understand", affective="Frustrated")
    assert decide(P(**base, recent_actions=["GIVE_HINT"])).action == "GIVE_HINT"
    d = decide(P(**base, recent_actions=["SHOW_EXAMPLE", "GIVE_HINT", "GIVE_HINT"]))
    assert d.action == "SHOW_EXAMPLE" and d.rule_id == "R02_frustrated" and d.adjustments
    assert decide(P(**base, recent_actions=["GIVE_HINT", "GIVE_HINT"]), PolicyConfig(repeat_window=0)).action == "GIVE_HINT"


def test_difficulty_bounds_optional():
    inc = dict(bloom="Analyze", affective="Bored", difficulty=2)
    assert decide(P(**inc)).action == "INCREASE_DIFFICULTY"                       # batas mati secara default
    assert decide(P(**inc), PolicyConfig(difficulty_max=2)).action == "ASK_REFLECTION"
    dec = dict(bloom="Understand", affective="Frustrated", hints_used=5, difficulty=0)
    assert decide(P(**dec), PolicyConfig(difficulty_min=0)).action == "EXPLAIN_CONCEPT"
    assert decide(P(**dec, ), PolicyConfig()).action == "DECREASE_DIFFICULTY"


def test_policy_input_cannot_see_cognitive_load_or_competence():
    with pytest.raises(Exception):
        PolicyInput(competence=0.5)
    with pytest.raises(Exception):
        PolicyInput(cognitive_load=0.5)


def test_end_to_end_with_mock_and_A_down():
    req = LearnerStateRequest(session_id="S", interaction_id="I1", text="I removed clutter because the audience needs focus",
                              behavior=Behavior(hints=0, revisions=1))
    for scen in MockLearnerClient.SCENARIOS:
        res = MockLearnerClient(scen).get_state(req)
        an = map_to_phf(res, req)
        d = decide(build_policy_input(res, req, an, concept="Focus", problem_concept="clutter"))
        out = build_output(an, d, concept="Focus")
        assert out.action in ACTIONS and out.feedback is None
        assert set(out.model_dump()) == {"contract_version", "phf", "knowledge", "action", "feedback", "meta"}
        if scen == "down":
            assert an.degraded and out.meta["degraded"]


def test_A_down_gives_no_signal_rule_when_text_only():
    req = LearnerStateRequest(session_id="S", interaction_id="I1", text="")
    res = MockLearnerClient("down").get_state(req)
    an = map_to_phf(res, req)
    d = decide(build_policy_input(res, req, an))
    assert d.rule_id == "R00_no_signal" and d.action == "ASK_QUESTION"