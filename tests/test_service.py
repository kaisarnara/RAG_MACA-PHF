import logging

import pytest
from fastapi.testclient import TestClient

from maca_b.feedback.generate import FeedbackConfig, FeedbackGenerator
from maca_b.feedback.llm import MockLLMClient
from maca_b.learner.client import MockLearnerClient
from maca_b.learner.contract import CONTRACT_VERSION, AResult, LearnerStateRequest
from maca_b.policy.schemas import ACTIONS
from maca_b.service.app import ActionMemory, Settings, create_app, to_a_request, FeedbackRequest


def gen(llm="grounded"):
    return FeedbackGenerator(None, [], MockLLMClient(llm), FeedbackConfig())


def make(client=None, generator=None):
    return TestClient(create_app(Settings(), client=client or MockLearnerClient("low_engagement"),
                                 generator=generator or gen()))


BODY = {"session_id": "S1", "interaction_id": "I1", "text": "I removed the gridlines.", "concept": "CLUTTER"}


def test_health_and_config():
    with make() as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["ready"] is True and r.json()["contract_version"] == CONTRACT_VERSION
        cfg = c.get("/config").json()
        assert cfg["settings"]["ollama_model"] == "qwen2.5:7b-instruct" and cfg["feedback_config"]["gate"] is True
        assert c.get("/ready").status_code == 200


def test_feedback_returns_contract():
    with make() as c:
        r = c.post("/feedback", json=BODY)
    assert r.status_code == 200
    j = r.json()
    assert j["contract_version"] == CONTRACT_VERSION and j["action"] in ACTIONS
    assert set(j["phf"]) == {"bloom", "affective", "reflective"} and isinstance(j["feedback"], str) and j["feedback"]
    assert j["knowledge"]["concept"] == "CLUTTER"
    sv = j["meta"]["service"]
    assert sv["a_source"] == "mock" and sv["total_ms"] >= 0 and "feedback" in j["meta"]


@pytest.mark.parametrize("patch", [{"unknown_field": 1}, {"session_id": ""}, {"text": "x" * 4001},
                                   {"lang": "fr"}, {"recent_actions": ["NOT_AN_ACTION"]}, {"behavior": {"idle_ratio": 2}}])
def test_validation_rejects_bad_input(patch):
    with make() as c:
        assert c.post("/feedback", json={**BODY, **patch}).status_code == 422


class SpyClient:
    def __init__(self):
        self.seen = None

    def get_state(self, req):
        self.seen = req
        return AResult(response=None, source="fallback", error="down")


def test_extra_fields_not_forwarded_to_a_and_degraded_when_a_is_down():
    spy = SpyClient()
    with make(client=spy) as c:
        j = c.post("/feedback", json={**BODY, "problem_concept": "clutter", "recent_actions": ["GIVE_HINT"], "lang": "en"}).json()
    assert type(spy.seen) is LearnerStateRequest
    assert set(spy.seen.model_dump()) == set(LearnerStateRequest.model_fields)
    assert j["meta"]["degraded"] is True and j["phf"]["bloom"] == "Unknown" and j["phf"]["affective"] == "Unknown"
    assert j["meta"]["service"]["a_source"] == "fallback" and j["action"] in ACTIONS


def test_to_a_request_roundtrip():
    r = FeedbackRequest(session_id="s", interaction_id="i", text="t", concept="C", lang="id")
    assert to_a_request(r).model_dump() == LearnerStateRequest(session_id="s", interaction_id="i", text="t").model_dump()


def test_action_memory_keep_lru_and_drop():
    m = ActionMemory(max_sessions=2, keep=3)
    for a in ["A", "B", "C", "D"]:
        m.add("s1", a)
    assert m.get("s1") == ["B", "C", "D"]
    m.add("s2", "X")
    m.add("s3", "Y")                    # s1 paling lama tidak dipakai -> dibuang
    assert m.get("s1") == [] and m.get("s2") == ["X"] and m.get("s3") == ["Y"]
    assert m.drop("s2") is True and m.drop("s2") is False


def test_session_memory_is_recorded_and_deleted():
    with make() as c:
        a1 = c.post("/feedback", json=BODY).json()["action"]
        assert c.delete("/sessions/S1").json()["local_state_dropped"] is True
        assert c.delete("/sessions/S1").json()["local_state_dropped"] is False
        assert a1 in ACTIONS


def test_logs_do_not_contain_student_text(caplog):
    secret = "RAHASIA-MAHASISWA-7781"
    with caplog.at_level(logging.INFO, logger="maca_b.service"):
        with make() as c:
            c.post("/feedback", json={**BODY, "text": secret})
    assert "action=" in caplog.text and secret not in caplog.text


class Boom:
    llm = None
    cfg = FeedbackConfig()

    def generate(self, **kw):
        raise RuntimeError("detail-internal-rahasia")


def test_unexpected_error_gives_generic_500():
    with make(generator=Boom()) as c:
        r = c.post("/feedback", json=BODY)
    assert r.status_code == 500 and r.json() == {"detail": "internal error"} and "rahasia" not in r.text


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("B_RETRIEVER", "minilm")
    monkeypatch.setenv("B_GATE", "0")
    monkeypatch.setenv("B_RETRIES", "0")
    monkeypatch.setenv("B_A_MODE", "http")
    s = Settings.from_env()
    assert s.retriever == "minilm" and s.gate is False and s.retries == 0 and s.a_mode == "http"
    monkeypatch.delenv("B_RETRIEVER")
    assert Settings.from_env().retriever == "graph"