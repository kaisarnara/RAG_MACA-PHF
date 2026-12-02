import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from maca_b.learner.client import HttpLearnerClient, MockLearnerClient
from maca_b.learner.contract import (CONTRACT_VERSION, AResult, Behavior, LearnerStateRequest,
                                     LearnerStateResponse)
from maca_b.learner.phf import PHFConfig, map_to_phf, reflective_proxy

EXAMPLE = {
    "session_id": "S001", "interaction_id": "I001",
    "cognitive_state": {"knowledge": 0.4721, "engagement": 0.842, "cognitive_load": None, "competence": None},
    "gating": {"text": 0.0546, "visualization": 0.1617, "behavior": 0.1362, "time": 0.5905, "context": 0.057},
    "meta": {"step_index": 0, "bloom": "Apply", "gate_mode": "state", "trained_on": "synthetic", "scenario": "cue"},
}


def req(iid="I001", text="because the audience needs focus", **beh):
    return LearnerStateRequest(session_id="S001", interaction_id=iid, text=text, behavior=Behavior(**beh))


def ok_result(resp_dict):
    return AResult(response=LearnerStateResponse.model_validate(resp_dict), source="mock")


# ---------- skema ----------
def test_real_example_parses_with_nulls():
    r = LearnerStateResponse.model_validate(EXAMPLE)
    assert r.cognitive_state.cognitive_load is None and r.cognitive_state.competence is None


def test_extra_fields_tolerated():
    d = json.loads(json.dumps(EXAMPLE))
    d["cognitive_state"]["z"] = [0.1, 0.2]
    d["bloom_probs"] = {"Apply": 0.6}
    assert LearnerStateResponse.model_validate(d).meta["bloom"] == "Apply"


# ---------- mock ----------
def test_mock_idempotent_and_deterministic():
    c1, c2 = MockLearnerClient(seed=1), MockLearnerClient(seed=1)
    a = c1.get_state(req("I001"))
    assert c1.get_state(req("I001", text="teks lain")).response == a.response  # idempoten per interaction_id
    assert c2.get_state(req("I001")).response == a.response                     # deterministik per seed
    assert a.response.cognitive_state.competence is None


def test_mock_scenarios():
    assert MockLearnerClient("all_null").get_state(req()).response.cognitive_state.engagement is None
    assert "bloom" not in MockLearnerClient("no_bloom").get_state(req()).response.meta
    r = MockLearnerClient("out_of_range").get_state(req())
    assert r.response is None and r.source == "fallback" and "invalid_response" in r.error
    d = MockLearnerClient("down").get_state(req())
    assert d.response is None and d.error == "mock_down"


# ---------- PHF ----------
@pytest.mark.parametrize("eng,beh,expected", [
    (0.84, {}, "Engaged"),
    (0.84, {"hints": 5}, "Engaged"),
    (0.20, {"hints": 4}, "Frustrated"),
    (0.20, {"hints": 4, "idle_ratio": 0.8}, "Bored"),
    (0.20, {}, "Bored"),
    (0.50, {"revisions": 3}, "Confused"),
    (0.50, {}, "Neutral"),
    (None, {}, "Unknown"),
])
def test_affective_rules(eng, beh, expected):
    d = json.loads(json.dumps(EXAMPLE))
    d["cognitive_state"]["engagement"] = eng
    out = map_to_phf(ok_result(d), req(**beh))
    assert out.phf.affective == expected


def test_bloom_from_A_only():
    out = map_to_phf(ok_result(EXAMPLE), req())
    assert out.phf.bloom == "Apply" and out.bloom_source == "A_meta" and not out.degraded
    d = json.loads(json.dumps(EXAMPLE)); d["meta"].pop("bloom")
    out = map_to_phf(ok_result(d), req())
    assert out.phf.bloom == "Unknown" and out.degraded
    d["meta"]["bloom"] = "apply"                      # huruf kecil diterima
    assert map_to_phf(ok_result(d), req()).phf.bloom == "Apply"
    d["meta"]["bloom"] = "Mastery"                    # tak dikenal
    assert map_to_phf(ok_result(d), req()).phf.bloom == "Unknown"


def test_cognitive_load_and_competence_ignored():
    a = map_to_phf(ok_result(EXAMPLE), req())
    d = json.loads(json.dumps(EXAMPLE))
    d["cognitive_state"]["cognitive_load"] = 0.99
    d["cognitive_state"]["competence"] = 0.01
    assert map_to_phf(ok_result(d), req()).phf == a.phf


def test_A_down_still_gives_reflective():
    out = map_to_phf(AResult(response=None, source="fallback", error="timeout"), req())
    assert out.phf.bloom == "Unknown" and out.phf.affective == "Unknown"
    assert out.phf.reflective is not None and out.degraded
    assert out.contract_version == CONTRACT_VERSION


def test_reflective_proxy_bounds_and_order():
    cfg = PHFConfig()
    assert reflective_proxy("", cfg) is None
    low = reflective_proxy("not sure", cfg)
    high = reflective_proxy("I removed the clutter because the audience should focus on the message " * 3, cfg)
    assert 0 <= low < high <= 1


# ---------- HTTP (server palsu lokal) ----------
def serve(handler_cls):
    srv = HTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def test_http_success_and_health():
    seen = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
        def do_POST(self):
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(EXAMPLE).encode())

    srv, url = serve(H)
    c = HttpLearnerClient(url, timeout=2)
    assert c.health()
    r = c.get_state(req())
    srv.shutdown()
    assert r.source == "http" and r.response.meta["bloom"] == "Apply"
    assert seen["body"]["visualization"] == {} and seen["body"]["behavior"]["hints"] == 0


def test_http_500_retries_then_falls_back():
    n = {"c": 0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            n["c"] += 1
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(500); self.end_headers()

    srv, url = serve(H)
    c = HttpLearnerClient(url, timeout=2, retries=1, backoff=0.01)
    r = c.get_state(req())
    srv.shutdown()
    assert r.response is None and r.error == "http_500" and n["c"] == 2


def test_http_422_no_retry():
    n = {"c": 0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            n["c"] += 1
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(422); self.end_headers(); self.wfile.write(b'{"detail":"x"}')

    srv, url = serve(H)
    r = HttpLearnerClient(url, timeout=2, retries=2).get_state(req())
    srv.shutdown()
    assert n["c"] == 1 and r.error.startswith("http_422")


def test_http_unreachable_fallback_and_circuit_breaker():
    c = HttpLearnerClient("http://127.0.0.1:9", timeout=0.5, retries=0, breaker_threshold=2, breaker_cooldown=60)
    r1, r2, r3 = c.get_state(req("I1")), c.get_state(req("I2")), c.get_state(req("I3"))
    assert r1.response is None and r1.error.startswith(("connect_error", "timeout"))
    assert r3.error == "circuit_open"
    assert not c.health()


def test_http_garbage_body_falls_back():
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200); self.end_headers(); self.wfile.write(b"<html>oops</html>")

    srv, url = serve(H)
    r = HttpLearnerClient(url, timeout=2).get_state(req())
    srv.shutdown()
    assert r.response is None and r.error == "invalid_json"
