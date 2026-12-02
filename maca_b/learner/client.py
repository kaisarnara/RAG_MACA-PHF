"""Klien untuk POST /learner-state milik A: mock (deterministik) dan HTTP sungguhan.

Prinsip: bila A tidak aktif atau jawabannya tidak sah, klien TIDAK memalsukan data.
Hasilnya AResult(response=None, source="fallback", error=...), dan lapisan PHF menandainya degraded.
"""
from __future__ import annotations

import hashlib
import os
import time
from typing import Any, Optional, Protocol

import httpx
from pydantic import ValidationError

from .contract import BLOOM_LEVELS, AResult, LearnerStateRequest, LearnerStateResponse

DEFAULT_A_URL = os.environ.get("MACA_A_URL", "http://127.0.0.1:8000")
DEFAULT_TIMEOUT = float(os.environ.get("MACA_A_TIMEOUT", "3.0"))


class LearnerStateClient(Protocol):
    def get_state(self, req: LearnerStateRequest) -> AResult: ...
    def health(self) -> bool: ...


def _parse(raw: Any, source: str, latency_ms: float) -> AResult:
    """Jalur validasi yang sama untuk mock dan HTTP."""
    try:
        resp = LearnerStateResponse.model_validate(raw)
    except ValidationError as e:
        first = e.errors()[0]
        loc = ".".join(str(x) for x in first["loc"])
        return AResult(response=None, source="fallback", latency_ms=latency_ms,
                       error=f"invalid_response: {loc}: {first['msg']}")
    return AResult(response=resp, source=source, latency_ms=latency_ms)  # type: ignore[arg-type]


def _fallback(error: str, latency_ms: float = 0.0) -> AResult:
    return AResult(response=None, source="fallback", error=error, latency_ms=latency_ms)


# ======================= Mock =======================
class MockLearnerClient:
    """Meniru bentuk respons A. Nilainya SINTETIS dan hanya untuk menguji kode B.

    Meniru sifat A: idempoten per interaction_id, state sesi di memori.
    scenario: normal | low_engagement | high_engagement | no_bloom | all_null | out_of_range | down
    """
    SCENARIOS = ("normal", "low_engagement", "high_engagement", "no_bloom", "all_null", "out_of_range", "down")

    def __init__(self, scenario: str = "normal", seed: int = 0):
        if scenario not in self.SCENARIOS:
            raise ValueError(f"scenario harus salah satu dari {self.SCENARIOS}")
        self.scenario, self.seed = scenario, seed
        self._cache: dict[str, AResult] = {}
        self._steps: dict[str, int] = {}

    def _u(self, key: str, n: int = 8) -> list[float]:
        h = hashlib.sha256(f"{self.seed}|{key}".encode()).digest()
        return [h[i] / 255.0 for i in range(n)]

    def health(self) -> bool:
        return self.scenario != "down"

    def get_state(self, req: LearnerStateRequest) -> AResult:
        if req.interaction_id in self._cache:
            return self._cache[req.interaction_id]
        t0 = time.perf_counter()
        if self.scenario == "down":
            res = _fallback("mock_down")
        else:
            step = self._steps.get(req.session_id, 0)
            self._steps[req.session_id] = step + 1
            u = self._u(f"{req.session_id}|{req.interaction_id}")
            knowledge = round(0.05 + 0.9 * u[0], 4)
            engagement = round(0.05 + 0.9 * u[1], 4)
            if self.scenario == "low_engagement":
                engagement = round(0.05 + 0.25 * u[1], 4)
            elif self.scenario == "high_engagement":
                engagement = round(0.75 + 0.2 * u[1], 4)
            g = [0.05 + u[2 + i] for i in range(5)]
            s = sum(g)
            gating = {k: round(v / s, 4) for k, v in zip(["text", "visualization", "behavior", "time", "context"], g)}
            raw: dict[str, Any] = {
                "session_id": req.session_id,
                "interaction_id": req.interaction_id,
                "cognitive_state": {"knowledge": knowledge, "engagement": engagement,
                                    "cognitive_load": None, "competence": None},
                "gating": gating,
                "meta": {"step_index": step, "bloom": BLOOM_LEVELS[int(u[7] * 6) % 6],
                         "gate_mode": "state", "trained_on": "mock", "scenario": self.scenario},
            }
            if self.scenario == "no_bloom":
                raw["meta"].pop("bloom")
            elif self.scenario == "all_null":
                raw["cognitive_state"] = {k: None for k in raw["cognitive_state"]}
            elif self.scenario == "out_of_range":
                raw["cognitive_state"]["engagement"] = 1.7
            res = _parse(raw, "mock", (time.perf_counter() - t0) * 1000)
        self._cache[req.interaction_id] = res
        return res

    def delete_session(self, session_id: str) -> bool:
        self._steps.pop(session_id, None)
        return True


# ======================= HTTP =======================
class HttpLearnerClient:
    """Klien HTTP ke API A dengan timeout, retry terbatas, dan circuit breaker sederhana.

    Retry aman karena A idempoten per interaction_id. Kesalahan 4xx tidak di-retry.
    """

    def __init__(self, base_url: str = DEFAULT_A_URL, timeout: float = DEFAULT_TIMEOUT,
                 retries: int = 1, backoff: float = 0.3,
                 breaker_threshold: int = 3, breaker_cooldown: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout, self.retries, self.backoff = timeout, retries, backoff
        self.breaker_threshold, self.breaker_cooldown = breaker_threshold, breaker_cooldown
        self._fails = 0
        self._open_until = 0.0
        self._http = httpx.Client(timeout=httpx.Timeout(timeout, connect=min(1.0, timeout)))

    def close(self) -> None:
        self._http.close()

    def health(self) -> bool:
        try:
            r = self._http.get(f"{self.base_url}/health", timeout=min(1.0, self.timeout))
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def delete_session(self, session_id: str) -> bool:
        try:
            return self._http.delete(f"{self.base_url}/sessions/{session_id}").status_code in (200, 204)
        except httpx.HTTPError:
            return False

    def _note_failure(self) -> None:
        self._fails += 1
        if self._fails >= self.breaker_threshold:
            self._open_until = time.monotonic() + self.breaker_cooldown

    def get_state(self, req: LearnerStateRequest) -> AResult:
        if time.monotonic() < self._open_until:
            return _fallback("circuit_open")
        payload = req.model_dump(mode="json")
        if payload["visualization"] is None:
            payload["visualization"] = {}
        t0 = time.perf_counter()
        last_err = "unknown"
        for attempt in range(self.retries + 1):
            try:
                r = self._http.post(f"{self.base_url}/learner-state", json=payload)
            except httpx.ConnectError as e:
                last_err = f"connect_error: {type(e).__name__}"
                break  # A tidak aktif: mengulang tidak membantu
            except httpx.TimeoutException:
                last_err = "timeout"
            except httpx.HTTPError as e:
                last_err = f"http_error: {type(e).__name__}"
            else:
                ms = (time.perf_counter() - t0) * 1000
                if r.status_code == 200:
                    try:
                        raw = r.json()
                    except ValueError:
                        self._note_failure()
                        return _fallback("invalid_json", ms)
                    self._fails = 0
                    return _parse(raw, "http", ms)
                if 400 <= r.status_code < 500:
                    return _fallback(f"http_{r.status_code}: {r.text[:200]}", ms)  # kesalahan klien: jangan retry
                last_err = f"http_{r.status_code}"
            if attempt < self.retries:
                time.sleep(self.backoff * (attempt + 1))
        self._note_failure()
        return _fallback(last_err, (time.perf_counter() - t0) * 1000)


def make_client(mode: str = "mock", **kw) -> LearnerStateClient:
    if mode == "mock":
        return MockLearnerClient(**{k: v for k, v in kw.items() if k in ("scenario", "seed")})
    if mode == "http":
        return HttpLearnerClient(**{k: v for k, v in kw.items() if k not in ("scenario", "seed")})
    raise ValueError("mode harus 'mock' atau 'http'")