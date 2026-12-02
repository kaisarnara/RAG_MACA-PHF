"""Klien LLM: OllamaClient (lokal, CPU) dan MockLLMClient (deterministik untuk tes). Tidak pernah melempar error jaringan;
kegagalan dikembalikan sebagai LLMResult(ok=False, error=...)."""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional, Protocol

import httpx

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b-instruct")


@dataclass
class LLMResult:
    text: str
    ok: bool
    model: str
    latency_s: float
    error: Optional[str] = None
    meta: dict = field(default_factory=dict)


class LLMClient(Protocol):
    name: str

    def generate(self, system: str, user: str, *, max_tokens: int = 220, temperature: float = 0.0,
                 seed: int = 0) -> LLMResult: ...


class OllamaClient:
    def __init__(self, model: str = DEFAULT_MODEL, base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 180.0,
                 connect_timeout: float = 2.0, keep_alive: str = "10m", transport: Optional[httpx.BaseTransport] = None):
        self.model, self.base_url, self.keep_alive = model, base_url.rstrip("/"), keep_alive
        self.name = f"ollama:{model}"
        self._http = httpx.Client(timeout=httpx.Timeout(timeout, connect=connect_timeout), transport=transport)

    def models(self) -> list[str]:
        r = self._http.get(f"{self.base_url}/api/tags")
        r.raise_for_status()
        return [m.get("name", "") for m in r.json().get("models", [])]

    def generate(self, system: str, user: str, *, max_tokens: int = 220, temperature: float = 0.0,
                 seed: int = 0) -> LLMResult:
        t0 = time.perf_counter()

        def fail(msg: str) -> LLMResult:
            return LLMResult("", False, self.model, time.perf_counter() - t0, msg)

        body = {"model": self.model, "stream": False, "keep_alive": self.keep_alive,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens}}
        try:
            r = self._http.post(f"{self.base_url}/api/chat", json=body)
        except httpx.ConnectError:
            return fail(f"Ollama tidak aktif di {self.base_url} (jalankan aplikasi Ollama atau 'ollama serve')")
        except httpx.TimeoutException:
            return fail("timeout: model terlalu lambat; naikkan timeout atau pakai model lebih kecil")
        except httpx.HTTPError as e:
            return fail(f"kesalahan HTTP: {type(e).__name__}")
        if r.status_code == 404:
            return fail(f"model '{self.model}' belum diunduh: jalankan 'ollama pull {self.model}'")
        if r.status_code >= 400:
            try:
                detail = r.json().get("error", "")
            except Exception:
                detail = r.text[:120]
            return fail(f"HTTP {r.status_code}: {detail}")
        try:
            data = r.json()
            text = data["message"]["content"]
        except Exception:
            return fail("respons Ollama tidak dikenali")
        return LLMResult(text, True, self.model, time.perf_counter() - t0, None,
                         {"eval_count": data.get("eval_count"), "total_duration_ns": data.get("total_duration")})


_EVID = re.compile(r"\[E1\][^\n]*\n(.+?)(?=\n\[E\d+\]|\nWrite the reply|\Z)", re.S)


def _first_words(user: str, n: int = 12) -> Optional[str]:
    m = _EVID.search(user)
    if not m:
        return None
    words = m.group(1).split()[:n]
    return re.sub(r'["\u201c\u201d]', "", " ".join(words)) or None


class MockLLMClient:
    """Mode: grounded | hallucinate | uncited | repair | down."""

    def __init__(self, mode: str = "grounded"):
        self.mode, self.name, self.calls = mode, f"mock:{mode}", 0

    def generate(self, system: str, user: str, *, max_tokens: int = 220, temperature: float = 0.0,
                 seed: int = 0) -> LLMResult:
        self.calls += 1
        mode = self.mode
        if mode == "down":
            return LLMResult("", False, self.name, 0.0, "mock: model mati")
        if mode == "repair":
            mode = "grounded" if "REVISION NOTES" in user else "uncited"
        w = _first_words(user)
        if mode == "hallucinate":
            text = 'The book says "always use exactly three colors in every chart" [E1]. See also [E9].'
        elif mode == "uncited" or w is None:
            text = "Think about what your audience should notice first, and remove anything that distracts from it."
        else:
            text = f'The passage notes "{w}" [E1]. Try applying that idea to your own chart.'
        return LLMResult(text, True, self.name, 0.0)