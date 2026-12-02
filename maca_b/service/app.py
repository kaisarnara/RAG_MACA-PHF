"""Layanan HTTP B (FastAPI). Satu panggilan POST /feedback menjalankan:
A -> pemetaan PHF -> kebijakan aturan -> retrieval -> umpan balik berlandaskan bukti -> BOutput (kontrak ke C).

  uvicorn maca_b.service.app:app --host 127.0.0.1 --port 8100

Konfigurasi lewat variabel lingkungan (lihat Settings). Keluaran mengikuti kontrak "phf-contract/0.1".
Catatan jujur tentang konfigurasi bawaan: layanan memakai gate=True dan retries=1 (fallback ekstraktif bila pemeriksaan
groundedness gagal). Konfigurasi itu BELUM dievaluasi; evaluasi akhir B0-B3 memakai gate=False, retries=0.
Log tidak memuat teks mahasiswa. Satu permintaan diproses pada satu waktu (kunci), karena LLM lokal memang berurutan.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import Field

from ..feedback.generate import FeedbackConfig, FeedbackGenerator, attach_feedback
from ..feedback.llm import MockLLMClient, OllamaClient
from ..learner.client import make_client
from ..learner.contract import CONTRACT_VERSION, LearnerStateRequest
from ..learner.phf import map_to_phf
from ..policy.policy import build_output, build_policy_input, decide
from ..policy.schemas import Action, BOutput

log = logging.getLogger("maca_b.service")

MAX_TEXT = 4000
EXTRA_FIELDS = {"concept", "problem_concept", "recent_actions", "lang"}


# ---------------------------------------------------------------- konfigurasi
def _b(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    a_mode: str = "mock"                 # mock | http
    a_url: str = "http://127.0.0.1:8000"
    a_scenario: str = "low_engagement"   # hanya untuk mode mock
    llm: str = "ollama"                  # ollama | mock | none
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    llm_timeout: float = 60.0
    retriever: str = "graph"             # none | bm25 | minilm | e5 | graph | graph_hybrid
    pack: str = "storytelling_with_data"
    gate: bool = True
    retries: int = 1

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ
        d = cls()
        return cls(a_mode=e.get("B_A_MODE", d.a_mode), a_url=e.get("MACA_A_URL", d.a_url),
                   a_scenario=e.get("B_A_SCENARIO", d.a_scenario), llm=e.get("B_LLM", d.llm),
                   ollama_url=e.get("OLLAMA_URL", d.ollama_url), ollama_model=e.get("OLLAMA_MODEL", d.ollama_model),
                   llm_timeout=float(e.get("B_LLM_TIMEOUT", d.llm_timeout)), retriever=e.get("B_RETRIEVER", d.retriever),
                   pack=e.get("B_PACK", d.pack), gate=_b("B_GATE", "1"), retries=int(e.get("B_RETRIES", d.retries)))


def build_client(s: Settings):
    if s.a_mode == "mock":
        return make_client("mock", scenario=s.a_scenario)
    return make_client("http", base_url=s.a_url)


def build_generator(s: Settings) -> FeedbackGenerator:
    retriever, chunks = None, []
    if s.retriever != "none":
        from ..knowledge.retrievers import build_all, load_chunks
        chunks, _ = load_chunks(s.pack)
        R = build_all(s.pack)
        if s.retriever.startswith("graph"):
            from ..knowledge.graph_retrieval import build_graph_retrievers, load_store
            R.update(build_graph_retrievers(R["minilm"], load_store(s.pack)))
        retriever = R[s.retriever]
    if s.llm == "none":
        llm = None
    elif s.llm == "mock":
        llm = MockLLMClient("grounded")
    else:
        llm = OllamaClient(s.ollama_model, base_url=s.ollama_url, timeout=s.llm_timeout)
    return FeedbackGenerator(retriever, chunks, llm, FeedbackConfig(gate=s.gate, retries=s.retries))


# ---------------------------------------------------------------- state sesi (hanya untuk penjaga pengulangan)
class ActionMemory:
    """Aksi terakhir per sesi, di memori proses, dengan batas jumlah sesi (LRU). Hilang saat layanan restart."""

    def __init__(self, max_sessions: int = 1000, keep: int = 3):
        self._d: OrderedDict[str, list[str]] = OrderedDict()
        self._lock = threading.Lock()
        self.max_sessions, self.keep = max_sessions, keep

    def get(self, sid: str) -> list[str]:
        with self._lock:
            return list(self._d.get(sid, []))

    def add(self, sid: str, action: str) -> None:
        with self._lock:
            acts = self._d.pop(sid, [])
            acts.append(action)
            self._d[sid] = acts[-self.keep:]
            while len(self._d) > self.max_sessions:
                self._d.popitem(last=False)

    def drop(self, sid: str) -> bool:
        with self._lock:
            return self._d.pop(sid, None) is not None


# ---------------------------------------------------------------- skema permintaan
class FeedbackRequest(LearnerStateRequest):
    """Permintaan ke A ditambah petunjuk untuk B. Field tambahan TIDAK diteruskan ke A."""
    text: str = Field("", max_length=MAX_TEXT)
    concept: Optional[str] = Field(None, max_length=120)          # konsep yang dibahas (sumbernya belum disepakati)
    problem_concept: Optional[str] = Field(None, max_length=120)  # konsep yang tampak dilanggar; None = tidak diketahui
    recent_actions: Optional[list[Action]] = Field(None, max_length=10)  # bila None, B memakai ingatan sesinya sendiri
    lang: Optional[Literal["en", "id"]] = None                    # bila None, dideteksi dari teks


def to_a_request(req: FeedbackRequest) -> LearnerStateRequest:
    return LearnerStateRequest(**req.model_dump(exclude=EXTRA_FIELDS))


# ---------------------------------------------------------------- alur utama
def run_pipeline(req: FeedbackRequest, client, gen: FeedbackGenerator, memory: ActionMemory, retriever_name: str) -> BOutput:
    t0 = time.perf_counter()
    base = to_a_request(req)
    res = client.get_state(base)
    an = map_to_phf(res, base)
    recent = req.recent_actions if req.recent_actions is not None else memory.get(req.session_id)
    dec = decide(build_policy_input(res, base, an, concept=req.concept, problem_concept=req.problem_concept,
                                    recent_actions=recent))
    fb = gen.generate(action=dec.action, student_text=req.text, concept=req.concept, lang=req.lang,
                      affective=an.phf.affective, bloom=an.phf.bloom)
    out = attach_feedback(build_output(an, dec, concept=req.concept), fb)
    memory.add(req.session_id, dec.action)
    service = {"a_source": res.source, "a_error": res.error, "a_latency_ms": round(res.latency_ms, 1),
               "retriever": retriever_name, "lang": fb.meta.get("lang"), "feedback_mode": fb.mode,
               "total_ms": round((time.perf_counter() - t0) * 1000, 1)}
    log.info("session=%s interaction=%s action=%s rule=%s a=%s mode=%s grounded=%s total_ms=%s", req.session_id,
             req.interaction_id, dec.action, dec.rule_id, res.source, fb.mode, fb.grounding.get("passed"),
             service["total_ms"])
    return out.model_copy(update={"meta": {**out.meta, "service": service}})


# ---------------------------------------------------------------- aplikasi
def create_app(settings: Optional[Settings] = None, *, client=None, generator: Optional[FeedbackGenerator] = None) -> FastAPI:
    """client/generator boleh disuntikkan (untuk tes). Bila tidak, dibangun dari Settings saat aplikasi mulai."""
    s = settings or Settings.from_env()
    if not log.handlers:                       # uvicorn tidak menampilkan log aplikasi pada level INFO
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
    memory = ActionMemory()
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.client = client if client is not None else build_client(s)
        app.state.gen = generator if generator is not None else build_generator(s)
        app.state.ready = True
        log.info("B siap: retriever=%s llm=%s a_mode=%s", s.retriever, s.llm, s.a_mode)
        yield
        close = getattr(app.state.client, "close", None)
        if callable(close):
            close()

    app = FastAPI(title="MACA-PHF B", version=CONTRACT_VERSION, lifespan=lifespan)
    app.state.ready = False

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "ready": bool(app.state.ready), "contract_version": CONTRACT_VERSION}

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        if not app.state.ready:
            raise HTTPException(503, "belum siap")
        c, g = app.state.client, app.state.gen
        a_ok = c.health() if hasattr(c, "health") else True
        llm = g.llm
        llm_ok: Optional[bool] = None
        if llm is not None and hasattr(llm, "models"):
            try:
                llm_ok = any(m == s.ollama_model for m in llm.models())
            except Exception:
                llm_ok = False
        body = {"a_reachable": a_ok, "llm_model_present": llm_ok}
        if llm_ok is False:
            raise HTTPException(503, detail=body)
        return body        # A yang mati bukan alasan 503: B tetap bisa melayani dengan PHF Unknown

    @app.get("/config")
    def config() -> dict[str, Any]:
        d = asdict(s)
        g = app.state.gen if getattr(app.state, "gen", None) is not None else None
        return {"contract_version": CONTRACT_VERSION, "settings": d,
                "feedback_config": {"gate": g.cfg.gate, "retries": g.cfg.retries, "k_evidence": g.cfg.k_evidence} if g else None,
                "note": "gate/retries layanan berbeda dari konfigurasi eksperimen (gate=False, retries=0)"}

    @app.post("/feedback", response_model=BOutput)
    def feedback(req: FeedbackRequest) -> BOutput:
        if not app.state.ready:
            raise HTTPException(503, "belum siap")
        try:
            with lock:
                return run_pipeline(req, app.state.client, app.state.gen, memory, s.retriever)
        except HTTPException:
            raise
        except Exception:
            log.exception("kegagalan tak terduga session=%s interaction=%s", req.session_id, req.interaction_id)
            raise HTTPException(500, "internal error")

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str) -> dict[str, Any]:
        had = memory.drop(session_id)
        c = app.state.client
        upstream = c.delete_session(session_id) if hasattr(c, "delete_session") else None
        return {"session_id": session_id, "local_state_dropped": had, "upstream_deleted": upstream}

    return app


app = create_app()