"""Demo end-to-end: mock A -> PHF -> kebijakan -> retrieval -> umpan balik berlandaskan bukti.

  python -m maca_b.feedback.demo --ping
  python -m maca_b.feedback.demo --llm mock --retriever none
  python -m maca_b.feedback.demo --llm mock --retriever minilm
  python -m maca_b.feedback.demo --llm ollama --model qwen2.5:3b-instruct --retriever graph_hybrid
  python -m maca_b.feedback.demo --llm ollama --retriever graph_hybrid --no-gate     (lihat jawaban asli model + alasan)
"""
from __future__ import annotations

import argparse
import json
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from ..learner.client import MockLearnerClient
from ..learner.contract import Behavior, LearnerStateRequest
from ..learner.phf import map_to_phf
from ..policy.policy import build_output, build_policy_input, decide
from .generate import FeedbackConfig, FeedbackGenerator, attach_feedback, pointer_text
from .llm import DEFAULT_MODEL, MockLLMClient, OllamaClient

ap = argparse.ArgumentParser()
ap.add_argument("--pack", default="storytelling_with_data")
ap.add_argument("--llm", choices=["mock", "ollama", "none"], default="mock")
ap.add_argument("--mock-mode", default="grounded", choices=["grounded", "hallucinate", "uncited", "repair", "down"])
ap.add_argument("--model", default=DEFAULT_MODEL)
ap.add_argument("--timeout", type=float, default=180.0)
ap.add_argument("--retriever", default="none", choices=["none", "bm25", "minilm", "e5", "graph", "graph_hybrid"])
ap.add_argument("--no-gate", action="store_true", help="tampilkan keluaran LLM apa adanya beserta laporan")
ap.add_argument("--ping", action="store_true", help="periksa Ollama dan daftar model, lalu keluar")
a = ap.parse_args()

if a.ping:
    c = OllamaClient(a.model, timeout=5.0)
    try:
        ms = c.models()
        print("Ollama aktif. Model terpasang:", ms or "(belum ada)")
        print(f"Model yang diminta '{a.model}':", "ADA" if a.model in ms else f"BELUM ada -> ollama pull {a.model}")
    except Exception as e:
        print(f"Ollama tidak terjangkau ({type(e).__name__}). Pasang/jalankan Ollama lalu ulangi.")
    raise SystemExit(0)

retriever, chunks = None, []
if a.retriever != "none":
    from ..knowledge.retrievers import build_all, load_chunks
    chunks, _ = load_chunks(a.pack)
    R = build_all(a.pack)
    if a.retriever.startswith("graph"):
        from ..knowledge.graph_retrieval import build_graph_retrievers, load_store
        R.update(build_graph_retrievers(R["minilm"], load_store(a.pack)))
    retriever = R[a.retriever]

llm = None if a.llm == "none" else (MockLLMClient(a.mock_mode) if a.llm == "mock" else OllamaClient(a.model, timeout=a.timeout))
gen = FeedbackGenerator(retriever, chunks, llm, FeedbackConfig(gate=not a.no_gate))

CASES = [
    ("I removed the gridlines because the audience should focus on the trend.", "clutter", "CLUTTER"),
    ("Kenapa sumbu y diagram batang saya harus mulai dari nol?", None, "BAR_BASELINE"),
    ("Saya bingung kapan harus pakai diagram lingkaran.", None, "AVOID_CHARTS"),
    ("Kapan sebaiknya saya menggunakan diagram garis untuk menyajikan data?", None, "POINTS_LINES"),
    ("Bagaimana cara menyampaikan informasi utama melalui visualisasi data?", None, "MODEL_VISUALS"),
]
client = MockLearnerClient("low_engagement")
for i, (text, problem, concept) in enumerate(CASES, start=1):
    req = LearnerStateRequest(session_id="S1", interaction_id=f"I{i}", text=text,
                              behavior=Behavior(hints=1, revisions=1, idle_ratio=0.1))
    res = client.get_state(req)
    an = map_to_phf(res, req)
    dec = decide(build_policy_input(res, req, an, concept=concept, problem_concept=problem))
    fb = gen.generate(action=dec.action, student_text=text, concept=concept, affective=an.phf.affective, bloom=an.phf.bloom)
    out = attach_feedback(build_output(an, dec, concept=concept), fb)
    print(f"\n=== Kasus {i}: {text}")
    print(f"aksi={dec.action} [{dec.rule_id}] | bukti={fb.meta.get('evidence')} | mode={fb.mode} | "
          f"grounded={fb.grounding['passed']} | percobaan={fb.meta.get('attempts')} | llm={fb.meta.get('llm_latency_s', '-')}s")
    print("feedback :", pointer_text(fb.text, fb.citations))
    if fb.grounding["issues"]:
        print("masalah  :", fb.grounding["issues"])
    if "rejected_text" in fb.meta:
        print("ditolak  :", fb.meta["rejected_text"])
        print("alasan   :", fb.meta["rejected_issues"])
    if i == 1:
        print("\nKontrak lengkap (kasus 1):")
        print(json.dumps(out.model_dump(), indent=2, ensure_ascii=False))