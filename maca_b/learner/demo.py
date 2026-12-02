"""Demo: python -m maca_b.learner.demo [--mode mock|http] [--scenario normal] [--url http://127.0.0.1:8000]"""
from __future__ import annotations

import argparse
import json

from .client import make_client
from .contract import Behavior, LearnerStateRequest
from .phf import map_to_phf

CASES = [
    ("I used a bar chart because it shows the focus on the audience message more clearly.",
     Behavior(hints=0, revisions=1, time_on_task=120, clicks=20, idle_ratio=0.1, seconds_since_previous=60)),
    ("not sure",
     Behavior(hints=4, revisions=3, time_on_task=300, clicks=60, chart_type_changes=4, idle_ratio=0.2)),
    ("Saya mengurangi garis grid karena terlalu berantakan, supaya pembaca fokus pada tren utama.",
     Behavior(hints=1, revisions=2, time_on_task=200, clicks=35, idle_ratio=0.6)),
    ("", Behavior()),
]

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["mock", "http"], default="mock")
ap.add_argument("--scenario", default="normal")
ap.add_argument("--url", default=None)
a = ap.parse_args()

kw = {"scenario": a.scenario} if a.mode == "mock" else ({"base_url": a.url} if a.url else {})
client = make_client(a.mode, **kw)
print(f"mode={a.mode} health={client.health()}")
for i, (text, beh) in enumerate(CASES, 1):
    req = LearnerStateRequest(session_id="S001", interaction_id=f"I{i:03d}", text=text, behavior=beh)
    res = client.get_state(req)
    out = map_to_phf(res, req)
    print(f"\n--- I{i:03d} source={res.source} latency={res.latency_ms:.0f}ms error={res.error}")
    if res.response:
        print("A.cognitive_state:", res.response.cognitive_state.model_dump())
        print("A.meta:", res.response.meta)
    print(json.dumps(out.model_dump(), indent=2, ensure_ascii=False))