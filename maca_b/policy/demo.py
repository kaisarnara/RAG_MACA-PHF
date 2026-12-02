"""Demo: python -m maca_b.policy.demo"""
from __future__ import annotations

import itertools
import json
from collections import Counter

from ..learner.client import MockLearnerClient
from ..learner.contract import Behavior, LearnerStateRequest
from ..learner.phf import map_to_phf
from .policy import build_output, build_policy_input, decide
from .rules import RULES
from .schemas import PolicyInput

print("== Contoh tangan ==")
EX = [
    ("Contoh dari PDF: Apply + masalah clutter", dict(bloom="Apply", affective="Engaged", reflective=0.5,
                                                      knowledge=0.5, problem_concept="clutter")),
    ("Frustrasi, bantuan belum banyak", dict(bloom="Understand", affective="Frustrated", hints_used=1)),
    ("Frustrasi, bantuan habis", dict(bloom="Understand", affective="Frustrated", hints_used=4)),
    ("Bosan dan mampu", dict(bloom="Analyze", affective="Bored")),
    ("Apply tapi tidak bisa menjelaskan", dict(bloom="Apply", affective="Neutral", reflective=0.1)),
    ("A mati (semua Unknown)", dict()),
    ("Ulang GIVE_HINT 2x", dict(bloom="Understand", affective="Frustrated", recent_actions=["GIVE_HINT", "GIVE_HINT"])),
]
for name, kw in EX:
    d = decide(PolicyInput(**kw))
    print(f"- {name}: {d.action}  [{d.rule_id}]" + (f"  adj={d.adjustments}" if d.adjustments else ""))

print("\n== Cakupan aturan pada grid sintetis (bukan data nyata) ==")
blooms = ["Unknown", "Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
affs = ["Unknown", "Engaged", "Neutral", "Confused", "Frustrated", "Bored"]
refl = [None, 0.1, 0.5, 0.9]
know = [None, 0.3, 0.9]
prob = [None, "clutter"]
hints = [0, 4]
revs = [0, 4]
fires = Counter(); acts = Counter(); n = 0
for b, a, r, k, p, h, v in itertools.product(blooms, affs, refl, know, prob, hints, revs):
    d = decide(PolicyInput(bloom=b, affective=a, reflective=r, knowledge=k, problem_concept=p,
                           hints_used=h, revisions_used=v))
    fires[d.rule_id] += 1; acts[d.action] += 1; n += 1
print(f"{n} kombinasi")
for r in RULES:
    print(f"  {r.id:<26} {fires[r.id]:>5}  -> {r.action}")
print("Distribusi aksi:", dict(acts))
print("Catatan: ini hanya memeriksa bahwa aturan terjangkau, BUKAN ukuran kualitas kebijakan.")

print("\n== End-to-end dengan mock A ==")
client = MockLearnerClient("low_engagement")
req = LearnerStateRequest(session_id="S9", interaction_id="I1",
                          text="I removed the gridlines because the audience should focus on the trend.",
                          behavior=Behavior(hints=1, revisions=1, idle_ratio=0.1))
res = client.get_state(req)
an = map_to_phf(res, req)
inp = build_policy_input(res, req, an, concept="Focus", problem_concept="clutter")
dec = decide(inp)
print(json.dumps(build_output(an, dec, concept="Focus").model_dump(), indent=2, ensure_ascii=False))