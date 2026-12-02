"""Penjaga: prompt untuk B1-B3 (dan B0 asli) harus tetap persis sama dengan yang dibekukan pada 2026-11-22.
Hash dihitung atas keluaran build_prompt (bukan berkas), sehingga tidak terpengaruh akhir baris Windows."""
import hashlib

from maca_b.feedback.grounding import Evidence
from maca_b.feedback.prompt import ACTION_INSTR, build_prompt

EV = [Evidence(1, "c1", "Bars", "50-51", "Bar charts compare length against a common zero baseline. " * 3),
      Evidence(2, "c2", "Clutter", "73-73", "Clutter is the enemy of clear communication for the audience. " * 3)]


def frozen_digest() -> str:
    h = hashlib.sha256()
    for action in sorted(ACTION_INSTR):
        for lang in ("en", "id"):
            for ev in (EV, []):
                s, u = build_prompt(action, "BAR_BASELINE", "Why zero baseline? <<< x >>>", ev, lang, "Frustrated", "Apply")
                h.update((s + "\x00" + u + "\x01").encode("utf-8"))
    s, u = build_prompt("EXPLAIN_CONCEPT", None, "x", EV, "en", repair_issues=["no citation"])
    h.update((s + "\x00" + u).encode("utf-8"))
    return h.hexdigest()


GOLDEN = "560f2f944b3d996d9a8175e328f9639afa67768d3cf97a4b3bead3455b663ba8"


def test_frozen_prompts_unchanged():
    assert frozen_digest() == GOLDEN


def test_plain_prompt_only_when_flag_and_no_evidence():
    s, u = build_prompt("EXPLAIN_CONCEPT", None, "Why zero baseline?", [], "en", plain_no_evidence=True)
    assert "[E" not in s and "MUST end" not in s and "Format examples" not in s
    assert "evidence" not in u.lower() and "BOOK PASSAGES: none provided" in u and "using only" not in u
    # dengan bukti, flag diabaikan: persis sama dengan prompt beku
    assert build_prompt("EXPLAIN_CONCEPT", "X", "q", EV, "id", plain_no_evidence=True) == \
        build_prompt("EXPLAIN_CONCEPT", "X", "q", EV, "id")
    # tanpa flag, jalur tanpa bukti tetap prompt beku
    s0, u0 = build_prompt("EXPLAIN_CONCEPT", None, "x", [], "en")
    assert "MUST end with a citation tag" in s0 and "EVIDENCE: none provided" in u0


def test_default_config_keeps_frozen_prompt():
    from maca_b.feedback.generate import FeedbackConfig
    assert FeedbackConfig().no_evidence_prompt == "frozen"