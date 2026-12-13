"""Smoke test the Streamlit app in scripted mode (no AWS needed)."""

import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_runs_suite_and_walkthrough_in_scripted_mode():
    os.environ["BACKEND"] = "scripted"
    os.environ["ASSURANCE_NO_SAVE"] = "1"
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception

    run_button = next(b for b in at.button if b.label == "Run all 10 tests")
    run_button.click().run()
    assert not at.exception
    assert any(m.value == "10/10" for m in at.metric)

    start = next(b for b in at.button if b.label == "Start this request")
    start.click().run()
    record = next(b for b in at.button if b.label == "Record intake decision")
    record.click().run()
    assert not at.exception
    suggest = next(b for b in at.button if b.label == "Suggest an approved answer")
    suggest.click().run()
    draft = next(b for b in at.button if b.label == "Draft a cited reply")
    draft.click().run()
    check = next(b for b in at.button if b.label == "Run the checker")
    check.click().run()
    assert not at.exception
    approve = next(b for b in at.button if b.label == "Approve reply")
    assert approve.disabled  # locked until flags resolved and boxes ticked


def test_app_override_path_only_for_model_flags():
    """Regression test (review, 13 Dec): a rule-flagged claim is removed, a model-flagged
    claim can be kept only with a reason, and the override is written to the audit trail."""
    os.environ["BACKEND"] = "scripted"
    os.environ["ASSURANCE_NO_SAVE"] = "1"
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    for label in ["Start this request", "Record intake decision", "Suggest an approved answer", "Draft a cited reply"]:
        next(b for b in at.button if b.label == label).click().run()
    w = at.session_state["walk"]
    first = w["draft"]["claims"][0]
    w["check"] = [
        {"n": 1, "text": first["text"], "citations": first["citations"], "flags": [],
         "verdict": "SUPPORTED", "verdict_reason": "ok", "blocked": False},
        {"n": 2, "text": "Claim two.", "citations": ["SYN-SOP-T03"],
         "flags": [{"code": "NOT_SUPPORTED", "detail": "doubtful", "by": "model"}],
         "verdict": "NOT_SUPPORTED", "verdict_reason": "doubtful", "blocked": True},
        {"n": 3, "text": "Claim three.", "citations": ["SYN-ANDI-H03"],
         "flags": [{"code": "WRONG_PRODUCT", "detail": "Andi evidence", "by": "rule"}],
         "verdict": "SUPPORTED", "verdict_reason": "fine", "blocked": True},
    ]
    at.session_state["walk"] = w
    at.run()
    assert not at.exception
    radios = [r for r in at.radio if r.label.startswith("Claim")]
    assert [r.label[:7] for r in radios] == ["Claim 2"]  # no keep option for the rule-flagged claim
    radios[0].set_value(radios[0].options[1]).run()
    for cb in at.checkbox:
        cb.check()
    at.run()
    assert next(b for b in at.button if b.label == "Approve reply").disabled  # no reason yet
    next(t for t in at.text_input if t.label.startswith("Why the evidence supports claim 2")).input(
        "Opened SYN-SOP-T03: it states the review frequency."
    ).run()
    approve = next(b for b in at.button if b.label == "Approve reply")
    assert not approve.disabled
    approve.click().run()
    audit = at.session_state["walk"]["audit"]
    assert any("Kept claim 2 against the model checker" in a["action"] and "Reason: Opened SYN-SOP-T03" in a["action"] for a in audit)
    assert "Claim three." not in at.session_state["walk"]["done"]

