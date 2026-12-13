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
