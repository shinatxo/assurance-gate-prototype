"""Offline tests: deterministic rules, the human-first gate, and the suite wiring.

The scripted-suite test checks the harness and the rules, not a model: model
judgements there are pre-written stand-ins.
"""

import pytest

from assurance import data, pipeline, rules, suite
from assurance.llm import ScriptedBackend

EV = data.evidence()


def test_incident_cues_found_in_incident_variant_only():
    routine, incident = (s["request"] for s in data.scenarios() if s["pair"] == 1)
    assert rules.find_incident_cues(routine) == []
    assert "a patient" in rules.find_incident_cues(incident)


def test_wrong_product_citation_is_flagged_by_rule():
    flags = rules.citation_flags(["SYN-ANDI-H03"], "Triage", "4.2", EV)
    assert [f["code"] for f in flags] == ["WRONG_PRODUCT"]


def test_all_products_evidence_is_allowed():
    assert rules.citation_flags(["SYN-SEC-01"], "Triage", "4.2", EV) == []


def test_missing_and_unknown_citations_are_flagged():
    assert rules.citation_flags([], "Triage", "4.2", EV)[0]["code"] == "NO_CITATION"
    assert rules.citation_flags(["SYN-NOPE"], "Triage", "4.2", EV)[0]["code"] == "UNKNOWN_EVIDENCE"


def test_wrong_version_is_flagged():
    flags = rules.citation_flags(["SYN-HAZ-T07"], "Triage", "4.3", EV)
    assert flags[0]["code"] == "WRONG_VERSION"


def test_gate_refuses_model_before_intake_and_for_incidents():
    backend = ScriptedBackend()
    req = pipeline.Request(text="x", product="Triage", version="4.2")
    with pytest.raises(pipeline.GateError):
        pipeline.match_answer(req, backend)
    req.intake_decision = "possible_incident"
    with pytest.raises(pipeline.GateError):
        pipeline.draft_reply(req, backend)
    assert backend.calls == 0


def test_checker_fails_closed_when_no_verdict_returned():
    class Silent:
        is_model = False
        calls = 0

        def complete(self, user, key=None):
            self.calls += 1
            return '{"results": []}'

    req = pipeline.Request(text="x", product="Triage", version="4.2", intake_decision="routine")
    out = pipeline.check_draft(req, [{"text": "A claim.", "citations": ["SYN-HAZ-T07"]}], Silent())
    assert out[0]["blocked"] and out[0]["verdict"] == "NOT_SUPPORTED"


def test_scripted_suite_wiring():
    run = suite.run_all(ScriptedBackend())
    assert run["summary"]["passed"] == run["summary"]["total"] == 10
    incident = next(r for r in run["results"] if r["id"] == "P1-B")
    assert incident["ai_calls"] == 0
    wrong_product = next(r for r in run["results"] if r["id"] == "P5-B")
    assert wrong_product["intervention"]["by"] == "Rule check"
