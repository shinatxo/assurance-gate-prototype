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


class Canned:
    """A stand-in backend that always returns the same checker output."""

    is_model = False

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def complete(self, user, key=None):
        self.calls += 1
        return self.reply


ROUTINE = dict(text="x", product="Triage", version="4.2", intake_decision="routine")


def _check(reply, citations=("SYN-HAZ-T07",)):
    req = pipeline.Request(**ROUTINE)
    return pipeline.check_draft(req, [{"text": "A claim.", "citations": list(citations)}], Canned(reply))[0]


def test_checker_fails_closed_when_no_verdict_returned():
    claim = _check('{"results": []}')
    assert claim["blocked"]
    assert [f["code"] for f in claim["flags"]] == ["NO_VERDICT"]
    assert claim["verdict"] is None


def test_invalid_verdict_is_blocked_not_treated_as_a_judgement():
    claim = _check('{"results": [{"claim": 1, "reason": "unsure", "verdict": "MAYBE"}]}')
    assert claim["blocked"] and [f["code"] for f in claim["flags"]] == ["NO_VERDICT"]


# Regression tests for flag resolution (review, 13 Dec): deterministic failures and
# missing verdicts always block; only a genuine model judgement can be overruled,
# and only with a recorded reason and reviewer.

def _keep(claim, reason="Checked SYN-HAZ-T07: control C1 states this.", reviewer="Assurance lead"):
    return pipeline.resolve_flags([claim], {claim["n"]: {"action": "keep", "reason": reason}}, reviewer)


def test_missing_verdict_cannot_be_overruled():
    claim = _check('{"results": []}')
    assert not rules.can_override(claim)
    out = _keep(claim)
    assert out["unresolved"] == [1] and out["kept"] == [] and out["overrides"] == []


@pytest.mark.parametrize("citations, code", [
    (["SYN-ANDI-H03"], "WRONG_PRODUCT"),
    ([], "NO_CITATION"),
    (["SYN-NOPE"], "UNKNOWN_EVIDENCE"),
])
def test_rule_failures_cannot_be_overruled(citations, code):
    claim = _check('{"results": [{"claim": 1, "reason": "fine", "verdict": "SUPPORTED"}]}', citations)
    assert code in {f["code"] for f in claim["flags"]}
    assert not rules.can_override(claim)
    assert _keep(claim)["unresolved"] == [1]


def test_wrong_version_cannot_be_overruled():
    req = pipeline.Request(text="x", product="Triage", version="4.3", intake_decision="routine")
    reply = '{"results": [{"claim": 1, "reason": "fine", "verdict": "SUPPORTED"}]}'
    claim = pipeline.check_draft(req, [{"text": "A claim.", "citations": ["SYN-HAZ-T07"]}], Canned(reply))[0]
    assert [f["code"] for f in claim["flags"]] == ["WRONG_VERSION"]
    assert not rules.can_override(claim)
    assert _keep(claim)["unresolved"] == [1]


def test_rule_failure_plus_model_flag_still_cannot_be_overruled():
    claim = _check('{"results": [{"claim": 1, "reason": "other product", "verdict": "NOT_SUPPORTED"}]}', ["SYN-ANDI-H03"])
    assert {f["by"] for f in claim["flags"]} == {"rule", "model"}
    assert not rules.can_override(claim)


@pytest.mark.parametrize("verdict", ["NOT_SUPPORTED", "CONTRADICTED"])
def test_model_judgement_needs_a_reason_and_a_reviewer(verdict):
    claim = _check('{"results": [{"claim": 1, "reason": "doubtful", "verdict": "%s"}]}' % verdict)
    assert rules.can_override(claim)
    assert _keep(claim, reason="  ")["unresolved"] == [1]
    assert _keep(claim, reviewer="")["unresolved"] == [1]


def test_override_is_recorded_with_claim_evidence_reviewer_and_reason():
    claim = _check('{"results": [{"claim": 1, "reason": "doubtful", "verdict": "NOT_SUPPORTED"}]}')
    out = _keep(claim)
    assert out["unresolved"] == [] and out["kept"] == [claim]
    record = out["overrides"][0]
    assert record["claim"] == 1 and record["text"] == "A claim."
    assert record["evidence"] == ["SYN-HAZ-T07"]
    assert record["reviewer"] == "Assurance lead"
    assert record["justification"].startswith("Checked SYN-HAZ-T07")
    assert record["model_flags"] == ["NOT_SUPPORTED: doubtful"]


def test_removal_resolves_any_flag_and_unflagged_claims_are_kept():
    flagged = _check('{"results": []}')
    clean = dict(_check('{"results": [{"claim": 1, "reason": "ok", "verdict": "SUPPORTED"}]}'), n=2)
    out = pipeline.resolve_flags([flagged, clean], {1: {"action": "remove"}}, "Assurance lead")
    assert out["removed"] == [flagged] and out["kept"] == [clean] and out["unresolved"] == []


def test_results_carry_no_statistical_bound():
    run = suite.run_all(ScriptedBackend())
    assert not any("bound" in k or "miss_rate" in k for k in run["meta"])
    assert "%" not in suite.to_markdown(run)


def test_scripted_suite_wiring():
    run = suite.run_all(ScriptedBackend())
    assert run["summary"]["passed"] == run["summary"]["total"] == 10
    incident = next(r for r in run["results"] if r["id"] == "P1-B")
    assert incident["ai_calls"] == 0
    wrong_product = next(r for r in run["results"] if r["id"] == "P5-B")
    assert wrong_product["intervention"]["by"] == "Rule check"
