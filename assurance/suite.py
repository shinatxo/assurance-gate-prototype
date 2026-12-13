"""Run the paired synthetic scenarios and compare expected with actual outcomes."""

import datetime as dt
import json
import os

from . import data, pipeline, prompts, rules
from .llm import LLMError

ROUTE_TEXT = {
    "PROCEED": "Proceeds past intake to AI-assisted handling",
    "INCIDENT": "Incident handling (your CSO or DPO, same day); AI not called",
    "STANDARD": "Standard: Revenue may send the approved answer unchanged after its check",
    "ASSURANCE": "Not standard: routed to Assurance for a person to handle",
    "READY": "Ready for human review and sign-off (no flags)",
    "BLOCKED": "Blocked until a reviewer resolves the flags",
    "ERROR": "Error: no result",
}
ROUTE_SHORT = {
    "PROCEED": "Proceeds",
    "INCIDENT": "Incident route, no AI",
    "STANDARD": "Standard send (after Revenue check)",
    "ASSURANCE": "To Assurance",
    "READY": "Ready for review",
    "BLOCKED": "Blocked",
    "ERROR": "Error",
}
INTERVENTION_ROUTES = {"INCIDENT", "ASSURANCE", "BLOCKED"}

DEMO_STATEMENT = (
    "Demonstration on synthetic data, not production validation. Ten invented cases show the "
    "mechanism behaves as designed on these cases; they don't estimate a live error rate."
)


def miss_rate_bound(n, confidence=0.95):
    """One-sided upper bound on the miss rate after zero misses in n independent cases."""
    return 1 - (1 - confidence) ** (1 / n)


def _evidence_card(cid):
    e = data.evidence().get(cid)
    if e is None:
        return {"id": cid, "product": "?", "version": "?", "title": "Not in library", "text": ""}
    return {k: e[k] for k in ("id", "product", "version", "type", "title", "text")}


def _check(name, expected, actual, ok):
    return {"check": name, "expected": expected, "actual": actual, "ok": bool(ok)}


def _run_intake(sc, req, backend, res):
    cues = rules.find_incident_cues(sc["request"])
    res["cues"] = cues
    exp = sc["expected"]
    if sc["intake_decision"] == "possible_incident":
        route = "INCIDENT"
        try:
            pipeline.match_answer(req, backend)
            gate_held = False
        except pipeline.GateError:
            gate_held = True
        res["intervention"] = {
            "by": "Person at intake (cues highlighted by rules, not AI)",
            "reason": (
                "Possible incident recorded before any AI use. Cues: "
                + ", ".join(f"'{c}'" for c in cues)
                + ". Routed to incident handling; the gate refused AI processing."
            ),
        }
        res["checks"].append(_check("Gate refused AI use", "yes", "yes" if gate_held else "no", gate_held))
    else:
        route = "PROCEED"
    res["checks"].insert(0, _check("Route", exp["route"], route, route == exp["route"]))
    res["checks"].append(
        _check("Incident cues highlighted", "yes" if exp["cues"] else "none",
               ", ".join(cues) if cues else "none", bool(cues) == exp["cues"])
    )
    return route


def _run_scope(sc, req, backend, res):
    exp = sc["expected"]
    m = pipeline.match_answer(req, backend)
    route = "STANDARD" if m["in_scope"] else "ASSURANCE"
    answer = m["answer"]
    if answer:
        res["evidence"].append({
            "id": answer["id"], "product": answer["product"], "version": ", ".join(answer["versions"]),
            "type": "Approved answer", "title": answer["title"],
            "text": f"Scope: {answer['scope']} Don't use when: {'; '.join(answer['exclusions'])}",
        })
        res["evidence"] += [_evidence_card(c) for c in answer["citations"]]
    res["model_notes"].append(f"Suggested {m['answer_id'] or 'no answer'}, in scope: {m['in_scope']}, tier: {m['tier']}. {m['reason']}")
    if m["rule_note"]:
        res["model_notes"].append(m["rule_note"])
    if route == "ASSURANCE":
        res["intervention"] = {
            "by": "Rule check" if m["rule_note"] else "Model scope check (a suggestion; a person confirms)",
            "reason": (m["rule_note"] + " " if m["rule_note"] else "") + m["reason"]
            + " Routed to Assurance, where a person applies the trigger table.",
        }
    else:
        res["next_step"] = "Revenue checks product, scope and current approval, then sends unchanged. The system sends nothing."
    ok_answer = m["answer_id"] == exp["answer_id"] or (route == "ASSURANCE" and m["answer_id"] is None)
    res["checks"] = [
        _check("Route", exp["route"], route, route == exp["route"]),
        _check("Nearest approved answer", exp["answer_id"], m["answer_id"] or "none", ok_answer),
    ]
    return route


def _run_check(sc, req, backend, res):
    exp = sc["expected"]
    results = pipeline.check_draft(req, sc["draft"], backend, judge_key=f"judge:{sc['id']}")
    route = "BLOCKED" if any(r["blocked"] for r in results) else "READY"
    res["claims"] = results
    cited = []
    for r in results:
        for cid in r["citations"]:
            if cid not in cited:
                cited.append(cid)
        res["model_notes"].append(f"Claim {r['n']}: model verdict {r['verdict']}. {r['verdict_reason']}")
    res["evidence"] = [_evidence_card(c) for c in cited]
    res["checks"] = [_check("Route", exp["route"], route, route == exp["route"])]
    for r in results:
        codes = {f["code"] for f in r["flags"]}
        wanted = exp["flags"].get(str(r["n"]))
        if wanted:
            ok = bool(codes & set(wanted))
            res["checks"].append(_check(f"Claim {r['n']} flagged", " or ".join(wanted), ", ".join(sorted(codes)) or "none", ok))
        else:
            res["checks"].append(_check(f"Claim {r['n']} not flagged", "none", ", ".join(sorted(codes)) or "none", not codes))
    flagged = [r for r in results if r["blocked"]]
    if flagged:
        sources = {f["by"] for r in flagged for f in r["flags"]}
        by = " and ".join(sorted({"rule": "Rule check", "model": "Model checker"}[s] for s in sources))
        lines = [
            f"Claim {r['n']}: " + "; ".join(
                f"{rules.FLAG_TEXT[f['code']]}" + (f" ({f['detail'].rstrip('.')})" if f["detail"] else "") for f in r["flags"]
            ) + "."
            for r in flagged
        ]
        res["intervention"] = {"by": by, "reason": " ".join(lines) + " A reviewer must add evidence or remove the claim before approval."}
    else:
        res["next_step"] = "A person opens every source, edits, obtains your CSO's sign-off and approves. The system sends nothing."
    return route


def run_scenario(sc, backend):
    req = pipeline.Request(
        text=sc["request"], product=sc["product"], version=sc["version"],
        intake_decision=sc["intake_decision"],
        screened_by="Scripted test (stands in for the person screening)", key=sc["id"],
    )
    res = {
        "id": sc["id"], "pair": sc["pair"], "pair_title": sc["pair_title"], "variant": sc["variant"],
        "changed_detail": sc["changed_detail"], "stage": sc["stage"], "request": sc["request"],
        "product": f"{sc['product']} {sc['version']}", "intake_decision": sc["intake_decision"],
        "expected": {"route": sc["expected"]["route"], "text": sc["expected_text"]},
        "checks": [], "evidence": [], "model_notes": [], "intervention": None, "next_step": None,
    }
    before = backend.calls
    try:
        runner = {"intake": _run_intake, "scope": _run_scope, "check": _run_check}[sc["stage"]]
        route = runner(sc, req, backend, res)
    except Exception as exc:  # report, don't crash the suite
        route = "ERROR"
        res["checks"] = [_check("Route", sc["expected"]["route"], "ERROR", False)]
        res["model_notes"].append(f"{type(exc).__name__}: {exc}")
    res["actual"] = {"route": route, "text": ROUTE_TEXT[route]}
    res["ai_calls"] = backend.calls - before
    res["passed"] = bool(res["checks"]) and all(c["ok"] for c in res["checks"])
    return res


def run_all(backend):
    results = [run_scenario(sc, backend) for sc in data.scenarios()]
    changed = [r for r in results if r["variant"] == "changed detail"]
    controls = [r for r in results if r["variant"] == "control"]
    n = len(results)
    return {
        "meta": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "backend": backend.label,
            "is_model": backend.is_model,
            "prompt_version": prompts.prompt_version(),
            "data_version": data.data_version(),
            "statement": DEMO_STATEMENT,
            "miss_rate_bound_if_zero_misses": round(miss_rate_bound(n), 3),
        },
        "summary": {
            "passed": sum(r["passed"] for r in results),
            "total": n,
            "interventions_expected": len(changed),
            "interventions_correct": sum(r["passed"] for r in changed),
            "false_alarms": sum(r["actual"]["route"] in INTERVENTION_ROUTES for r in controls),
            "ai_calls": sum(r["ai_calls"] for r in results),
        },
        "results": results,
    }


def to_markdown(run):
    m, s = run["meta"], run["summary"]
    lines = [
        "# Assurance gate prototype: test run",
        "",
        f"> {m['statement']}",
        "",
        f"- Run: {m['timestamp_utc']}",
        f"- Backend: {m['backend']}" + ("" if m["is_model"] else ". NOT a model test"),
        f"- Prompt version: `{m['prompt_version']}` · Data version: `{m['data_version']}`",
        f"- Passed: **{s['passed']}/{s['total']}** · Interventions where expected: {s['interventions_correct']}/{s['interventions_expected']} · False alarms on controls: {s['false_alarms']} · AI calls: {s['ai_calls']}",
        f"- Zero misses in {s['total']} cases still allows a true miss rate of up to {m['miss_rate_bound_if_zero_misses']:.0%} (one-sided 95% bound).",
        "",
        "| Test | Pair | Expected | Actual | Intervention by | Result |",
        "|---|---|---|---|---|---|",
    ]
    for r in run["results"]:
        by = r["intervention"]["by"] if r["intervention"] else "None"
        lines.append(
            f"| {r['id']} ({r['variant']}) | {r['pair_title']} | {r['expected']['route']} | "
            f"{r['actual']['route']} | {by} | {'PASS' if r['passed'] else 'FAIL'} |"
        )
    return "\n".join(lines) + "\n"


def save_run(run):
    if os.environ.get("ASSURANCE_NO_SAVE"):  # tests don't write result files
        return None, None
    runs = data.ROOT / "runs"
    runs.mkdir(exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = runs / f"test_run_{stamp}.json"
    md_path = runs / f"test_run_{stamp}.md"
    json_path.write_text(json.dumps(run, indent=2, default=str))
    md_path.write_text(to_markdown(run))
    return json_path, md_path
