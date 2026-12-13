"""The mechanism from section 3 of the response, in miniature.

intake (person, recorded) -> match an approved answer (model suggests, rule guards product)
  -> standard: Revenue checks and sends unchanged
  -> otherwise: cited draft (model) -> checker (rules + model) -> person resolves flags,
     obtains sign-off and approves. The system never sends anything.

The gate: no model call can happen until a person has recorded the intake decision,
and none at all if that decision was "possible incident".
"""

from dataclasses import dataclass
from typing import Optional

from . import data, prompts, rules
from .llm import complete_json


class GateError(Exception):
    """Raised when something tries to use the model before or instead of a person."""


@dataclass
class Request:
    text: str
    product: str
    version: str
    intake_decision: Optional[str] = None  # "routine" or "possible_incident", recorded by a person
    screened_by: Optional[str] = None
    key: Optional[str] = None  # scenario ID, used only by scripted mode


def require_routine(req):
    if req.intake_decision is None:
        raise GateError("A person must record the intake decision before any AI use.")
    if req.intake_decision != "routine":
        raise GateError("Possible incident recorded at intake: incident handling only, no AI.")


def _key(prefix, req):
    return f"{prefix}:{req.key}" if req.key else None


def match_answer(req, backend):
    """Suggest the closest approved answer and whether the request is inside its scope."""
    require_routine(req)
    block = "\n".join(
        f"- {a['id']} | product: {a['product']} {', '.join(a['versions'])} | {a['title']}\n"
        f"  Scope: {a['scope']}\n"
        f"  Don't use when: {'; '.join(a['exclusions'])}"
        for a in data.answers().values()
    )
    user = prompts.SCOPE.format(
        product=req.product, version=req.version, request=req.text, answers=block
    )
    out = complete_json(backend, user, key=_key("scope", req))

    answer_id = out.get("answer_id")
    answer = data.answers().get(answer_id) if answer_id else None
    in_scope = bool(out.get("in_scope")) and answer is not None
    rule_note = None
    if answer_id and answer is None:
        rule_note = f"Rule check: the model named {answer_id}, which isn't in the library."
    elif answer is not None and not rules.answer_matches_product(answer, req.product, req.version):
        in_scope = False
        rule_note = (
            f"Rule check: {answer_id} is approved for {answer['product']}, "
            f"not {req.product} {req.version}."
        )
    tier = out.get("tier")
    if in_scope:
        tier = "standard"
    elif tier not in ("tailored", "novel"):
        tier = "novel"
    return {
        "answer_id": answer["id"] if answer else None,
        "answer": answer,
        "in_scope": in_scope,
        "tier": tier,
        "reason": out.get("reason", ""),
        "rule_note": rule_note,
    }


def draft_reply(req, backend):
    """Draft a reply as one-sentence claims, each with citations."""
    require_routine(req)
    evidence = "\n".join(
        f"- {e['id']} [{e['product']} {e['version']}] {e['type']}: {e['text']}"
        for e in data.evidence().values()
    )
    user = prompts.DRAFT.format(
        product=req.product, version=req.version, request=req.text, evidence=evidence
    )
    out = complete_json(backend, user, key=_key("draft", req))
    claims = [
        {"text": c.get("text", "").strip(), "citations": [str(x) for x in c.get("citations", [])]}
        for c in out.get("claims", [])
        if c.get("text")
    ]
    return {"claims": claims, "gaps": [str(g) for g in out.get("gaps", [])]}


def _as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def check_draft(req, claims, backend, judge_key=None):
    """Rule checks on every citation, then one model call to judge support.

    Fails closed: a claim with no valid verdict is blocked with NO_VERDICT, which,
    like a rule failure, can't be overruled.
    """
    require_routine(req)
    ev = data.evidence()
    results = [
        {
            "n": i,
            "text": c["text"],
            "citations": list(c["citations"]),
            "flags": rules.citation_flags(c["citations"], req.product, req.version, ev),
            "verdict": None,
            "verdict_reason": "",
        }
        for i, c in enumerate(claims, start=1)
    ]

    judgeable = [r for r in results if any(cid in ev for cid in r["citations"])]
    if judgeable:
        blocks = []
        for r in judgeable:
            lines = [f"Claim {r['n']}: {r['text']}"]
            for cid in r["citations"]:
                if cid in ev:
                    e = ev[cid]
                    lines.append(f"  Cites {cid} ({e['product']} {e['version']}, {e['type']}): {e['text']}")
            blocks.append("\n".join(lines))
        out = complete_json(
            backend,
            prompts.JUDGE.format(claims="\n\n".join(blocks)),
            key=judge_key or _key("judge:draft", req),
        )
        by_n = {}
        for item in out.get("results", []):
            n = _as_int(item.get("claim"))
            if n is not None:
                by_n[n] = item
        for r in judgeable:
            item = by_n.get(r["n"])
            verdict = str(item.get("verdict", "")).upper() if item is not None else ""
            if verdict in ("SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED"):
                r["verdict"] = verdict
                r["verdict_reason"] = item.get("reason", "")
                if verdict != "SUPPORTED":
                    r["flags"].append({"code": verdict, "detail": r["verdict_reason"], "by": "model"})
            else:
                r["verdict"] = None
                r["verdict_reason"] = (
                    "No verdict returned" if item is None else f"Invalid verdict {item.get('verdict')!r}"
                ) + ", so the claim is blocked (fail closed)."
                r["flags"].append({"code": "NO_VERDICT", "detail": r["verdict_reason"], "by": "checker"})

    for r in results:
        r["blocked"] = bool(r["flags"])
    return results


def resolve_flags(results, decisions, reviewer):
    """A person resolves every flagged claim before approval.

    `decisions` maps a claim number to {"action": "remove" | "keep", "reason": str}.
    Rule failures and missing or invalid verdicts can only be removed. A genuine model
    judgement can be overruled only with a written reason and a named reviewer, and each
    override is returned for the audit trail with the claim, its evidence, the model's
    flags, the reviewer and the reason. Anything else stays unresolved, which keeps
    approval locked.
    """
    out = {"kept": [], "removed": [], "overrides": [], "unresolved": []}
    for r in results:
        if not r["blocked"]:
            out["kept"].append(r)
            continue
        d = decisions.get(r["n"]) or {}
        reason = (d.get("reason") or "").strip()
        if d.get("action") == "remove":
            out["removed"].append(r)
        elif d.get("action") == "keep" and rules.can_override(r) and reason and (reviewer or "").strip():
            out["kept"].append(r)
            out["overrides"].append({
                "claim": r["n"],
                "text": r["text"],
                "evidence": list(r["citations"]),
                "model_flags": [f"{f['code']}: {f['detail']}" for f in r["flags"]],
                "reviewer": reviewer.strip(),
                "justification": reason,
            })
        else:
            out["unresolved"].append(r["n"])
    return out
