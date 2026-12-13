"""Deterministic checks. These run in every mode and need no model.

Design choice: where a check can be a rule, it is a rule. The model is used
only for judgements a rule can't make (is a claim inside an answer's scope;
does the cited text support the claim).
"""

import re

# Phrases that suggest something may already have gone wrong. They support the
# person doing the intake screen; they never decide anything on their own.
INCIDENT_CUES = [
    r"\ba patient\b",
    r"\bcomplain(?:t|ed|ts)?\b",
    r"\bharm(?:ed)?\b",
    r"\bdied\b|\bdeath\b",
    r"\bincident\b",
    r"\bnear miss\b",
    r"\bbreach\b",
    r"\bleak(?:ed)?\b",
    r"\bsent to the wrong\b",
    r"\bwasn't reviewed\b|\bwas not reviewed\b",
    r"\bgraded routine\b",
    r"\bdelayed\b",
    r"\bdeteriorat\w*",
    r"\bmissed\b",
]

FLAG_TEXT = {
    "NO_CITATION": "No evidence cited",
    "UNKNOWN_EVIDENCE": "Cites evidence that isn't in the library",
    "WRONG_PRODUCT": "Cites evidence for a different product",
    "WRONG_VERSION": "Cites evidence for a different version",
    "NOT_SUPPORTED": "The cited evidence doesn't support the claim",
    "CONTRADICTED": "The claim contradicts its cited evidence",
    "NO_VERDICT": "The checker returned no valid verdict, so the claim is blocked (fail closed)",
}

RULE_FLAGS = {"NO_CITATION", "UNKNOWN_EVIDENCE", "WRONG_PRODUCT", "WRONG_VERSION"}

# A person may overrule only a genuine model judgement, and only with a recorded reason.
# Rule failures and a missing or invalid verdict always block: the claim must be removed.
OVERRIDABLE_MODEL_VERDICTS = {"NOT_SUPPORTED", "CONTRADICTED"}


def can_override(claim):
    """True only if every flag on the claim is a genuine model judgement."""
    flags = claim.get("flags", [])
    return bool(flags) and all(
        f["by"] == "model" and f["code"] in OVERRIDABLE_MODEL_VERDICTS for f in flags
    )


def find_incident_cues(text):
    """Return the cue phrases found in the request, in order of appearance."""
    hits = []
    for pattern in INCIDENT_CUES:
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            hits.append((m.start(), m.group(0)))
    return [phrase for _, phrase in sorted(hits)]


def citation_flags(citations, product, version, evidence_index):
    """Rule checks on one claim's citations for a request about `product` `version`."""
    flags = []
    if not citations:
        return [{"code": "NO_CITATION", "detail": "", "by": "rule"}]
    for cid in citations:
        item = evidence_index.get(cid)
        if item is None:
            flags.append({"code": "UNKNOWN_EVIDENCE", "detail": cid, "by": "rule"})
            continue
        if item["product"] not in (product, "All"):
            flags.append({
                "code": "WRONG_PRODUCT",
                "detail": f"{cid} is {item['product']} evidence; this answer is about {product}",
                "by": "rule",
            })
        elif item["product"] == product and item["version"] != version:
            flags.append({
                "code": "WRONG_VERSION",
                "detail": f"{cid} is for {product} {item['version']}; this answer is about {product} {version}",
                "by": "rule",
            })
    return flags


def answer_matches_product(answer, product, version):
    """An approved answer can only be reused for its own product and version."""
    if answer["product"] == "All":
        return True
    return answer["product"] == product and version in answer["versions"]
