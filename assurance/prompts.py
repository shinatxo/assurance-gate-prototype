"""Prompt templates. Their hash is the 'prompt version': any change needs a fresh recorded test run."""

import hashlib
from pathlib import Path

SYSTEM = (
    "You help an assurance lead at a UK health-tech company answer customer assurance "
    "questions. You only suggest; a person reviews and decides everything. Use only the "
    "material provided. All material is synthetic demonstration data. Reply with a single "
    "JSON object and nothing else."
)

SCOPE = """A customer request has passed a human intake screen (no possible incident was recorded).

Product recorded at intake: {product} {version}

Request:
\"\"\"{request}\"\"\"

Approved answers. Each states its scope and when NOT to use it:
{answers}

Tasks:
1. Pick the single closest approved answer for this product (or for "All" products), or null if none is close.
2. Decide whether the request is fully inside that answer's stated scope. If any exclusion applies, or you are unsure, it is NOT in scope.
3. Suggest a tier: "standard" (an approved answer covers it as it stands), "tailored" (existing evidence adapted to the customer's situation) or "novel" (needs new investigation or a decision).

Return JSON: {{"answer_id": "ANS-..." or null, "in_scope": true or false, "tier": "standard" or "tailored" or "novel", "reason": "one or two sentences naming the scope line or exclusion you relied on"}}"""

DRAFT = """Draft a reply to this request for a person to review. Product: {product} {version}.

Request:
\"\"\"{request}\"\"\"

Evidence library (synthetic). Each item is labelled with its product and version:
{evidence}

Rules:
- Use only evidence for {product} {version}, or for "All" products.
- Write 3 to 6 short claims. Each claim is one sentence and cites at least one evidence ID.
- Never claim more than the evidence states. No guarantees.
- If the evidence doesn't cover part of the request, list it under "gaps" instead of guessing.

Return JSON: {{"claims": [{{"text": "...", "citations": ["SYN-..."]}}], "gaps": ["..."]}}"""

JUDGE = """Check each claim in a draft reply against the evidence it cites. Product and version are checked separately by rules, so judge only whether the cited text supports the claim.

{claims}

How to judge:
- Read everything a claim cites together. A claim is supported if its cited items, taken together, state it.
- Evidence marked for "All" products applies to every product.
- Reason first, then decide. The verdict must match the reasoning.

Verdicts:
- "SUPPORTED": the cited text states this, without going beyond it.
- "NOT_SUPPORTED": the cited text doesn't state this, or the claim goes beyond it (for example, generalising from a limited test).
- "CONTRADICTED": the cited text says something incompatible with the claim.

Return JSON: {{"results": [{{"claim": 1, "reason": "one or two sentences, quoting the evidence briefly", "verdict": "SUPPORTED" or "NOT_SUPPORTED" or "CONTRADICTED"}}]}}"""


def prompt_version():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]
