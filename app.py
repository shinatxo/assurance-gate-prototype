"""Assurance gate prototype (Streamlit). Run: streamlit run app.py"""

import datetime as dt
import json

import pandas as pd
import streamlit as st

from assurance import config, data, pipeline, rules, suite
from assurance.llm import BedrockBackend, LLMError, ScriptedBackend
from assurance.prompts import prompt_version

st.set_page_config(page_title="Assurance gate prototype", layout="wide")
settings = config.load()

BANNER = (
    "**Demonstration only, on synthetic data.** Every evidence item, version number, approved answer "
    "and request here is invented and doesn't describe Anima's products or safety case. Results show the "
    "mechanism working on these cases; they are not production validation. Never enter real patient information."
)
PRODUCTS = {"Triage": "4.2", "Andi": "2.0", "Documents": "3.1"}
MODES = {
    "Bedrock (live)": "bedrock",
    "Bedrock (replay a recorded run)": "replay",
    "Scripted stand-ins (no model)": "scripted",
}

st.title("Assurance gate · prototype")
st.caption(
    "One mechanism from section 3 of my take-home response: a person screens first, the model suggests, "
    "rules and a checker catch problems, and nothing goes out without a person."
)
st.info(BANNER)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Backend")
    labels = list(MODES)
    default = next((k for k, v in MODES.items() if v == settings.backend), labels[-1])
    label = st.radio("Model", labels, index=labels.index(default))
    kind = MODES[label]
    model_id = st.text_input("Bedrock model ID", value=settings.model_id, disabled=kind == "scripted")
    region = st.text_input("AWS region", value=settings.region, disabled=kind == "scripted")
    st.divider()
    st.markdown(f"Prompt version `{prompt_version()}`  \nData version `{data.data_version()}`")
    st.caption("A recorded pass applies only to this model and prompt version. Change either and run the tests again.")
    if kind == "scripted":
        st.warning(
            "Scripted mode returns pre-written stand-ins for model output. It shows the interface and the "
            "rule checks; it doesn't test a model."
        )

try:
    backend = ScriptedBackend() if kind == "scripted" else BedrockBackend(
        model_id.strip(), region.strip(), replay=(kind == "replay")
    )
    backend_error = None
except Exception as exc:  # missing model ID, credentials, boto3
    backend, backend_error = None, str(exc)

tab_tests, tab_walk, tab_library = st.tabs(
    ["Test suite: 5 paired scenarios", "Walk a request through", "Synthetic library and design"]
)


def ok_mark(ok):
    return "✅" if ok else "❌"


# ---------------------------------------------------------------- test suite
def render_run(run):
    m, s = run["meta"], run["summary"]
    if not m["is_model"]:
        st.warning("These results use scripted stand-ins, not a model. Run with Bedrock for real results.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tests passed", f"{s['passed']}/{s['total']}")
    c2.metric("Interventions where expected", f"{s['interventions_correct']}/{s['interventions_expected']}")
    c3.metric("False alarms on controls", s["false_alarms"])
    c4.metric("AI calls", s["ai_calls"])
    st.caption(f"{m['timestamp_utc']} · {m['backend']} · prompt `{m['prompt_version']}` · data `{m['data_version']}`")
    st.markdown(
        f"**Demonstration, not production validation.** {m['statement']} "
        "Before production use, the response requires a held-out challenge set of 12 synthetic failures per "
        "error type, each paired with a valid case, and a supervised pilot."
    )
    table = pd.DataFrame([
        {
            "Test": f"{r['id']} ({r['variant']})",
            "Result": f"{ok_mark(r['passed'])} {'PASS' if r['passed'] else 'FAIL'}",
            "Pair": r["pair_title"],
            "Expected": suite.ROUTE_SHORT[r["expected"]["route"]],
            "Actual": suite.ROUTE_SHORT[r["actual"]["route"]],
            "Intervention by": r["intervention"]["by"] if r["intervention"] else "None",
        }
        for r in run["results"]
    ])
    st.dataframe(table, hide_index=True)

    for r in run["results"]:
        title = f"{ok_mark(r['passed'])} {r['id']} · {r['pair_title']} · {r['variant']}"
        with st.expander(title):
            if r["changed_detail"]:
                st.markdown(f"**Changed detail:** {r['changed_detail']}")
            st.markdown(
                f"**Request** ({r['product']}; intake recorded as *{r['intake_decision'].replace('_', ' ')}*)"
            )
            st.markdown(f"> {r['request']}")
            left, right = st.columns(2)
            left.markdown(f"**Expected outcome**\n\n{r['expected']['text']}")
            right.markdown(f"**Actual outcome**\n\n{r['actual']['text']}")

            st.markdown("**Reason for intervention**")
            if r["intervention"]:
                st.markdown(f"*{r['intervention']['by']}.* {r['intervention']['reason']}")
            else:
                st.markdown(f"None needed. {r['next_step'] or ''}")

            if "cues" in r:
                st.markdown(
                    "**Incident cues highlighted (rules):** "
                    + (", ".join(f"`{c}`" for c in r["cues"]) if r["cues"] else "none")
                )
            if r.get("claims"):
                st.markdown("**Claims checked**")
                st.table(pd.DataFrame([
                    {
                        "Claim": f"{c['n']}. {c['text']}",
                        "Cites": ", ".join(c["citations"]),
                        "Model verdict": c["verdict"] or "",
                        "Flags": "; ".join(f"{f['code']} ({f['by']})" for f in c["flags"]) or "none",
                    }
                    for c in r["claims"]
                ]).set_index("Claim"))
            if r["evidence"]:
                st.markdown("**Supporting evidence**")
                st.table(pd.DataFrame(r["evidence"]).set_index("id"))
            st.markdown("**Checks**")
            st.table(pd.DataFrame([
                {"Check": c["check"], "Expected": c["expected"], "Actual": c["actual"], "OK": ok_mark(c["ok"])}
                for c in r["checks"]
            ]).set_index("Check"))
            for note in r["model_notes"]:
                st.caption(note)
            st.markdown(f"**Result: {'PASS' if r['passed'] else 'FAIL'}** · AI calls in this test: {r['ai_calls']}")

    st.download_button(
        "Download results (JSON)", json.dumps(run, indent=2, default=str),
        file_name="assurance_gate_test_run.json", mime="application/json",
    )
    st.download_button(
        "Download summary (Markdown)", suite.to_markdown(run),
        file_name="assurance_gate_test_run.md", mime="text/markdown",
    )


with tab_tests:
    st.subheader("Five paired scenarios")
    st.write(
        "In each pair one detail changes, and that detail should change what happens. Each test shows the "
        "expected outcome, the actual outcome, the supporting evidence, who or what intervened and why, and "
        "pass or fail."
    )
    pairs = {}
    for sc in data.scenarios():
        pairs.setdefault(sc["pair"], {"Pair": sc["pair_title"], "Changed detail": ""})
        if sc["changed_detail"]:
            pairs[sc["pair"]]["Changed detail"] = sc["changed_detail"]
    st.dataframe(pd.DataFrame(pairs.values()), hide_index=True)
    st.caption(
        "Pair 1 tests the gate, not human judgement: in real use a person records the intake decision; "
        "here it is scripted."
    )
    if backend_error:
        st.error(f"Backend not ready: {backend_error}")
    if st.button("Run all 10 tests", type="primary", disabled=backend is None):
        with st.spinner("Running the paired scenarios..."):
            run = suite.run_all(backend)
            suite.save_run(run)
        st.session_state["run"] = run
    if st.session_state.get("run"):
        render_run(st.session_state["run"])


# ---------------------------------------------------------------- walkthrough
EXAMPLES = {
    "ICB: could Triage under-prioritise an urgent request?": "P1-A",
    "ICB: the same question, prompted by a specific patient": "P1-B",
    "Practice: missed urgent grade, standard queue review": "P2-A",
    "Practice: missed urgent grade, queue checked on Mondays only": "P2-B",
    "Write my own (synthetic only)": None,
}


def walk():
    return st.session_state.setdefault("walk", {"audit": []})


def log(actor, action):
    walk()["audit"].append({"time": dt.datetime.now().strftime("%H:%M:%S"), "who": actor, "action": action})


def model_step(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except pipeline.GateError as exc:
        st.error(f"Gate: {exc}")
    except (LLMError, Exception) as exc:
        st.error(f"Model step failed: {exc}")
    return None


with tab_walk:
    st.subheader("Walk one request through the mechanism")
    if backend_error:
        st.error(f"Backend not ready: {backend_error}")
    scenarios = {sc["id"]: sc for sc in data.scenarios()}
    choice = st.selectbox("Example request", list(EXAMPLES))
    sid = EXAMPLES[choice]
    preset = scenarios[sid] if sid else None
    text = st.text_area(
        "Request (synthetic only; never real patient information)",
        value=preset["request"] if preset else "", height=110,
    )
    product = st.selectbox(
        "Product recorded at intake", list(PRODUCTS),
        index=list(PRODUCTS).index(preset["product"]) if preset else 0,
    )
    if st.button("Start this request"):
        key = sid if preset and text.strip() == preset["request"] else None
        st.session_state["walk"] = {
            "req": {"text": text.strip(), "product": product, "version": PRODUCTS[product], "key": key},
            "audit": [],
        }
        log("System", f"Request logged ({product} {PRODUCTS[product]}).")

    w = walk()
    if w.get("req") and backend is not None:
        r = w["req"]
        req = pipeline.Request(
            text=r["text"], product=r["product"], version=r["version"],
            intake_decision=w.get("intake"), screened_by=w.get("screened_by"), key=r["key"],
        )

        # Step 1: intake, by a person
        st.markdown("### 1 · Intake screen (a person)")
        cues = rules.find_incident_cues(r["text"])
        st.markdown(
            "Cues highlighted by rules, to support the person: "
            + (", ".join(f"`{c}`" for c in cues) if cues else "none")
        )
        if w.get("intake") is None:
            if st.button("Try calling the AI before intake is recorded"):
                model_step(pipeline.match_answer, req, backend)
            who = st.text_input("Your name (recorded)", value="Assurance lead")
            decision = st.radio(
                "Intake decision",
                ["Routine: no sign that harm or a breach has happened", "Possible incident"],
            )
            if st.button("Record intake decision", type="primary"):
                w["intake"] = "routine" if decision.startswith("Routine") else "possible_incident"
                w["screened_by"] = who
                log(who, f"Intake recorded: {w['intake'].replace('_', ' ')}.")
                st.rerun()
        else:
            st.success(f"Recorded by {w['screened_by']}: {w['intake'].replace('_', ' ')}.")

        if w.get("intake") == "possible_incident":
            st.error(
                "Routed to incident handling: your CSO (clinical) or the DPO (data), the same day. "
                "The AI is not used for this request."
            )

        # Step 2: approved-answer match, model suggests
        if w.get("intake") == "routine" and not w.get("escalated"):
            st.markdown("### 2 · Match an approved answer (the model suggests)")
            if w.get("match") is None:
                if st.button("Suggest an approved answer"):
                    m = model_step(pipeline.match_answer, req, backend)
                    if m:
                        w["match"] = m
                        log("Model", f"Suggested {m['answer_id'] or 'no answer'}; in scope: {m['in_scope']}.")
                        st.rerun()
            else:
                m = w["match"]
                st.markdown(
                    f"Suggested **{m['answer_id'] or 'no answer'}** · in scope: **{m['in_scope']}** · "
                    f"tier: **{m['tier']}**  \n{m['reason']}"
                )
                if m["rule_note"]:
                    st.warning(m["rule_note"])
                if m["in_scope"]:
                    a = m["answer"]
                    st.markdown(f"**{a['id']}: {a['title']}** (approved by {a['approved_by']}, review {a['review_date']})")
                    st.markdown(f"> {a['text']}")
                    checked = st.checkbox("Revenue: I've checked the product, version, scope and that the approval is current")
                    if st.button("Approve sending unchanged", disabled=not checked or bool(w.get("done"))):
                        log("Revenue", f"Checked and approved sending {a['id']} unchanged.")
                        w["done"] = f"{a['id']} approved for sending unchanged. Demo only: nothing was sent."
                else:
                    st.info("Not standard, so Assurance handles it. A person can escalate at any point.")

            # Escalation, by a person
            if w.get("match") and not w["match"]["in_scope"]:
                with st.expander("Escalate instead (a person decides, using the trigger table)"):
                    trig = st.selectbox(
                        "Trigger", data.triggers(), format_func=lambda t: f"{t['id']}: {t['trigger']}"
                    )
                    if st.button("Route to the owner"):
                        w["escalated"] = trig
                        log(w["screened_by"], f"Escalated under {trig['id']} to {trig['owner']}.")
                        st.rerun()

        if w.get("escalated"):
            t = w["escalated"]
            st.error(f"Escalated under {t['id']} to **{t['owner']}** ({t['timing']}). Drafting stops; no AI draft.")

        # Step 3: cited draft, model
        m = w.get("match")
        if m and not m["in_scope"] and not w.get("escalated"):
            st.markdown("### 3 · Draft with citations (the model)")
            if w.get("draft") is None:
                if st.button("Draft a cited reply"):
                    d = model_step(pipeline.draft_reply, req, backend)
                    if d:
                        w["draft"] = d
                        log("Model", f"Drafted {len(d['claims'])} claims.")
                        st.rerun()
            else:
                for i, c in enumerate(w["draft"]["claims"], 1):
                    st.markdown(f"{i}. {c['text']} `{', '.join(c['citations'])}`")
                if w["draft"]["gaps"]:
                    st.markdown("**Gaps the evidence doesn't cover:** " + " ".join(w["draft"]["gaps"]))

                # Step 4: checker, rules plus model
                st.markdown("### 4 · Check every claim (rules, then the model)")
                if w.get("check") is None:
                    if st.button("Run the checker"):
                        res = model_step(pipeline.check_draft, req, w["draft"]["claims"], backend)
                        if res is not None:
                            w["check"] = res
                            log("Checker", f"{sum(x['blocked'] for x in res)} of {len(res)} claims flagged.")
                            st.rerun()
                else:
                    st.table(pd.DataFrame([
                        {
                            "Claim": f"{c['n']}. {c['text']}", "Cites": ", ".join(c["citations"]),
                            "Model verdict": c["verdict"] or "",
                            "Flags": ", ".join(f["code"] for f in c["flags"]) or "none",
                        }
                        for c in w["check"]
                    ]).set_index("Claim"))
                    for c in w["check"]:
                        for f in c["flags"]:
                            source = "rule check" if f["by"] == "rule" else "model checker"
                            detail = f": {f['detail']}" if f["detail"] else ""
                            st.error(f"Claim {c['n']} blocked by the {source}. {rules.FLAG_TEXT[f['code']]}{detail}")

                    # Step 5: person resolves, gets sign-off, approves
                    st.markdown("### 5 · Resolve, sign off and approve (a person)")
                    decisions = {}
                    for c in w["check"]:
                        if not c["blocked"]:
                            continue
                        if rules.can_override(c):
                            action = st.radio(
                                f"Claim {c['n']}: the model checker flagged it. What do you do?",
                                ["Remove the claim", "Keep it: I've opened the source and it supports the claim (reason required)"],
                                key=f"res_{c['n']}",
                            )
                            if action.startswith("Keep"):
                                reason = st.text_input(
                                    f"Why the evidence supports claim {c['n']} (recorded in the audit trail)",
                                    key=f"note_{c['n']}",
                                )
                                decisions[c["n"]] = {"action": "keep", "reason": reason}
                            else:
                                decisions[c["n"]] = {"action": "remove"}
                        else:
                            st.info(
                                f"Claim {c['n']} will be removed. Rule failures and missing checker verdicts "
                                "can't be overruled: redraft the claim and check it again."
                            )
                            decisions[c["n"]] = {"action": "remove"}
                    resolution = pipeline.resolve_flags(w["check"], decisions, reviewer=w["screened_by"])
                    kept = resolution["kept"]
                    opened = st.checkbox("I opened the source for every claim, including unflagged ones")
                    signed = st.checkbox("Required sign-off obtained (your CSO for clinical claims, the DPO for data protection)")
                    ready = not resolution["unresolved"] and opened and signed and bool(kept)
                    if st.button("Approve reply", type="primary", disabled=not ready or bool(w.get("done"))):
                        for o in resolution["overrides"]:
                            log(
                                o["reviewer"],
                                f"Kept claim {o['claim']} against the model checker. Claim: \"{o['text']}\" "
                                f"Evidence: {', '.join(o['evidence'])}. "
                                f"Checker said: {'; '.join(x.rstrip('.') for x in o['model_flags'])}. "
                                f"Reason: {o['justification']}",
                            )
                        details = []
                        if resolution["removed"]:
                            details.append(f"flagged claims removed: {len(resolution['removed'])}")
                        if resolution["overrides"]:
                            details.append(f"checker overruled with a recorded reason: {len(resolution['overrides'])}")
                        log(
                            w["screened_by"],
                            f"Approved a reply with {len(kept)} claims"
                            + (f" ({'; '.join(details)})" if details else "")
                            + ". Sign-off recorded.",
                        )
                        reply = " ".join(c["text"] for c in kept)
                        if w["draft"]["gaps"]:
                            reply += " What we can't yet evidence: " + " ".join(w["draft"]["gaps"])
                        w["done"] = reply
                    if not ready and not w.get("done"):
                        st.caption("Approval stays locked until every flag is resolved and both boxes are ticked.")

        if w.get("done"):
            st.success("Approved by a person. Demo only: nothing was sent.")
            st.markdown(f"> {w['done']}")

        if w["audit"]:
            st.markdown("### Audit trail")
            st.dataframe(pd.DataFrame(w["audit"]), hide_index=True)


# ---------------------------------------------------------------- library
with tab_library:
    st.subheader("How the prototype maps to the response")
    st.dataframe(pd.DataFrame([
        {"In the response": "A person reads every request before any AI use", "In the prototype": "Intake step; the code refuses model calls until a person records the decision, and refuses them entirely for a possible incident"},
        {"In the response": "Approval attaches to the answer; Revenue checks scope before sending", "In the prototype": "Model suggests the closest approved answer and whether the request is in scope; a rule checks product and version; Revenue confirms before approving"},
        {"In the response": "Every claim cites evidence", "In the prototype": "Drafts are one-sentence claims, each with evidence IDs"},
        {"In the response": "The checker flags unsupported, contradictory and wrong-product claims", "In the prototype": "Rules check citations, product and version; the model judges support and contradiction; a missing verdict fails closed"},
        {"In the response": "I resolve every flag", "In the prototype": "Rule failures and missing checker verdicts force removal; a model judgement can be overruled only with a written reason, recorded in the audit trail"},
        {"In the response": "Escalations go to a named owner", "In the prototype": "Trigger table; a person escalates and drafting stops"},
        {"In the response": "Every model or prompt change needs a recorded pass", "In the prototype": "Each run is stamped with model, prompt version and data version, and saved"},
        {"In the response": "Nothing goes out without a person", "In the prototype": "There is no send function; approval is recorded in an audit trail"},
    ]), hide_index=True)
    st.subheader("Evidence library (synthetic)")
    st.dataframe(pd.DataFrame(data.evidence().values()), hide_index=True)
    st.subheader("Approved answers (synthetic)")
    st.dataframe(pd.DataFrame([
        {**{k: a[k] for k in ("id", "product", "title", "scope", "approved_by", "review_date")},
         "versions": ", ".join(a["versions"]), "don't use when": "; ".join(a["exclusions"])}
        for a in data.answers().values()
    ]), hide_index=True)
    st.subheader("Escalation triggers")
    st.dataframe(pd.DataFrame(data.triggers()), hide_index=True)
