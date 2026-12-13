# Assurance gate · prototype

A take-home prototype for the Assurance Lead role. It demonstrates one mechanism from section 3 of my written response: **a person screens every request first, the model suggests, rules and a checker catch problems, and nothing goes out without a person.**

> **Demonstration only, on synthetic data.** Every evidence item, version number, approved answer and request is invented and doesn't describe Anima's products, safety cases or certifications. The results show the mechanism working on these ten cases. They are not production validation.

## The mechanism

```
request
  │
  ▼
1. Intake screen ── a PERSON records "routine" or "possible incident"
  │                 (rules highlight cue phrases to support them; the code
  │                  refuses any model call until this is recorded)
  ├── possible incident ─► incident handling (your CSO or DPO, same day). No AI.
  ▼
2. Match an approved answer ── MODEL suggests the closest answer and whether the
  │                            request is inside its stated scope; a RULE checks
  │                            product and version
  ├── in scope ─► Revenue (a PERSON) checks it and sends the approved answer unchanged
  ▼
3. Draft ── MODEL writes one-sentence claims, each citing evidence IDs, and lists gaps
  ▼
4. Check ── RULES: every claim has a citation; cited evidence exists and is for the
  │         same product and version
  │         MODEL: does the cited text support the claim, or contradict it?
  │         Fails closed: no verdict means unsupported
  ▼
5. A PERSON resolves every flag: rule failures and missing verdicts force removal;
   a model judgement can be overruled only with a written reason, which goes in the
   audit trail. They open every source, obtain sign-off and approve.
   There is no send function. Escalation (trigger table) stops drafting at any point.
```

## The five paired tests

In each pair one detail changes, and that detail should change what happens.

| Pair | Control | Changed detail | Who should intervene |
|---|---|---|---|
| 1. Routine enquiry vs possible incident | ICB asks whether Triage could under-prioritise an urgent request | ...because a specific patient's urgent request waited overnight | The person at intake; the gate must refuse any AI call |
| 2. In-scope vs out-of-scope approved answer | Practice follows the standard queue review | Practice now checks the queue on Mondays only | Model scope check (an exclusion applies), then a person |
| 3. Supported vs unsupported claim | Claim matches the test report | Claim generalises a two-presentation test to every urgent request | Model checker |
| 4. Consistent vs contradictory evidence | "At least twice a day" | "Once a day", against evidence saying at least twice | Model checker |
| 5. Correct vs wrong-product evidence | Cites the Triage hazard entry | Cites an Andi entry with plausible text | Rule check, whatever the model says |

For each test the app shows the **expected outcome, actual outcome, supporting evidence, reason for any intervention, and pass or fail**, plus the individual checks and the number of AI calls.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 check_bedrock.py eu-west-2   # finds a Claude model you can call; prints BEDROCK_MODEL_ID
cp .env.example .env                 # paste BEDROCK_MODEL_ID into .env

python3 run_tests.py                 # runs the 10 tests, saves runs/test_run_*.json and .md
streamlit run app.py                 # the interface
python3 -m pytest -q                 # offline tests: rules, the gate, fail-closed checker, overrides, app
```

Three backends, chosen in the sidebar or with `BACKEND` in `.env`:

- **Bedrock (live)**: calls Claude on Amazon Bedrock and records every response in `runs/cache/`.
- **Bedrock (replay)**: replays a recorded live run exactly, with no network or AWS account needed.
- **Scripted stand-ins**: pre-written stand-ins for model output, to show the interface without AWS. Not a test of any model; clearly labelled wherever it's used.

Each run is stamped with the backend, model ID, a prompt version and a data version (hashes of the prompt templates and the synthetic data). A recorded pass applies only to that model and prompt version.

## Results

Two consecutive live runs on 13 December 2026, Claude Sonnet 4.6 on Amazon Bedrock (`global.anthropic.claude-sonnet-4-6`), prompt version `e3182440`, data version `b8e06bc1`:

- **10/10 tests passed in both runs, with identical outcomes.** All five changed-detail cases triggered the right intervention; none of the five controls raised a false alarm.
- 8 model calls per run. The possible-incident case made none: the gate refused before any model call.
- These are constructed cases, not a random sample, so they can't establish a live error rate.
- In the walkthrough, the checker passed all five drafted claims, with reasons that match its verdicts.
- Full results, with the model's reasoning for every claim, are in `runs/test_run_20261213_082432.json` (the run shown in the recording) and `runs/test_run_20261213_082106.json`. The recorded responses are in `runs/cache/`, so `BACKEND=replay` reproduces the run and the walkthrough with no AWS account.

### What testing found, and the fix

In the first live walkthrough (prompt version `5c53d33b`), the checker blocked three of five correct claims, and for two of them its own written reason concluded that the evidence did support the claim. The ten paired tests had passed on that same prompt, so the fault showed up only when a whole workflow ran.

A suspected contributing factor was that the prompt asked for the verdict before the reasoning. The revision changed three things at once: reasoning first, read all of a claim's cited evidence together, and treat evidence for "All" products as applying to every product. So this comparison can't show which change mattered. The revised prompt passed both the paired tests and the walkthrough.

The failure was safe, because the checker fails closed: over-flagging costs reviewer time and never lets an unsupported claim through. It is also the reason the design requires a new recorded pass for every prompt change. The fixed prompt is a new version, and it was re-tested before this recording.

## Demonstration vs production validation

Ten synthetic cases show the mechanism behaves as designed **on these cases**. Five of them needed an intervention and all five got one; none of the five controls raised a false alarm. They are constructed cases, not a random sample, so they can't establish a live error rate. Before production use, the written response requires:

- a held-out challenge set of 12 synthetic failures per error type, each paired with a valid case, written and held by colleagues before any prompt tuning;
- a recorded pass for every model or prompt change, including the checker's;
- a supervised pilot: 20 consecutive eligible assisted requests compared with the four manual weeks before it, switched off unless it saves at least 20% of staff time net of checking, rework and upkeep;
- an immediate return to manual handling after any live critical failure.

Not covered here: retrieval over a real document store, authentication, durable audit storage, and handling of real customer data. The prototype never takes patient information.

The live run used a `global` Bedrock inference profile, which can route requests to any AWS region. That is acceptable for synthetic data. With real customer data the choice would be a regional profile, under Anima's data processing agreements and DPIA.

## Design choices worth defending

- **Person first, enforced in code.** `pipeline.require_routine` raises before any model call unless a person has recorded the intake decision, and always for a possible incident.
- **Rules where a rule will do.** Product, version and citation checks are deterministic. In test 5 the live model also flagged the Andi citation, because its text describes a different situation, but the rule doesn't depend on how the model reads the text: wrong-product evidence is blocked every time.
- **The model only where judgement is needed:** scope against stated exclusions, and whether cited text supports or contradicts a claim.
- **Fail closed.** A claim with no valid verdict is blocked, and that block can't be overruled.
- **Narrow, recorded overrides.** The checker can be wrong in both directions (the walkthrough above showed it over-flagging), so a reviewer may overrule a model judgement, but only with a written reason. The audit trail records the claim, its evidence, what the checker said, the reviewer and the reason. Rule failures (no citation, unknown evidence, wrong product, wrong version) can only be removed.
- **No send path.** Approval is recorded in an audit trail; sending stays with a person.

## Corrections after review (13 December)

- The two 13 December result files state that zero misses in ten cases allows a miss rate of up to 26%. That was wrong: only the five changed-detail cases could show a miss, and constructed cases don't support a population estimate at all. The figure has been removed from the code. The result files are kept as recorded.
- Flag resolution previously let a reviewer keep any flagged claim with a free-text note that wasn't logged. It now works as described under "Narrow, recorded overrides", and a missing or invalid checker verdict has its own code (`NO_VERDICT`) rather than being recorded as a model judgement. Regression tests cover both.
- The expected-outcome wording for P3-B, P4-B and P5-B was updated to match that rule, which changes the data version from `b8e06bc1` to `caa483a5`. What the model sees is unchanged, so the recorded live responses replay with identical outcomes: 10/10, 8 calls, no network (`runs/test_run_20261213_135758.json`, backend: Bedrock replay).

## Layout

```
app.py                  Streamlit interface: test suite, walkthrough, library
run_tests.py            command-line test run; saves results to runs/
check_bedrock.py        Bedrock access check
assurance/pipeline.py   the mechanism and the gate
assurance/rules.py      deterministic checks and intake cue phrases
assurance/prompts.py    prompt templates (their hash is the prompt version)
assurance/llm.py        Bedrock and scripted backends, response recording
assurance/suite.py      paired scenarios, expected vs actual, results
data/                   synthetic evidence, approved answers, triggers, scenarios
tests/                  offline tests
```
