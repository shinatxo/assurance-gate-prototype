"""Run the 10 paired scenarios from the command line and save the results.

    python3 run_tests.py                 # uses BACKEND from .env (bedrock if a model ID is set)
    python3 run_tests.py --backend scripted
    python3 run_tests.py --backend replay   # re-run a recorded Bedrock run, no network
"""

import argparse
import sys

from assurance import config, suite
from assurance.llm import BedrockBackend, LLMError, ScriptedBackend


def make_backend(kind, settings):
    if kind == "scripted":
        return ScriptedBackend()
    return BedrockBackend(settings.model_id, settings.region, replay=(kind == "replay"))


def main():
    settings = config.load()
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["bedrock", "replay", "scripted"], default=settings.backend)
    args = parser.parse_args()
    try:
        backend = make_backend(args.backend, settings)
    except LLMError as exc:
        sys.exit(str(exc))

    run = suite.run_all(backend)
    json_path, md_path = suite.save_run(run)
    print(suite.to_markdown(run))
    for r in run["results"]:
        if not r["passed"]:
            print(f"FAILED {r['id']}:")
            for c in r["checks"]:
                if not c["ok"]:
                    print(f"  {c['check']}: expected {c['expected']}, got {c['actual']}")
            for note in r["model_notes"]:
                print(f"  note: {note}")
    print(f"Saved {json_path.name} and {md_path.name} in runs/")
    return 0 if run["summary"]["passed"] == run["summary"]["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
