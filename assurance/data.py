"""Load the synthetic library, triggers and test scenarios, and fingerprint them."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def _load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


@lru_cache
def evidence():
    return {item["id"]: item for item in _load("evidence.json")["items"]}


@lru_cache
def answers():
    return {a["id"]: a for a in _load("answers.json")["answers"]}


@lru_cache
def triggers():
    return _load("triggers.json")["triggers"]


@lru_cache
def scenarios():
    return _load("scenarios.json")["scenarios"]


@lru_cache
def scripted_responses():
    return _load("scripted_responses.json")["responses"]


def fingerprint(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:8]


def data_version():
    """Changes whenever the evidence, answers, triggers or scenarios change."""
    names = ["evidence.json", "answers.json", "triggers.json", "scenarios.json"]
    return fingerprint([DATA / n for n in names])
