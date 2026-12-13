"""Model backends.

- BedrockBackend: calls Claude on Amazon Bedrock (Converse API). Every response is
  cached under runs/cache, keyed by model ID and prompt, so a live run can be
  replayed exactly (for a recording, or with no network).
- ScriptedBackend: returns pre-written stand-ins from data/scripted_responses.json.
  For showing the interface without AWS access. Not a test of any model.
"""

import hashlib
import json
import re
from pathlib import Path

from . import data
from .prompts import SYSTEM

CACHE_DIR = data.ROOT / "runs" / "cache"


class LLMError(Exception):
    pass


class BedrockBackend:
    def __init__(self, model_id, region, replay=False):
        if replay and not model_id:
            # Replay needs no AWS account: take the model ID from the recorded run.
            recorded = sorted(CACHE_DIR.glob("*.json")) if CACHE_DIR.exists() else []
            if recorded:
                model_id = json.loads(recorded[0].read_text())["model_id"]
        if not model_id:
            raise LLMError("No Bedrock model ID set. Run check_bedrock.py and put the ID in .env.")
        self.model_id = model_id
        self.region = region
        self.replay = replay
        self.label = f"Bedrock {'replay' if replay else 'live'}: {model_id} ({region})"
        self.is_model = True
        self.calls = 0
        self._client = None
        if not replay:
            import boto3

            self._client = boto3.client("bedrock-runtime", region_name=region)

    def _cache_path(self, user):
        key = hashlib.sha256(f"{self.model_id}\n{SYSTEM}\n{user}".encode()).hexdigest()
        return CACHE_DIR / f"{key}.json"

    def complete(self, user, key=None):
        path = self._cache_path(user)
        self.calls += 1
        if self.replay:
            if path.exists():
                return json.loads(path.read_text())["text"]
            raise LLMError(
                "No recorded response for this prompt and model. Run once with live Bedrock first."
            )
        resp = self._client.converse(
            modelId=self.model_id,
            system=[{"text": SYSTEM}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": 1500, "temperature": 0},
        )
        text = "".join(block.get("text", "") for block in resp["output"]["message"]["content"])
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model_id": self.model_id, "text": text}, indent=2))
        return text


class ScriptedBackend:
    label = "Scripted stand-ins (no model)"
    is_model = False

    def __init__(self):
        self.calls = 0
        self.responses = data.scripted_responses()

    def complete(self, user, key=None):
        self.calls += 1
        if key not in self.responses:
            raise LLMError(
                "Scripted mode only covers the built-in examples. Switch to Bedrock for new text."
            )
        return json.dumps(self.responses[key])


def parse_json(text):
    """Pull the first JSON object out of a model reply."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise LLMError(f"Model reply had no JSON: {text[:200]}")
    return json.loads(match.group(0))


def complete_json(backend, user, key=None):
    text = backend.complete(user, key=key)
    try:
        return parse_json(text)
    except (json.JSONDecodeError, LLMError):
        if not backend.is_model or getattr(backend, "replay", False):
            raise
        text = backend.complete(user + "\n\nReturn only one valid JSON object.", key=key)
        return parse_json(text)
