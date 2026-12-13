"""Settings from environment variables, or a .env file in the project folder."""

import os
from dataclasses import dataclass

from .data import ROOT


def _read_dotenv():
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class Settings:
    model_id: str
    region: str
    backend: str  # "bedrock", "replay" or "scripted"


def load():
    _read_dotenv()
    model_id = os.environ.get("BEDROCK_MODEL_ID", "")
    return Settings(
        model_id=model_id,
        region=os.environ.get("AWS_REGION", "eu-west-2"),
        backend=os.environ.get("BACKEND", "bedrock" if model_id else "scripted"),
    )
