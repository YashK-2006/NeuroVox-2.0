"""Paths and run invariants for the private offline experiment."""

import json
import os
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAME = "ardominguezm-parkinson-tda-rmt-spectral-80304bd"
SOURCE = Path(os.environ.get("SHORTVOICE_SOURCE", ROOT / SOURCE_NAME))
SNAPSHOT_PATH = Path(
    os.environ.get(
        "SHORTVOICE_ZIP", ROOT / "parkinson-tda-rmt-spectral-v1.0.0-synthetic-data.zip"
    )
)
BASE = Path.home() / ".local/share/neurovox"
PRIVATE = Path(os.environ.get("SHORTVOICE_PRIVATE", BASE / "short-voice/run")).resolve()
PUBLIC = Path(os.environ.get("SHORTVOICE_REPORT", ROOT / "reports/short_voice"))
CHECKPOINT = BASE / "short-voice/checkpoint"
REV = "efa81aae7ff777e464159e0f877d54eac5b84f81"
WEIGHTS = "b41ab60fdcdc113ff164212c72b371dcd420a5773ca1f6c8f54d6809225ce072"


def setup():
    if "PHASE8_UNLOCK" in os.environ or PRIVATE.is_relative_to(ROOT):
        raise RuntimeError(
            "Unset PHASE8_UNLOCK and choose private storage outside the checkout"
        )
    PRIVATE.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)


def digest(data):
    return sha256(data).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
