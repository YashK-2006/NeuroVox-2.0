"""Validated mapping from a Phase 9 result to model inputs."""

import json
from pathlib import Path

import numpy as np

from phase9.acoustics import Retake, analyze, decode

SCHEMA = json.loads(Path(__file__).with_name("schema_v1.json").read_text())
FIELDS = SCHEMA["fields"]
INPUTS = [r["name"] for r in FIELDS if r["input"]]


def vector(result):
    rows = result["rows"]
    if [(r["name"], r["unit"]) for r in rows] != [
        (s["name"], s["unit"]) for s in FIELDS
    ]:
        raise ValueError(
            "Phase 9 measurement names, units or order differ from schema v1"
        )
    values = {r["name"]: r["value"] for r in rows}
    missing = [k for k in INPUTS if values[k] is None or not np.isfinite(values[k])]
    if missing:
        raise Retake("Unavailable required measurements: " + ", ".join(missing))
    return np.array([values[k] for k in INPUTS], dtype=np.float64)


def extract(wav):
    result = analyze(decode(wav))
    return result, vector(result)
