"""Portable inference using the fitted Figshare-only scaler and logistic head."""
import json
from pathlib import Path

import numpy as np

from phase9.acoustics import Retake
from screening.features import FIELDS, INPUTS, vector

MODEL = json.loads(Path(__file__).with_name("figshare_model.json").read_text())
if MODEL["features"] != INPUTS:
    raise ValueError("Figshare acoustic input order differs from the fitted model")


def classify(measurement):
    try:
        values = vector(measurement)
    except Retake as exc:
        return {"status": "insufficient", "reason": str(exc)}
    standardized = (values - MODEL["mean"]) / MODEL["scale"]
    score = float(standardized @ MODEL["coefficients"] + MODEL["intercept"])
    contributions = standardized * MODEL["coefficients"]
    units = {field["name"]: field["unit"] for field in FIELDS}
    return {
        "status": "scored",
        "label": "PD" if score >= MODEL["threshold"] else "HC",
        "score": score,
        "threshold": MODEL["threshold"],
        "intercept": MODEL["intercept"],
        "terms": [
            {"name": name, "unit": units[name], "value": float(values[i]),
             "mean": MODEL["mean"][i], "scale": MODEL["scale"][i],
             "weight": MODEL["coefficients"][i], "points": float(contributions[i])}
            for i, name in enumerate(INPUTS)
        ],
    }
