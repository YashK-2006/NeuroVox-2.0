"""Portable inference using the fitted Figshare-only scaler and logistic head."""
import json
from pathlib import Path

import numpy as np

from phase9.acoustics import Retake
from shortvoice.acoustics import extract, UNITS
from screening.features import INPUTS, vector

MODEL = json.loads(Path(__file__).with_name("figshare_model.json").read_text())
if MODEL["features"] != INPUTS:
    raise ValueError("Figshare acoustic input order differs from the fitted model")


def classify(measurement):
    try:
        values = vector(measurement)
    except Retake as exc:
        return {"status": "insufficient", "reason": str(exc)}
    return explain(MODEL, values)


BIGVSAN = json.loads(Path(__file__).with_name("bigvsan_model.json").read_text())


def classify_bigvsan(sample):
    row, _ = extract(sample)
    values = np.array([row[name] for name in BIGVSAN["features"]])
    if not np.isfinite(values).all():
        return {"status": "insufficient", "reason": "The combined model needs measurable pitch, jitter, shimmer and harmonicity."}
    return dict(explain(BIGVSAN, values), start=row["start_sample"]/sample.rate, end=row["end_sample"]/sample.rate)


def explain(model, values):
    standardized = (values - model["mean"]) / model["scale"]
    score = float(standardized @ model["coefficients"] + model["intercept"])
    contributions = standardized * model["coefficients"]
    units = UNITS
    return {
        "status": "scored",
        "label": "PD" if score >= model["threshold"] else "HC",
        "score": score,
        "threshold": model["threshold"],
        "intercept": model["intercept"],
        "terms": [
            {"name": name, "unit": units[name], "value": float(values[i]),
             "mean": model["mean"][i], "scale": model["scale"][i],
             "weight": model["coefficients"][i], "points": float(contributions[i])}
            for i, name in enumerate(model["features"])
        ],
    }
