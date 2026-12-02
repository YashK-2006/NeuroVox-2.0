"""Acoustic MDS-UPDRS motor severity and explainable symptom adapter powered by pure-NumPy NeuroVoz models."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import parselmouth as pm

from neurovoz.motor_updrs import (
    UPDRS_MODEL_VERSION,
    UPDRS_SCALE_MAX,
    predict_updrs_and_symptoms,
)
from phase9.acoustics import FLOOR, Retake, Sample, decode, prepare

VERSION = UPDRS_MODEL_VERSION
FEATURES = (
    ("Jitter", "Variation in the timing of vocal cycles."),
    ("Shimmer", "Variation in loudness from one vocal cycle to the next."),
    ("HNR", "Periodic voice energy relative to noise."),
)


def quality_window(
    sample: Sample, bounds: tuple[int, int] | None = None
) -> tuple[int, int]:
    bounds = prepare(sample) if bounds is None else bounds
    first, last = bounds
    sound = pm.Sound(sample.mono[first:last], sampling_frequency=sample.rate)
    values = sound.to_harmonicity_cc(minimum_pitch=FLOOR).values.ravel()
    valid = values[np.isfinite(values) & (values > -200)]
    if not valid.size or valid.mean() < 3:
        raise Retake(
            "Too little periodic voice above noise. Try a quieter room and hold a steady “ah”."
        )
    return bounds


def predict(
    audio: Sample | bytes,
    patient_id: str,
    history: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
    *,
    now: datetime | None = None,
    checked_bounds: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Accept WAV bytes or decoded Sample. Returns real NeuroVoz UPDRS + explainable symptoms."""
    if not patient_id:
        raise ValueError("A verified session identity is required.")
    now = now or datetime.now(UTC)
    response: dict[str, Any] = {
        "model_version": VERSION,
        "scale_max": UPDRS_SCALE_MAX,
        "timestamp": now.isoformat(),
        "motor_updrs": None,
        "raw_updrs": None,
        "severity_tier": None,
        "severity_label": None,
        "interval": None,
        "change_28d": {"available": False, "value": None},
        "alert": {"cusum_triggered": None},
        "top_features": [],
        "symptoms": [],
        "limitation_note": "",
        "cv_metrics": None,
        "history": list(history),
    }
    gate_details: list[dict[str, Any]] = []
    gate_ver = "legacy"
    gate_outcome = "FAIL"
    gate_warning = ""
    try:
        sample = audio if isinstance(audio, Sample) else decode(audio)
        from phase9.gate import evaluate_gate, gate_version

        gate_ver = gate_version()
        gres = evaluate_gate(
            sample,
            check_hnr=True,
            bounds=checked_bounds if isinstance(audio, Sample) else None,
        )
        gate_details = gres.to_details()
        gate_outcome = gres.outcome
        gate_warning = gres.warning
        if not gres.passed:
            raise Retake(gres.message, details=gate_details, reason_code=gres.reason_code)
        pred = predict_updrs_and_symptoms(sample)
    except (Retake, pm.PraatError, OSError, ValueError) as exc:
        details = exc.details if isinstance(exc, Retake) and exc.details else gate_details
        return dict(
            response,
            quality={"passed": False, "issues": [str(exc)], "snr_db": None},
            gate_version=gate_ver,
            gate_outcome="FAIL",
            gate_details=details,
        )

    score = float(pred["motor_updrs"])
    interval = dict(pred["interval"])
    past = [p for p in history if datetime.fromisoformat(p["date"]) <= now]
    nearby = [
        p
        for p in past
        if abs((now - datetime.fromisoformat(p["date"])) - timedelta(days=28))
        <= timedelta(days=3)
    ]
    if nearby:
        previous = min(
            nearby,
            key=lambda p: abs(
                now - datetime.fromisoformat(p["date"]) - timedelta(days=28)
            ),
        )
        response["change_28d"] = {
            "available": True, "value": round(score - previous["motor_updrs"], 1)
        }
    baseline = past[0]["motor_updrs"] if past else score
    cusum = max(0.0, (past[-1]["cusum"] if past else 0.0) + score - baseline - 1)
    alert = cusum >= 8
    point = dict(
        date=now.isoformat(),
        motor_updrs=score,
        **interval,
        cusum_triggered=alert,
        cusum=0.0 if alert else cusum,
    )
    return dict(
        response,
        quality={
            "passed": True,
            "snr_db": None,
            "issues": [],
            "warning": gate_warning or None,
        },
        motor_updrs=score,
        raw_updrs=pred["raw_updrs"],
        severity_tier=pred["severity_tier"],
        severity_label=pred["severity_label"],
        interval=interval,
        alert={"cusum_triggered": alert},
        top_features=pred["top_features"],
        symptoms=pred["symptoms"],
        limitation_note=pred["limitation_note"],
        cv_metrics=pred["cv_metrics"],
        history=[*past, point],
        gate_version=gate_ver,
        gate_outcome=gate_outcome,
        gate_details=gate_details,
    )
