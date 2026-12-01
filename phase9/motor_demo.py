"""Session-only UPDRS interface fixture. No clinical model is loaded here."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256

import numpy as np
import parselmouth as pm

from phase9.acoustics import FLOOR, Retake, Sample, decode, prepare

VERSION = "stub-0.1"
FEATURES = (
    ("Jitter", "Variation in the timing of vocal cycles."),
    ("Shimmer", "Variation in loudness from one vocal cycle to the next."),
    ("HNR", "Periodic voice energy relative to noise."),
)


def quality_window(sample, bounds=None):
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


def predict(audio, patient_id, history=(), *, now=None, checked_bounds=None):
    """Accept WAV bytes or the server's decoded Sample. Patient scope comes from OIDC."""
    if not patient_id:
        raise ValueError("A verified session identity is required.")
    now = now or datetime.now(UTC)
    response = dict(
        model_version=VERSION,
        timestamp=now.isoformat(),
        motor_updrs=None,
        interval=None,
        change_28d={"available": False, "value": None},
        alert={"cusum_triggered": None},
        top_features=[],
        history=list(history),
    )
    try:
        sample = audio if isinstance(audio, Sample) else decode(audio)
        # Only the internal decoded-sample path supplies the existing vowel gate bounds.
        quality_window(sample, checked_bounds if isinstance(audio, Sample) else None)
    except (Retake, pm.PraatError) as exc:
        return dict(
            response, quality={"passed": False, "issues": [str(exc)], "snr_db": None}
        )
    # TODO: replace fixture values with a speaker-held-out regressor, calibrated
    # conformal bounds, causal history features and TreeSHAP in motor-score points.
    # Hashing only gives repeatable illustrations. These numbers have no acoustic interpretation.
    seed = sha256(sample.wav_sha256.encode()).digest()
    features = [
        dict(name=name, meaning=meaning, shap=round((seed[i] - 128) / 32, 1))
        for i, (name, meaning) in enumerate(FEATURES)
    ]
    score = round(26 + sum(f["shap"] for f in features), 1)
    interval = dict(
        lower=round(score - 4.5, 1), upper=round(score + 4.5, 1), coverage=0.9
    )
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
        response["change_28d"] = dict(
            available=True, value=round(score - previous["motor_updrs"], 1)
        )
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
        quality={"passed": True, "snr_db": None, "issues": []},
        motor_updrs=score,
        interval=interval,
        alert={"cusum_triggered": alert},
        top_features=sorted(features, key=lambda f: -abs(f["shap"])),
        history=[*past, point],
    )
