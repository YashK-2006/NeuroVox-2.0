"""Versioned screening model bundle export and standalone predict_screening() API."""

from __future__ import annotations

import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import parselmouth as pm

from neurovoz.constants import (
    DISCLAIMER,
    MODEL_NAME,
    MODEL_VERSION,
    MODELS_DIR,
    ROOT,
    SEED,
)
from neurovoz.features import VOWEL_BRANCH_A_FEATURES, extract_from_wav_bytes
from neurovoz.train import predict_with_artifact
from phase9.acoustics import Retake


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def fit_and_save_bundle(
    dev_df: pd.DataFrame,
    *,
    model_name: str,
    threshold_youden: float,
    threshold_spec90: float,
    out_path: Path | None = None,
) -> tuple[dict[str, Any], Path, str]:
    """Fit winning /a/ model on full development set and export versioned joblib."""
    from neurovoz.train import fit_calibrated_model

    if set(dev_df["partition"].unique()) != {"development"}:
        raise AssertionError("Bundle export must train on development partition only!")
    va_dev = dev_df[dev_df["extract_ok"] & (dev_df["task_family"] == "vowel_a")].copy()
    feat_cols = list(VOWEL_BRANCH_A_FEATURES)
    artifact, meta, _ = fit_calibrated_model(
        va_dev, feat_cols, model_name, inner_seed=SEED + 500
    )

    bundle = {
        "model_brand": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "disclaimer": DISCLAIMER,
        "task_family": "vowel_a",
        "model_name": model_name,
        "best_params": meta["best_params"],
        "feature_cols": artifact["feature_cols"],
        "imputer": artifact["imputer"],
        "scaler": artifact["scaler"],
        "estimator": artifact["estimator"],
        "platt": artifact["platt"],
        "threshold": float(threshold_youden),
        "threshold_spec90": float(threshold_spec90),
        "n_dev_speakers": int(va_dev["speaker_id"].nunique()),
        "n_dev_recordings": len(va_dev),
        "git_hash": _git_hash(),
        "created_utc": datetime.now(UTC).isoformat(),
    }

    dest = out_path or (MODELS_DIR / "neurovoz_screening_v1.joblib")
    dest.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, dest)
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".sha256").write_text(f"{sha}  {dest.name}\n")
    return bundle, dest, sha


def load_bundle(bundle_path: Path | str | None = None) -> dict[str, Any]:
    if bundle_path is not None:
        path = Path(bundle_path)
    else:
        preferred = MODELS_DIR / f"{MODEL_NAME}.joblib"
        path = preferred if preferred.exists() else (MODELS_DIR / "neurovoz_screening_v1.joblib")
    bundle: dict[str, Any] = joblib.load(path)
    return bundle


def predict_screening(
    audio_path: str | Path,
    *,
    bundle_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run standalone PD-vs-HC research screening inference on one WAV file."""
    bundle = load_bundle(bundle_path)
    threshold = float(bundle["threshold"])
    base_meta = {
        "threshold": threshold,
        "model_name": str(bundle.get("model_brand", MODEL_NAME)),
        "model_version": str(bundle["model_version"]),
        "disclaimer": str(bundle["disclaimer"]),
    }
    try:
        wav_bytes = Path(audio_path).read_bytes()
        feats = extract_from_wav_bytes(
            wav_bytes, task_family="vowel_a", enforce_ah_gate=True
        )
        row_df = pd.DataFrame([{c: feats[c] for c in bundle["feature_cols"]}])
        prob = float(predict_with_artifact(bundle, row_df)[0])
        return {
            **base_meta,
            "probability": prob,
            "label": "PD" if prob >= threshold else "HC",
            "quality_ok": True,
            "app_gate_passed": bool(feats["app_gate_passed"]),
            "reason": "",
        }
    except (Retake, pm.PraatError, ValueError, OSError) as exc:
        return {
            **base_meta,
            "probability": None,
            "label": None,
            "quality_ok": False,
            "app_gate_passed": False,
            "reason": str(exc),
        }
