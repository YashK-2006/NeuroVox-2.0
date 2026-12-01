"""Versioned MaxAccuVocal screening model bundle export and cloud-safe inference API."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import parselmouth as pm
from scipy.special import expit, logit

from neurovoz.constants import (
    DISCLAIMER,
    MODEL_NAME,
    MODEL_VERSION,
    MODELS_DIR,
    ROOT,
    SEED,
)
from neurovoz.features import (
    VOWEL_BRANCH_A_FEATURES,
    extract_from_sample,
    extract_from_wav_bytes,
)
from phase9.acoustics import Retake, Sample

if TYPE_CHECKING:
    import pandas as pd

_BASE_DISPLAY: dict[str, tuple[str, str]] = {
    "jitter_local_pct": ("Jitter (local)", "%"),
    "jitter_abs_us": ("Jitter (absolute)", "µs"),
    "jitter_rap_pct": ("Jitter (RAP)", "%"),
    "jitter_ppq5_pct": ("Jitter (PPQ5)", "%"),
    "shimmer_local_pct": ("Shimmer (local)", "%"),
    "shimmer_db": ("Shimmer (dB)", "dB"),
    "shimmer_apq3_pct": ("Shimmer (APQ3)", "%"),
    "shimmer_apq5_pct": ("Shimmer (APQ5)", "%"),
    "shimmer_apq11_pct": ("Shimmer (APQ11)", "%"),
    "hnr_db": ("HNR", "dB"),
    "nhr_ratio": ("NHR", "ratio"),
    "f0_mean_hz": ("F0 mean", "Hz"),
    "f0_sd_hz": ("F0 SD", "Hz"),
    "f0_range_hz": ("F0 range", "Hz"),
    "f0_median_hz": ("F0 median", "Hz"),
    "f0_iqr_st": ("F0 IQR", "st"),
    "cpps_db": ("CPPS", "dB"),
    "f1_median_hz": ("F1 median", "Hz"),
    "f2_median_hz": ("F2 median", "Hz"),
    "f3_median_hz": ("F3 median", "Hz"),
    "f1_sd_hz": ("F1 SD", "Hz"),
    "f2_sd_hz": ("F2 SD", "Hz"),
    "f3_sd_hz": ("F3 SD", "Hz"),
    "spectral_centroid_mean_hz": ("Spectral centroid mean", "Hz"),
    "spectral_centroid_std_hz": ("Spectral centroid SD", "Hz"),
    "spectral_rolloff85_mean_hz": ("Spectral rolloff 85% mean", "Hz"),
    "spectral_rolloff85_std_hz": ("Spectral rolloff 85% SD", "Hz"),
    "spectral_flux_mean": ("Spectral flux mean", "ratio"),
    "spectral_flux_std": ("Spectral flux SD", "ratio"),
}

FEATURE_DISPLAY: dict[str, tuple[str, str]] = {
    **_BASE_DISPLAY,
    **{f"mfcc_{k}_mean": (f"MFCC {k} mean", "log") for k in range(1, 14)},
    **{f"mfcc_{k}_std": (f"MFCC {k} SD", "log") for k in range(1, 14)},
    **{f"dmfcc_{k}_mean": (f"Delta MFCC {k} mean", "Δlog") for k in range(1, 14)},
    **{f"dmfcc_{k}_std": (f"Delta MFCC {k} SD", "Δlog") for k in range(1, 14)},
}


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _raw_score(estimator: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(x), dtype=float)
    prob = np.clip(estimator.predict_proba(x)[:, 1], 1e-6, 1.0 - 1e-6)
    return np.asarray(logit(prob), dtype=float)


def predict_with_artifact(artifact: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    """Compute calibrated probabilities for an artifact dict and feature DataFrame."""
    x = artifact["scaler"].transform(
        artifact["imputer"].transform(df[artifact["feature_cols"]])
    )
    raw = _raw_score(artifact["estimator"], x)
    return np.asarray(
        artifact["platt"].predict_proba(raw.reshape(-1, 1))[:, 1], dtype=float
    )


def bundle_to_portable_json(
    bundle: dict[str, Any], *, sha256_hex: str | None = None
) -> dict[str, Any]:
    """Serialize a linear calibrated joblib bundle into pure-JSON weights for cloud inference."""
    est = bundle["estimator"]
    if not hasattr(est, "coef_"):
        raise ValueError("Portable JSON export supports linear estimators only")
    platt = bundle["platt"]
    a = float(platt.coef_[0, 0])
    c = float(platt.intercept_[0])
    w = a * np.asarray(est.coef_[0], dtype=float)
    intercept = float(a * float(est.intercept_[0]) + c)
    p_thresh = float(bundle["threshold"])
    return {
        "format": "neurovoz-linear-json-v1",
        "model_brand": str(bundle.get("model_brand", MODEL_NAME)),
        "model_version": str(bundle["model_version"]),
        "model_name": str(bundle["model_name"]),
        "task_family": str(bundle.get("task_family", "vowel_a")),
        "disclaimer": str(bundle["disclaimer"]),
        "features": list(bundle["feature_cols"]),
        "impute_median": [float(v) for v in bundle["imputer"].statistics_],
        "mean": [float(v) for v in bundle["scaler"].mean_],
        "scale": [float(v) for v in bundle["scaler"].scale_],
        "coefficients": [float(v) for v in w],
        "intercept": intercept,
        "probability_threshold": p_thresh,
        "threshold": float(logit(np.clip(p_thresh, 1e-6, 1.0 - 1e-6))),
        "threshold_spec90": float(bundle.get("threshold_spec90", p_thresh)),
        "source_joblib_sha256": sha256_hex or "",
    }


def fit_and_save_bundle(
    dev_df: pd.DataFrame,
    *,
    model_name: str,
    threshold_youden: float,
    threshold_spec90: float,
    out_path: Path | None = None,
) -> tuple[dict[str, Any], Path, str]:
    """Fit winning /a/ model on full development set and export versioned joblib + JSON."""
    import joblib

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
    if hasattr(bundle["estimator"], "coef_"):
        json_dest = dest.with_suffix(".json")
        json_dest.write_text(
            json.dumps(bundle_to_portable_json(bundle, sha256_hex=sha), indent=2) + "\n"
        )
    return bundle, dest, sha


def load_bundle(bundle_path: Path | str | None = None) -> dict[str, Any]:
    if bundle_path is not None:
        path = Path(bundle_path)
    else:
        json_pref = MODELS_DIR / f"{MODEL_NAME}.json"
        if json_pref.exists():
            path = json_pref
        else:
            joblib_pref = MODELS_DIR / f"{MODEL_NAME}.joblib"
            path = (
                joblib_pref
                if joblib_pref.exists()
                else (MODELS_DIR / "neurovoz_screening_v1.joblib")
            )
    if path.suffix == ".json":
        payload: dict[str, Any] = json.loads(path.read_text())
        return payload
    import joblib

    bundle: dict[str, Any] = joblib.load(path)
    return bundle


def _score_features_with_terms(
    bundle: dict[str, Any], feats: dict[str, Any]
) -> dict[str, Any]:
    if bundle.get("format") == "neurovoz-linear-json-v1":
        cols = list(bundle["features"])
        vals = np.array([float(feats[c]) for c in cols], dtype=np.float64)
        imp_med = np.asarray(bundle["impute_median"], dtype=np.float64)
        mean = np.asarray(bundle["mean"], dtype=np.float64)
        scale = np.asarray(bundle["scale"], dtype=np.float64)
        w = np.asarray(bundle["coefficients"], dtype=np.float64)
        intercept = float(bundle["intercept"])

        imputed = np.where(np.isfinite(vals), vals, imp_med)
        standardized = (imputed - mean) / scale
        contributions = standardized * w
        score = float(np.sum(contributions) + intercept)
        prob = float(expit(score))
        p_thresh = float(bundle["probability_threshold"])
        score_thresh = float(bundle["threshold"])
        terms = [
            {
                "name": FEATURE_DISPLAY.get(col, (col, "value"))[0],
                "feature_key": col,
                "unit": FEATURE_DISPLAY.get(col, (col, "value"))[1],
                "value": float(imputed[i]),
                "mean": float(mean[i]),
                "scale": float(scale[i]),
                "weight": float(w[i]),
                "points": float(contributions[i]),
            }
            for i, col in enumerate(cols)
        ]
        return {
            "probability": prob,
            "label": "PD" if prob >= p_thresh else "HC",
            "score": score,
            "threshold": score_thresh,
            "probability_threshold": p_thresh,
            "intercept": intercept,
            "terms": terms,
        }

    # Sklearn/joblib bundle path (offline dev/evaluation)
    import pandas as pd

    cols = list(bundle["feature_cols"])
    raw_vals = np.array([float(feats[c]) for c in cols], dtype=float)
    row_df = pd.DataFrame([dict(zip(cols, raw_vals, strict=True))])

    imp = bundle["imputer"]
    sc = bundle["scaler"]
    est = bundle["estimator"]
    platt = bundle["platt"]

    imputed = imp.transform(row_df)[0]
    standardized = sc.transform(imputed.reshape(1, -1))[0]
    prob = float(predict_with_artifact(bundle, row_df)[0])
    p_thresh = float(bundle["threshold"])
    score_thresh = float(logit(np.clip(p_thresh, 1e-6, 1.0 - 1e-6)))

    terms = []
    if hasattr(est, "coef_"):
        a = float(platt.coef_[0, 0])
        c = float(platt.intercept_[0])
        w = a * np.asarray(est.coef_[0], dtype=float)
        intercept = float(a * float(est.intercept_[0]) + c)
        contributions = standardized * w
        score = float(np.sum(contributions) + intercept)
        for i, col in enumerate(cols):
            disp_name, unit = FEATURE_DISPLAY.get(col, (col, "value"))
            terms.append(
                {
                    "name": disp_name,
                    "feature_key": col,
                    "unit": unit,
                    "value": float(imputed[i]),
                    "mean": float(sc.mean_[i]),
                    "scale": float(sc.scale_[i]),
                    "weight": float(w[i]),
                    "points": float(contributions[i]),
                }
            )
    else:
        score = float(logit(np.clip(prob, 1e-6, 1.0 - 1e-6)))
        intercept = score

    return {
        "probability": prob,
        "label": "PD" if prob >= p_thresh else "HC",
        "score": score,
        "threshold": score_thresh,
        "probability_threshold": p_thresh,
        "intercept": intercept,
        "terms": terms,
    }


def classify_sample(
    sample: Sample, *, bundle_path: str | Path | None = None
) -> dict[str, Any]:
    """Score a decoded Phase 9 Sample with MaxAccuVocal in the web UI schema."""
    bundle = load_bundle(bundle_path)
    brand = str(bundle.get("model_brand", MODEL_NAME))
    try:
        feats = extract_from_sample(
            sample, task_family="vowel_a", enforce_ah_gate=True
        )
        scored = _score_features_with_terms(bundle, feats)
        return {
            "status": "scored",
            "model_name": brand,
            "model_version": str(bundle["model_version"]),
            "disclaimer": str(bundle["disclaimer"]),
            "start": float(feats["start_sample"] / sample.rate),
            "end": float(feats["end_sample"] / sample.rate),
            "app_gate_passed": bool(feats["app_gate_passed"]),
            **scored,
        }
    except (Retake, pm.PraatError, ValueError, OSError) as exc:
        return {
            "status": "insufficient",
            "model_name": brand,
            "model_version": str(bundle["model_version"]),
            "disclaimer": str(bundle["disclaimer"]),
            "reason": str(exc),
        }


def predict_screening(
    audio_path: str | Path,
    *,
    bundle_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run standalone PD-vs-HC research screening inference on one WAV file."""
    bundle = load_bundle(bundle_path)
    threshold = float(
        bundle.get("probability_threshold", bundle.get("threshold", 0.5))
    )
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
        scored = _score_features_with_terms(bundle, feats)
        prob = float(scored["probability"])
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
