"""Pure-NumPy UPDRS severity and explainable motor-symptom estimator trained on NeuroVoz dev."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

from neurovoz.constants import CACHE_DIR, MODELS_DIR, RESULTS_DIR, SEED
from neurovoz.features import VOWEL_BRANCH_A_FEATURES, extract_from_sample
from neurovoz.inference import FEATURE_DISPLAY
from phase9.acoustics import Sample

UPDRS_MODEL_VERSION = "neurovoz-updrs-v1.0.0"
UPDRS_MODEL_PATH = MODELS_DIR / "MaxAccuVocal_UPDRS.json"
UPDRS_SCALE_MAX = 132.0  # MDS-UPDRS Part III motor exam scale (0-132).

SEVERITY_TIERS: tuple[tuple[str, str, float, float], ...] = (
    ("minimal", "Minimal / control-like range (< 8 pts)", -math.inf, 8.0),
    ("mild", "Mild motor severity range (8-12 pts)", 8.0, 13.0),
    ("moderate", "Moderate motor severity range (13-24 pts)", 13.0, 24.0001),
    ("marked", "Marked motor severity range (> 24 pts)", 24.0001, math.inf),
)

SYMPTOM_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "hypophonic_voice",
        "name": "Hypophonic voice (reduced vocal strength)",
        "domain": "Voice / laryngeal hypokinesia",
        "source_col": "hypophonic_voice",
        "positive_thresh": None,
        "c_reg": 0.005,
        "description": (
            "Soft, weak, or breath-limited sustained phonation linked to laryngeal "
            "bradykinesia and reduced subglottal driving pressure."
        ),
    },
    {
        "key": "dysphonia_grbas_g",
        "name": "Overall dysphonia grade (GRBAS-G)",
        "domain": "Perceptual glottal voice quality",
        "source_col": "grbas_G",
        "positive_thresh": 0.0,
        "c_reg": 0.005,
        "description": (
            "Clinician-rated overall phonatory abnormality combining irregular vocal "
            "fold vibration, roughness, and reduced harmonic clarity."
        ),
    },
    {
        "key": "breathiness_grbas_b",
        "name": "Laryngeal breathiness (GRBAS-B)",
        "domain": "Glottal closure insufficiency",
        "source_col": "grbas_B",
        "positive_thresh": 0.0,
        "c_reg": 0.005,
        "description": (
            "Audible turbulent airflow escaping through incompletely adducted vocal folds "
            "during sustained phonation."
        ),
    },
    {
        "key": "vocal_tremor",
        "name": "Vocal tremor",
        "domain": "Laryngeal oscillatory tremor",
        "source_col": "vocal_tremor",
        "positive_thresh": None,
        "c_reg": 0.01,
        "description": (
            "Periodic low-frequency oscillation in pitch contour, amplitude envelope, or "
            "laryngeal motor steadiness."
        ),
    },
    {
        "key": "sialorrhoea",
        "name": "Sialorrhoea correlate (salivary pooling)",
        "domain": "Bulbar / oropharyngeal motor control",
        "source_col": "sialorrhoea",
        "positive_thresh": None,
        "c_reg": 0.01,
        "description": (
            "Indirect acoustic correlate of slowed automatic swallowing and "
            "supraglottic secretion pooling."
        ),
    },
    {
        "key": "dysphagia",
        "name": "Dysphagia correlate (swallowing difficulty)",
        "domain": "Bulbar / pharyngeal motor control",
        "source_col": "dysphagia",
        "positive_thresh": None,
        "c_reg": 0.3,
        "description": (
            "Indirect pharyngeal resonance and vocal quality correlate associated with "
            "clinician-recorded swallowing impairment."
        ),
    },
)

LIMITATION_NOTE = (
    "Sustained /a/ acoustics directly capture laryngeal, phonatory, and bulbar motor "
    "involvement (hypophonia, dysphonia, breathiness, vocal tremor, and indirect bulbar "
    "correlates). MDS-UPDRS Part III limb bradykinesia, rigidity, finger tapping, and "
    "postural gait items cannot be measured from a single vowel recording alone."
)


def _tier_for_score(score: float) -> tuple[str, str]:
    for key, label, lo, hi in SEVERITY_TIERS:
        if lo <= score < hi:
            return key, label
    return SEVERITY_TIERS[-1][0], SEVERITY_TIERS[-1][1]


def _compute_tier_prevalence(meta_df: Any, target_col: str, positive_thresh: float | None) -> dict[str, dict[str, Any]]:
    """Compute real observed NeuroVoz dev prevalence inside each UPDRS score tier."""
    # Only include verified dev rows with non-missing target and valid UPDRS/HC status.
    valid = meta_df[(meta_df["y"] == 0) | meta_df["updrs_scale"].notna()].copy()
    valid["updrs_eff"] = np.where(valid["y"] == 0, 0.0, valid["updrs_scale"])
    if positive_thresh is None:
        valid = valid[valid[target_col].isin([0.0, 1.0])].copy()
        valid["target"] = valid[target_col].astype(int)
    else:
        valid = valid[valid[target_col].notna()].copy()
        valid["target"] = (valid[target_col] > positive_thresh).astype(int)

    rates: dict[str, dict[str, Any]] = {}
    for key, label, lo, hi in SEVERITY_TIERS:
        sub = valid[(valid["updrs_eff"] >= lo) & (valid["updrs_eff"] < hi)]
        n_tot = len(sub)
        n_pos = int(sub["target"].sum()) if n_tot else 0
        pct = float(n_pos / n_tot) if n_tot else 0.0
        rates[key] = {
            "tier_label": label,
            "n_pos": n_pos,
            "n_total": n_tot,
            "prevalence": round(pct, 4),
        }
    return rates


def _fit_standardized_linear(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    *,
    kind: str,
    param: float,
) -> dict[str, Any]:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    imp = SimpleImputer(strategy="median").fit(X)
    Xi = imp.transform(X)
    sc = StandardScaler().fit(Xi)
    Xs = sc.transform(Xi)
    if kind == "ridge":
        est = Ridge(alpha=float(param), random_state=SEED).fit(Xs, y, sample_weight=weights)
        coef = np.asarray(est.coef_, dtype=float).ravel()
        intercept = float(est.intercept_)
    elif kind == "logreg":
        est = LogisticRegression(
            C=float(param),
            class_weight="balanced",
            max_iter=1500,
            random_state=SEED,
        ).fit(Xs, y.astype(int), sample_weight=weights)
        coef = np.asarray(est.coef_[0], dtype=float).ravel()
        intercept = float(est.intercept_[0])
    else:
        raise ValueError(f"Unsupported linear estimator kind: {kind}")

    return {
        "impute_median": [float(v) for v in imp.statistics_],
        "mean": [float(v) for v in sc.mean_],
        "scale": [float(v) if abs(float(v)) > 1e-12 else 1.0 for v in sc.scale_],
        "coefficients": [float(v) for v in coef],
        "intercept": intercept,
    }


def _evaluate_and_export(out_path: Path | None = None) -> dict[str, Any]:
    """Train UPDRS + 6 symptom models strictly on NeuroVoz dev, log one-shot held-out metrics."""
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.metrics import mean_absolute_error, roc_auc_score
    from sklearn.model_selection import GroupKFold

    out_path = Path(out_path) if out_path else UPDRS_MODEL_PATH
    feat_cols = list(VOWEL_BRANCH_A_FEATURES)

    man = pd.read_parquet(CACHE_DIR / "manifest.parquet")
    dev_all = pd.read_parquet(CACHE_DIR / "development_features.parquet")
    test_all = pd.read_parquet(CACHE_DIR / "test_features.parquet")

    meta = man[man["verified_cohort"]].drop_duplicates("speaker_id").set_index("speaker_id")
    clinical_cols = [
        "updrs_scale",
        "hy_stadium",
        "hypophonic_voice",
        "grbas_G",
        "grbas_B",
        "vocal_tremor",
        "sialorrhoea",
        "dysphagia",
    ]

    dev_va = dev_all[(dev_all["task_family"] == "vowel_a") & dev_all["extract_ok"]].copy()
    test_va = test_all[(test_all["task_family"] == "vowel_a") & test_all["extract_ok"]].copy()
    for df in (dev_va, test_va):
        for col in clinical_cols:
            df[col] = df["speaker_id"].map(meta[col])

    # 1. UPDRS Regression (strictly on dev speakers: 44 HC=0.0 + 37 PD=updrs_scale)
    dev_u = dev_va[(dev_va["y"] == 0) | dev_va["updrs_scale"].notna()].copy()
    dev_u["updrs_eff"] = np.where(dev_u["y"] == 0, 0.0, dev_u["updrs_scale"])
    X_u = dev_u[feat_cols].to_numpy(float)
    y_u = dev_u["updrs_eff"].to_numpy(float)
    g_u = dev_u["speaker_id"].to_numpy()
    w_u = (1.0 / dev_u.groupby("speaker_id")["updrs_eff"].transform("count")).to_numpy(float)

    gkf = GroupKFold(n_splits=5)
    oof_u = np.zeros_like(y_u)
    alpha_u = 100.0
    for tr, te in gkf.split(X_u, y_u, g_u):
        params = _fit_standardized_linear(X_u[tr], y_u[tr], w_u[tr], kind="ridge", param=alpha_u)
        oof_u[te] = np.clip(_score_linear_matrix(X_u[te], params), 0.0, UPDRS_SCALE_MAX)

    dev_sp = (
        dev_u.assign(pred=oof_u)
        .groupby("speaker_id")
        .agg(y=("updrs_eff", "first"), pred=("pred", "mean"), cls=("y", "first"))
    )
    q90_halfwidth = float(np.quantile(np.abs(dev_sp["y"] - dev_sp["pred"]), 0.90))
    pd_dev_sp = dev_sp[dev_sp["cls"] == 1]
    all_sp_r = spearmanr(dev_sp["y"], dev_sp["pred"])
    pd_sp_r = spearmanr(pd_dev_sp["y"], pd_dev_sp["pred"])

    updrs_params = _fit_standardized_linear(X_u, y_u, w_u, kind="ridge", param=alpha_u)
    updrs_params.update(
        {
            "alpha": alpha_u,
            "scale_max": UPDRS_SCALE_MAX,
            "conformal_halfwidth": round(q90_halfwidth, 4),
            "cv_metrics": {
                "n_dev_speakers": len(dev_sp),
                "n_dev_pd_speakers": len(pd_dev_sp),
                "all_mae": round(float(mean_absolute_error(dev_sp["y"], dev_sp["pred"])), 4),
                "all_spearman": round(float(all_sp_r.statistic), 4),
                "all_spearman_p": float(all_sp_r.pvalue),
                "pd_mae": round(float(mean_absolute_error(pd_dev_sp["y"], pd_dev_sp["pred"])), 4),
                "pd_spearman": round(float(pd_sp_r.statistic), 4),
                "pd_spearman_p": float(pd_sp_r.pvalue),
                "q90_halfwidth": round(q90_halfwidth, 4),
            },
        }
    )

    # Hold-out test evaluation (scored once, NEVER used for selection or tuning)
    test_u = test_va[(test_va["y"] == 0) | test_va["updrs_scale"].notna()].copy()
    test_u["updrs_eff"] = np.where(test_u["y"] == 0, 0.0, test_u["updrs_scale"])
    test_preds_u = np.clip(
        _score_linear_matrix(test_u[feat_cols].to_numpy(float), updrs_params),
        0.0,
        UPDRS_SCALE_MAX,
    )
    test_sp = (
        test_u.assign(pred=test_preds_u)
        .groupby("speaker_id")
        .agg(y=("updrs_eff", "first"), pred=("pred", "mean"), cls=("y", "first"))
    )
    pd_test_sp = test_sp[test_sp["cls"] == 1]
    t_all_r = spearmanr(test_sp["y"], test_sp["pred"])
    t_pd_r = spearmanr(pd_test_sp["y"], pd_test_sp["pred"])

    eval_rows: list[dict[str, Any]] = [
        {
            "target": "motor_updrs_score",
            "dev_n": len(dev_sp),
            "dev_pos_or_pd": len(pd_dev_sp),
            "dev_metric_name": "cv_mae_and_spearman",
            "dev_metric": updrs_params["cv_metrics"]["all_mae"],
            "dev_secondary": updrs_params["cv_metrics"]["all_spearman"],
            "test_n": len(test_sp),
            "test_pos_or_pd": len(pd_test_sp),
            "test_metric_name": "test_mae_and_spearman",
            "test_metric": round(float(mean_absolute_error(test_sp["y"], test_sp["pred"])), 4),
            "test_secondary": round(float(t_all_r.statistic), 4),
            "notes": (
                f"PD-only CV r={updrs_params['cv_metrics']['pd_spearman']:.3f} | "
                f"PD-only Test r={t_pd_r.statistic:.3f}, MAE={mean_absolute_error(pd_test_sp['y'], pd_test_sp['pred']):.3f}, "
                f"90% cov={float(np.mean(np.abs(test_sp['y'] - test_sp['pred']) <= q90_halfwidth)):.3f}"
            ),
        }
    ]

    # 2. Clinical Symptom Heads (strictly fitted on dev, evaluated once on locked test)
    dev_meta_unique = meta.loc[dev_va["speaker_id"].unique()]
    symptom_bundles: list[dict[str, Any]] = []
    for spec in SYMPTOM_SPECS:
        col = spec["source_col"]
        thresh = spec["positive_thresh"]
        if thresh is None:
            sub_dev = dev_va[dev_va[col].isin([0.0, 1.0])].copy()
            sub_dev["target"] = sub_dev[col].astype(int)
            sub_test = test_va[test_va[col].isin([0.0, 1.0])].copy()
            sub_test["target"] = sub_test[col].astype(int)
        else:
            sub_dev = dev_va[dev_va[col].notna()].copy()
            sub_dev["target"] = (sub_dev[col] > thresh).astype(int)
            sub_test = test_va[test_va[col].notna()].copy()
            sub_test["target"] = (sub_test[col] > thresh).astype(int)

        Xd = sub_dev[feat_cols].to_numpy(float)
        yd = sub_dev["target"].to_numpy(int)
        gd = sub_dev["speaker_id"].to_numpy()
        wd = (1.0 / sub_dev.groupby("speaker_id")["target"].transform("count")).to_numpy(float)

        n_splits = min(5, max(2, int(sub_dev.drop_duplicates("speaker_id")["target"].sum())))
        oof_s = np.zeros(len(yd), dtype=float)
        for tr, te in GroupKFold(n_splits=n_splits).split(Xd, yd, gd):
            sp_params = _fit_standardized_linear(
                Xd[tr], yd[tr], wd[tr], kind="logreg", param=spec["c_reg"]
            )
            oof_s[te] = expit(_score_linear_matrix(Xd[te], sp_params))
        sp_cv = (
            sub_dev.assign(p=oof_s)
            .groupby("speaker_id")
            .agg(y=("target", "first"), p=("p", "mean"))
        )
        dev_auc = float(roc_auc_score(sp_cv["y"], sp_cv["p"]))

        fitted = _fit_standardized_linear(Xd, yd, wd, kind="logreg", param=spec["c_reg"])
        tier_rates = _compute_tier_prevalence(dev_meta_unique, col, thresh)

        test_probs = expit(_score_linear_matrix(sub_test[feat_cols].to_numpy(float), fitted))
        sp_te = (
            sub_test.assign(p=test_probs)
            .groupby("speaker_id")
            .agg(y=("target", "first"), p=("p", "mean"))
        )
        test_n_pos = int(sp_te["y"].sum())
        test_auc = (
            float(roc_auc_score(sp_te["y"], sp_te["p"]))
            if 0 < test_n_pos < len(sp_te)
            else float("nan")
        )

        symptom_bundles.append(
            {
                "key": spec["key"],
                "name": spec["name"],
                "domain": spec["domain"],
                "description": spec["description"],
                "c_reg": spec["c_reg"],
                "dev_cv_auroc": round(dev_auc, 4),
                "dev_n_pos": int(sp_cv["y"].sum()),
                "dev_n_total": len(sp_cv),
                "test_auroc": None if math.isnan(test_auc) else round(test_auc, 4),
                "test_n_pos": test_n_pos,
                "test_n_total": len(sp_te),
                "tier_rates": tier_rates,
                **fitted,
            }
        )
        eval_rows.append(
            {
                "target": spec["key"],
                "dev_n": len(sp_cv),
                "dev_pos_or_pd": int(sp_cv["y"].sum()),
                "dev_metric_name": "cv_auroc",
                "dev_metric": round(dev_auc, 4),
                "dev_secondary": round(float(sp_cv["y"].mean()), 4),
                "test_n": len(sp_te),
                "test_pos_or_pd": test_n_pos,
                "test_metric_name": "test_auroc",
                "test_metric": None if math.isnan(test_auc) else round(test_auc, 4),
                "test_secondary": round(float(sp_te["y"].mean()), 4),
                "notes": f"tier_marked_prev={tier_rates['marked']['prevalence']:.2f}",
            }
        )

    payload = {
        "format": "neurovoz-updrs-symptoms-json-v1",
        "model_name": "MaxAccuVocal-UPDRS",
        "model_version": UPDRS_MODEL_VERSION,
        "dataset": "NeuroVoz Castilian Spanish (86 verified dev speakers)",
        "scale_max": UPDRS_SCALE_MAX,
        "features": feat_cols,
        "updrs_model": updrs_params,
        "symptoms": symptom_bundles,
        "limitation_note": LIMITATION_NOTE,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    eval_df = pd.DataFrame(eval_rows)
    (RESULTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(RESULTS_DIR / "tables" / "updrs_symptom_eval.csv", index=False)
    print(f"Wrote {out_path}")
    print(eval_df.to_string(index=False))
    return payload


def _score_linear_matrix(X: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Vectorized imputation + standardization + dot product in pure NumPy."""
    med = np.asarray(params["impute_median"], dtype=float)
    mean = np.asarray(params["mean"], dtype=float)
    scale = np.asarray(params["scale"], dtype=float)
    coef = np.asarray(params["coefficients"], dtype=float)
    Xi = np.where(np.isnan(X), med, X)
    z = (Xi - mean) / scale
    return z @ coef + float(params["intercept"])


@lru_cache(maxsize=2)
def load_updrs_bundle(path: str | None = None) -> dict[str, Any]:
    target = Path(path) if path else UPDRS_MODEL_PATH
    return json.loads(target.read_text(encoding="utf-8"))


def _feature_meta(col: str) -> tuple[str, str]:
    return FEATURE_DISPLAY.get(col, (col.replace("_", " "), "unit"))


def _format_val(val: float) -> str:
    if not math.isfinite(val):
        return "Unavailable"
    if abs(val) >= 100:
        return f"{val:.1f}"
    if abs(val) >= 1:
        return f"{val:.2f}"
    return f"{val:.4g}"


def predict_updrs_and_symptoms(
    sample: Sample,
    *,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute UPDRS motor score, additive point drivers, and explainable symptoms in pure NumPy."""
    bundle = load_updrs_bundle(str(model_path) if model_path else None)
    feat_cols: list[str] = bundle["features"]
    extracted = extract_from_sample(sample, task_family="vowel_a", enforce_ah_gate=False)
    raw_vec = np.array([float(extracted.get(col, np.nan)) for col in feat_cols], dtype=float)

    # 1. Motor UPDRS point score & exact linear feature contributions
    u_mod = bundle["updrs_model"]
    u_med = np.asarray(u_mod["impute_median"], dtype=float)
    u_mean = np.asarray(u_mod["mean"], dtype=float)
    u_scale = np.asarray(u_mod["scale"], dtype=float)
    u_coef = np.asarray(u_mod["coefficients"], dtype=float)
    u_imputed = np.where(np.isnan(raw_vec), u_med, raw_vec)
    u_z = (u_imputed - u_mean) / u_scale
    u_contribs = u_z * u_coef
    raw_updrs = float(np.sum(u_contribs) + float(u_mod["intercept"]))
    motor_updrs = round(float(np.clip(raw_updrs, 0.0, UPDRS_SCALE_MAX)), 1)

    q90 = float(u_mod["conformal_halfwidth"])
    lower = round(float(np.clip(motor_updrs - q90, 0.0, UPDRS_SCALE_MAX)), 1)
    upper = round(float(np.clip(motor_updrs + q90, 0.0, UPDRS_SCALE_MAX)), 1)
    tier_key, tier_label = _tier_for_score(motor_updrs)

    order_u = np.argsort(-np.abs(u_contribs))
    top_features: list[dict[str, Any]] = []
    for idx in order_u[:8]:
        col = feat_cols[int(idx)]
        fname, unit = _feature_meta(col)
        val = float(u_imputed[int(idx)])
        delta = round(float(u_contribs[int(idx)]), 2)
        direction = "increased" if delta >= 0 else "lowered"
        top_features.append(
            {
                "key": col,
                "name": fname,
                "value": val,
                "unit": unit,
                "shap": delta,
                "meaning": (
                    f"Measured {_format_val(val)} {unit} {direction} the estimated UPDRS "
                    f"score by {abs(delta):.2f} pts."
                ),
            }
        )

    # 2. Explainable clinical motor & bulbar symptoms anchored to score tier & sample acoustics
    symptom_items: list[dict[str, Any]] = []
    for sym in bundle["symptoms"]:
        s_med = np.asarray(sym["impute_median"], dtype=float)
        s_mean = np.asarray(sym["mean"], dtype=float)
        s_scale = np.asarray(sym["scale"], dtype=float)
        s_coef = np.asarray(sym["coefficients"], dtype=float)
        s_imp = np.where(np.isnan(raw_vec), s_med, raw_vec)
        s_z = (s_imp - s_mean) / s_scale
        s_contribs = s_z * s_coef
        logit = float(np.sum(s_contribs) + float(sym["intercept"]))
        prob = float(expit(logit))

        if prob >= 0.65:
            status = "Elevated acoustic signature"
        elif prob >= 0.45:
            status = "Borderline acoustic signature"
        else:
            status = "Low acoustic signature"

        tier_info = sym["tier_rates"][tier_key]
        pct_cohort = round(100.0 * float(tier_info["prevalence"]))
        top_s_idx = np.argsort(-np.abs(s_contribs))[:3]
        drivers: list[dict[str, Any]] = []
        driver_phrases: list[str] = []
        for idx in top_s_idx:
            col = feat_cols[int(idx)]
            fname, unit = _feature_meta(col)
            val = float(s_imp[int(idx)])
            eff = float(s_contribs[int(idx)])
            z_dir = "above" if float(s_z[int(idx)]) >= 0 else "below"
            impact = "raised" if eff >= 0 else "lowered"
            drivers.append(
                {
                    "key": col,
                    "name": fname,
                    "value": val,
                    "unit": unit,
                    "effect": round(eff, 3),
                }
            )
            driver_phrases.append(
                f"{fname} ({_format_val(val)} {unit}, {z_dir} training mean) {impact} risk ({eff:+.3f} logit)"
            )

        marked_info = sym["tier_rates"]["marked"]
        explanation = (
            f"{sym['description']} For this recording's UPDRS tier ({tier_label}), "
            f"clinical prevalence in NeuroVoz dev was {pct_cohort}% "
            f"({tier_info['n_pos']}/{tier_info['n_total']}); in marked UPDRS (>24) it was "
            f"{round(100.0 * float(marked_info['prevalence']))}% "
            f"({marked_info['n_pos']}/{marked_info['n_total']}). "
            f"Primary acoustic drivers: {'; '.join(driver_phrases)}."
        )
        symptom_items.append(
            {
                "key": sym["key"],
                "name": sym["name"],
                "domain": sym["domain"],
                "status": status,
                "probability": round(prob, 4),
                "tier_prevalence": float(tier_info["prevalence"]),
                "tier_counts": f"{tier_info['n_pos']}/{tier_info['n_total']}",
                "dev_cv_auroc": float(sym["dev_cv_auroc"]),
                "dev_n_pos": int(sym["dev_n_pos"]),
                "dev_n_total": int(sym["dev_n_total"]),
                "drivers": drivers,
                "explanation": explanation,
            }
        )

    symptom_items.sort(key=lambda item: -item["probability"])

    return {
        "model_version": bundle["model_version"],
        "scale_max": UPDRS_SCALE_MAX,
        "motor_updrs": motor_updrs,
        "raw_updrs": round(raw_updrs, 3),
        "severity_tier": tier_key,
        "severity_label": tier_label,
        "interval": {
            "lower": lower,
            "upper": upper,
            "coverage": 0.9,
        },
        "top_features": top_features,
        "symptoms": symptom_items,
        "limitation_note": bundle["limitation_note"],
        "cv_metrics": u_mod["cv_metrics"],
    }


if __name__ == "__main__":
    _evaluate_and_export()
