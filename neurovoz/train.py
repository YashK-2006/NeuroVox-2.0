"""Phase 4: Nested 5x3 speaker-grouped CV training, calibration, late fusion, and explainability."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from scipy.special import logit
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from neurovoz.constants import (
    BOOTSTRAP_DRAWS,
    CACHE_DIR,
    FIGURES_DIR,
    LATEX_DIR,
    RESULTS_DIR,
    SEED,
    TABLES_DIR,
)
from neurovoz.features import SPEECH_BRANCH_A_FEATURES, VOWEL_BRANCH_A_FEATURES
from neurovoz.metrics import (
    select_spec_threshold,
    select_youden_threshold,
    speaker_bootstrap_summary,
)
from neurovoz.plotting import PALETTE, configure_style, save_figure
from neurovoz.splits import inner_cv_folds, load_split_manifest

TASK_ORDER: tuple[str, ...] = (
    "vowel_a",
    "vowel_e",
    "vowel_i",
    "vowel_o",
    "vowel_u",
    "ddk",
    "listen_repeat",
    "monologue",
)

CORE_FUSION_TASKS: tuple[str, ...] = (
    "vowel_a",
    "vowel_e",
    "vowel_i",
    "vowel_o",
    "ddk",
    "listen_repeat",
)


def feature_cols_for_task(task_family: str) -> list[str]:
    if task_family.startswith("vowel_"):
        return list(VOWEL_BRANCH_A_FEATURES)
    return list(SPEECH_BRANCH_A_FEATURES)


def speaker_balanced_weights(df: pd.DataFrame) -> np.ndarray:
    """Assign each speaker equal total weight within each class."""
    spk_counts = df.groupby("speaker_id")["speaker_id"].transform("count").to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=int)
    n_hc_spk = max(1, df.loc[df["y"] == 0, "speaker_id"].nunique())
    n_pd_spk = max(1, df.loc[df["y"] == 1, "speaker_id"].nunique())
    class_scale = np.where(y == 1, 0.5 * (n_hc_spk + n_pd_spk) / n_pd_spk, 0.5 * (n_hc_spk + n_pd_spk) / n_hc_spk)
    return class_scale / spk_counts


def model_grid(model_name: str) -> list[dict[str, Any]]:
    if model_name == "logreg_l2":
        return [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
    if model_name == "svm_linear":
        return [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
    if model_name == "svm_rbf":
        return [{"C": c, "gamma": "scale"} for c in (0.1, 1.0, 10.0)]
    if model_name == "rf":
        return [
            {"max_depth": d, "min_samples_leaf": m}
            for d in (4, 8, None)
            for m in (2, 5)
        ]
    if model_name == "lgbm":
        return [
            {"learning_rate": lr, "num_leaves": nl}
            for lr in (0.03, 0.08)
            for nl in (7, 15)
        ]
    raise ValueError(f"Unknown model: {model_name}")


def build_estimator(model_name: str, params: dict[str, Any]) -> Any:
    if model_name == "logreg_l2":
        return LogisticRegression(
            C=params["C"],
            class_weight=None,
            max_iter=3000,
            random_state=SEED,
        )
    if model_name == "svm_linear":
        return SVC(
            kernel="linear",
            C=params["C"],
            probability=False,
            random_state=SEED,
        )
    if model_name == "svm_rbf":
        return SVC(
            kernel="rbf",
            C=params["C"],
            gamma=params["gamma"],
            probability=False,
            random_state=SEED,
        )
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=SEED,
            n_jobs=1,
        )
    if model_name == "lgbm":
        return LGBMClassifier(
            n_estimators=200,
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            subsample_for_bin=20000,
            min_child_samples=5,
            random_state=SEED,
            n_jobs=1,
            verbose=-1,
        )
    raise ValueError(f"Unknown model: {model_name}")


def raw_score(estimator: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(x), dtype=float)
    prob = np.clip(estimator.predict_proba(x)[:, 1], 1e-6, 1.0 - 1e-6)
    return np.asarray(logit(prob), dtype=float)


def fit_calibrated_model(
    tr_df: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
    *,
    inner_seed: int,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Tune hyperparameters and Platt calibrator strictly inside tr_df."""
    inner_splits = inner_cv_folds(tr_df, n_splits=5, seed=inner_seed)
    grid = model_grid(model_name)
    y_tr_all = tr_df["y"].to_numpy(dtype=int)
    w_tr_all = speaker_balanced_weights(tr_df)

    # Pre-scale inner folds once per outer fold for deterministic speed
    scaled_inner: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for in_tr, in_va in inner_splits:
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        x_itr = sc.fit_transform(imp.fit_transform(tr_df.iloc[in_tr][feature_cols]))
        x_iva = sc.transform(imp.transform(tr_df.iloc[in_va][feature_cols]))
        scaled_inner.append((in_tr, in_va, x_itr, x_iva))

    best_score = -np.inf
    best_params: dict[str, Any] = grid[0]
    best_oof_raw = np.zeros(len(tr_df), dtype=float)
    config_logs: list[dict[str, Any]] = []

    for params in grid:
        oof_raw = np.full(len(tr_df), np.nan, dtype=float)
        for in_tr, in_va, x_itr, x_iva in scaled_inner:
            if len(np.unique(y_tr_all[in_tr])) < 2:
                continue
            est = build_estimator(model_name, params)
            est.fit(x_itr, y_tr_all[in_tr], sample_weight=w_tr_all[in_tr])
            oof_raw[in_va] = raw_score(est, x_iva)

        valid = np.isfinite(oof_raw)
        inner_df = pd.DataFrame(
            {
                "speaker_id": tr_df["speaker_id"].to_numpy()[valid],
                "y": y_tr_all[valid],
                "raw": oof_raw[valid],
            }
        )
        spk_inner = inner_df.groupby(["speaker_id", "y"], as_index=False)["raw"].mean()
        auroc = float(roc_auc_score(spk_inner["y"], spk_inner["raw"])) if spk_inner["y"].nunique() == 2 else 0.5
        config_logs.append({"params": params, "inner_speaker_auroc": auroc})
        if auroc > best_score + 1e-12:
            best_score = auroc
            best_params = params
            best_oof_raw = oof_raw

    # Platt calibration on inner OOF raw scores
    valid = np.isfinite(best_oof_raw)
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, random_state=SEED)
    platt.fit(best_oof_raw[valid].reshape(-1, 1), y_tr_all[valid], sample_weight=w_tr_all[valid])

    # Refit preprocessing and best base model on full outer training fold
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_full = scaler.fit_transform(imputer.fit_transform(tr_df[feature_cols]))
    final_est = build_estimator(model_name, best_params)
    final_est.fit(x_full, y_tr_all, sample_weight=w_tr_all)

    artifact = {
        "model_name": model_name,
        "feature_cols": list(feature_cols),
        "best_params": best_params,
        "imputer": imputer,
        "scaler": scaler,
        "estimator": final_est,
        "platt": platt,
    }
    return artifact, {"best_params": best_params, "inner_auroc": best_score}, config_logs


def predict_with_artifact(artifact: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    x = artifact["scaler"].transform(artifact["imputer"].transform(df[artifact["feature_cols"]]))
    raw = raw_score(artifact["estimator"], x)
    return np.asarray(artifact["platt"].predict_proba(raw.reshape(-1, 1))[:, 1], dtype=float)


def run_nested_cv_for_task(
    task_df: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
    split_manifest: dict[str, Any],
    *,
    collect_explain: bool = False,
) -> dict[str, Any]:
    """Run 5x3 nested speaker-grouped CV for one task and model."""
    dev_repeats: dict[str, dict[str, int]] = split_manifest["dev_repeats"]
    rec_preds: list[pd.DataFrame] = []
    fold_configs: list[dict[str, Any]] = []
    explain_rows: list[np.ndarray] = []

    for rep_idx, (rep_name, fold_map) in enumerate(sorted(dev_repeats.items())):
        folds = task_df["speaker_id"].map(fold_map).to_numpy()
        for fold in range(split_manifest["outer_splits"]):
            tr_df = task_df[folds != fold].reset_index(drop=True)
            va_df = task_df[folds == fold].reset_index(drop=True)
            if tr_df["y"].nunique() < 2 or va_df["y"].nunique() < 2:
                continue
            valid_cols = [c for c in feature_cols if tr_df[c].notna().any()]
            art, chosen, cfg_logs = fit_calibrated_model(
                tr_df,
                valid_cols,
                model_name,
                inner_seed=SEED + 100 + rep_idx * 10 + fold,
            )
            probs = predict_with_artifact(art, va_df)
            rec_preds.append(
                pd.DataFrame(
                    {
                        "repeat": rep_name,
                        "fold": fold,
                        "rel_path": va_df["rel_path"].to_numpy(),
                        "speaker_id": va_df["speaker_id"].to_numpy(),
                        "y": va_df["y"].to_numpy(),
                        "prob": probs,
                    }
                )
            )
            fold_configs.append(
                {"repeat": rep_name, "fold": fold, **chosen, "n_configs": len(cfg_logs)}
            )
            if collect_explain and len(valid_cols) == len(feature_cols):
                if model_name == "logreg_l2":
                    explain_rows.append(np.asarray(art["estimator"].coef_[0], dtype=float))
                elif model_name == "lgbm":
                    x_va = art["scaler"].transform(art["imputer"].transform(va_df[valid_cols]))
                    contrib = np.asarray(art["estimator"].predict(x_va, pred_contrib=True), dtype=float)
                    explain_rows.append(np.mean(np.abs(contrib[:, :-1]), axis=0))

    oof_rec_all = pd.concat(rec_preds, ignore_index=True)
    # Repeat-level speaker aggregation -> pooled speaker OOF across 3 repeats
    spk_per_rep = (
        oof_rec_all.groupby(["repeat", "speaker_id", "y"], as_index=False)["prob"].mean()
    )
    spk_pooled = (
        spk_per_rep.groupby(["speaker_id", "y"], as_index=False)["prob"].mean()
    )
    rec_pooled = (
        oof_rec_all.groupby(["rel_path", "speaker_id", "y"], as_index=False)["prob"].mean()
    )

    t_youden = select_youden_threshold(spk_pooled["y"].to_numpy(), spk_pooled["prob"].to_numpy())
    t_spec90 = select_spec_threshold(
        spk_pooled["y"].to_numpy(), spk_pooled["prob"].to_numpy(), min_specificity=0.90
    )

    spk_metrics = speaker_bootstrap_summary(
        spk_pooled, prob_col="prob", threshold=t_youden, draws=BOOTSTRAP_DRAWS, seed=SEED
    )
    spk_spec90 = speaker_bootstrap_summary(
        spk_pooled, prob_col="prob", threshold=t_spec90, draws=BOOTSTRAP_DRAWS, seed=SEED
    )
    rec_metrics = speaker_bootstrap_summary(
        rec_pooled, prob_col="prob", threshold=t_youden, draws=BOOTSTRAP_DRAWS, seed=SEED
    )

    # Repeat-to-repeat spread (mean & SD of speaker AUROC across the 3 repeats)
    rep_aurocs = [
        float(roc_auc_score(g["y"], g["prob"]))
        for _, g in spk_per_rep.groupby("repeat")
        if g["y"].nunique() == 2
    ]

    return {
        "spk_per_rep": spk_per_rep,
        "spk_pooled": spk_pooled,
        "rec_pooled": rec_pooled,
        "threshold_youden": float(t_youden),
        "threshold_spec90": float(t_spec90),
        "speaker_metrics": spk_metrics,
        "speaker_metrics_spec90": spk_spec90,
        "recording_metrics": rec_metrics,
        "repeat_auroc_mean": float(np.mean(rep_aurocs)),
        "repeat_auroc_sd": float(np.std(rep_aurocs)),
        "fold_configs": fold_configs,
        "n_configs_evaluated": sum(c["n_configs"] for c in fold_configs),
        "explain_matrix": np.vstack(explain_rows) if explain_rows else None,
    }


def _flatten_metric_row(
    task: str, branch: str, model: str, res: dict[str, Any]
) -> dict[str, Any]:
    sm = res["speaker_metrics"]
    rm = res["recording_metrics"]
    s90 = res["speaker_metrics_spec90"]
    return {
        "task": task,
        "branch": branch,
        "model": model,
        "n_speakers": len(res["spk_pooled"]),
        "n_recordings": len(res["rec_pooled"]),
        "threshold_youden": res["threshold_youden"],
        "threshold_spec90": res["threshold_spec90"],
        "spk_auroc": sm["auroc"]["value"],
        "spk_auroc_lo": sm["auroc"]["ci_low"],
        "spk_auroc_hi": sm["auroc"]["ci_high"],
        "spk_bacc": sm["balanced_accuracy"]["value"],
        "spk_bacc_lo": sm["balanced_accuracy"]["ci_low"],
        "spk_bacc_hi": sm["balanced_accuracy"]["ci_high"],
        "spk_sens": sm["sensitivity"]["value"],
        "spk_sens_lo": sm["sensitivity"]["ci_low"],
        "spk_sens_hi": sm["sensitivity"]["ci_high"],
        "spk_spec": sm["specificity"]["value"],
        "spk_spec_lo": sm["specificity"]["ci_low"],
        "spk_spec_hi": sm["specificity"]["ci_high"],
        "spk_auprc": sm["auprc"]["value"],
        "spk_auprc_lo": sm["auprc"]["ci_low"],
        "spk_auprc_hi": sm["auprc"]["ci_high"],
        "spk_mcc": sm["mcc"]["value"],
        "spk_brier": sm["brier"]["value"],
        "spk_ece": sm["ece"]["value"],
        "spk_sens_at_spec90": s90["sensitivity"]["value"],
        "spk_spec_at_spec90": s90["specificity"]["value"],
        "rec_auroc": rm["auroc"]["value"],
        "rec_bacc": rm["balanced_accuracy"]["value"],
        "repeat_auroc_mean": res["repeat_auroc_mean"],
        "repeat_auroc_sd": res["repeat_auroc_sd"],
        "n_configs_evaluated": res["n_configs_evaluated"],
    }


def _subgroup_and_confound_checks(
    primary_spk: pd.DataFrame,
    threshold: float,
    dev_df: pd.DataFrame,
    manifest: pd.DataFrame,
    split_manifest: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per-sex, per-age-band metrics and inside-fold residualized /a/ CV."""
    spk_meta = (
        manifest[manifest["verified_cohort"]]
        [["speaker_id", "age", "sex_label"]]
        .drop_duplicates("speaker_id")
    )
    merged = primary_spk.merge(spk_meta, on="speaker_id", how="left")
    merged["age_band"] = np.where(
        merged["age"].isna(),
        "unknown",
        np.where(merged["age"] >= 68.0, "ge_68", "lt_68"),
    )

    sub_rows = []
    for col, vals in [("sex_label", ["F", "M"]), ("age_band", ["lt_68", "ge_68"])]:
        for v in vals:
            sub = merged[merged[col] == v]
            if len(sub) < 4 or sub["y"].nunique() < 2:
                continue
            sm = speaker_bootstrap_summary(
                sub, prob_col="prob", threshold=threshold, draws=BOOTSTRAP_DRAWS, seed=SEED
            )
            sub_rows.append(
                {
                    "subgroup_type": col,
                    "subgroup": v,
                    "n_speakers": len(sub),
                    "n_hc": int((sub["y"] == 0).sum()),
                    "n_pd": int((sub["y"] == 1).sum()),
                    "auroc": sm["auroc"]["value"],
                    "auroc_lo": sm["auroc"]["ci_low"],
                    "auroc_hi": sm["auroc"]["ci_high"],
                    "balanced_accuracy": sm["balanced_accuracy"]["value"],
                    "bacc_lo": sm["balanced_accuracy"]["ci_low"],
                    "bacc_hi": sm["balanced_accuracy"]["ci_high"],
                    "sensitivity": sm["sensitivity"]["value"],
                    "specificity": sm["specificity"]["value"],
                }
            )

    # Inside-fold age-matched [55..80] sensitivity check
    matched = merged[(merged["age"] >= 55.0) & (merged["age"] <= 80.0)]
    if len(matched) >= 10 and matched["y"].nunique() == 2:
        sm_m = speaker_bootstrap_summary(
            matched, prob_col="prob", threshold=threshold, draws=BOOTSTRAP_DRAWS, seed=SEED
        )
        sub_rows.append(
            {
                "subgroup_type": "age_matched_55_80",
                "subgroup": "55_to_80",
                "n_speakers": len(matched),
                "n_hc": int((matched["y"] == 0).sum()),
                "n_pd": int((matched["y"] == 1).sum()),
                "auroc": sm_m["auroc"]["value"],
                "auroc_lo": sm_m["auroc"]["ci_low"],
                "auroc_hi": sm_m["auroc"]["ci_high"],
                "balanced_accuracy": sm_m["balanced_accuracy"]["value"],
                "bacc_lo": sm_m["balanced_accuracy"]["ci_low"],
                "bacc_hi": sm_m["balanced_accuracy"]["ci_high"],
                "sensitivity": sm_m["sensitivity"]["value"],
                "specificity": sm_m["specificity"]["value"],
            }
        )

    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(TABLES_DIR / "train_subgroups.csv", index=False)

    # Correlation of predicted probability with Age (all dev and within HC / PD)
    va = merged[["age", "y", "prob"]].dropna()
    r_all, p_all = stats.spearmanr(va["age"], va["prob"])
    r_hc, p_hc = stats.spearmanr(va.loc[va["y"] == 0, "age"], va.loc[va["y"] == 0, "prob"])
    r_pd, p_pd = stats.spearmanr(va.loc[va["y"] == 1, "age"], va.loc[va["y"] == 1, "prob"])

    # Inside-fold residualized acoustic features -> LogReg on /a/
    va_rec = dev_df[dev_df["extract_ok"] & (dev_df["task_family"] == "vowel_a")].merge(
        spk_meta, on="speaker_id", how="left"
    )
    va_rec["is_male"] = np.where(
        va_rec["sex_label"] == "M", 1.0, np.where(va_rec["sex_label"] == "F", 0.0, np.nan)
    )
    feat_cols = list(VOWEL_BRANCH_A_FEATURES)
    dev_repeats = split_manifest["dev_repeats"]
    res_oof = []
    for rep_name, fold_map in sorted(dev_repeats.items()):
        folds = va_rec["speaker_id"].map(fold_map).to_numpy()
        for fold in range(split_manifest["outer_splits"]):
            tr_df = va_rec[folds != fold].copy().reset_index(drop=True)
            va_df = va_rec[folds == fold].copy().reset_index(drop=True)
            age_med = float(tr_df["age"].median())
            male_mode = float(tr_df["is_male"].mode().iloc[0])
            x_tr_d = np.column_stack(
                [
                    np.ones(len(tr_df)),
                    tr_df["age"].fillna(age_med).to_numpy(dtype=float),
                    tr_df["is_male"].fillna(male_mode).to_numpy(dtype=float),
                ]
            )
            x_va_d = np.column_stack(
                [
                    np.ones(len(va_df)),
                    va_df["age"].fillna(age_med).to_numpy(dtype=float),
                    va_df["is_male"].fillna(male_mode).to_numpy(dtype=float),
                ]
            )
            imp = SimpleImputer(strategy="median")
            f_tr = imp.fit_transform(tr_df[feat_cols])
            f_va = imp.transform(va_df[feat_cols])
            coef, *_ = np.linalg.lstsq(x_tr_d, f_tr, rcond=None)
            tr_res = pd.DataFrame(f_tr - x_tr_d @ coef, columns=feat_cols)
            va_res = pd.DataFrame(f_va - x_va_d @ coef, columns=feat_cols)
            for meta_c in ("speaker_id", "y", "rel_path"):
                tr_res[meta_c] = tr_df[meta_c].to_numpy()
                va_res[meta_c] = va_df[meta_c].to_numpy()
            art, _, _ = fit_calibrated_model(tr_res, feat_cols, "logreg_l2", inner_seed=SEED + fold)
            probs = predict_with_artifact(art, va_res)
            res_oof.append(
                pd.DataFrame(
                    {
                        "repeat": rep_name,
                        "speaker_id": va_df["speaker_id"].to_numpy(),
                        "y": va_df["y"].to_numpy(),
                        "prob": probs,
                    }
                )
            )
    res_spk = (
        pd.concat(res_oof, ignore_index=True)
        .groupby(["repeat", "speaker_id", "y"], as_index=False)["prob"]
        .mean()
        .groupby(["speaker_id", "y"], as_index=False)["prob"]
        .mean()
    )
    t_res = select_youden_threshold(res_spk["y"].to_numpy(), res_spk["prob"].to_numpy())
    res_sum = speaker_bootstrap_summary(
        res_spk, prob_col="prob", threshold=t_res, draws=BOOTSTRAP_DRAWS, seed=SEED
    )

    confound_info = {
        "prob_vs_age_spearman_all": float(r_all),
        "prob_vs_age_p_all": float(p_all),
        "prob_vs_age_spearman_hc": float(r_hc),
        "prob_vs_age_p_hc": float(p_hc),
        "prob_vs_age_spearman_pd": float(r_pd),
        "prob_vs_age_p_pd": float(p_pd),
        "age_sex_residualized_vowel_a_auroc": res_sum["auroc"],
        "age_sex_residualized_vowel_a_bacc": res_sum["balanced_accuracy"],
    }
    return sub_df, confound_info


def _make_training_figures(
    results_map: dict[tuple[str, str], dict[str, Any]],
    best_per_task: dict[str, tuple[str, dict[str, Any]]],
    fusion_res: dict[str, Any],
    sub_df: pd.DataFrame,
    primary_spk: pd.DataFrame,
    manifest: pd.DataFrame,
) -> None:
    # Figure 12: ROC, PR, Calibration, Confusion Matrix
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.2))
    curves = [
        ("Primary /a/ (" + best_per_task["vowel_a"][0] + ")", best_per_task["vowel_a"][1]["spk_pooled"], PALETTE["HC"]),
        ("DDK (" + best_per_task["ddk"][0] + ")", best_per_task["ddk"][1]["spk_pooled"], "#805AD5"),
        ("Listen & Repeat (" + best_per_task["listen_repeat"][0] + ")", best_per_task["listen_repeat"][1]["spk_pooled"], PALETTE["accent"]),
        ("Late Fusion (6 tasks)", fusion_res["spk_pooled"], PALETTE["PD"]),
    ]
    for label, df, color in curves:
        yv = df["y"].to_numpy()
        pv = df["prob"].to_numpy()
        fpr, tpr, _ = roc_curve(yv, pv)
        auc = roc_auc_score(yv, pv)
        axes[0, 0].plot(fpr, tpr, color=color, linewidth=1.8, label=f"{label}: {auc:.3f}")

        prec, rec, _ = precision_recall_curve(yv, pv)
        ap = average_precision_score(yv, pv)
        axes[0, 1].plot(rec, prec, color=color, linewidth=1.8, label=f"{label}: {ap:.3f}")

        pt, pp = calibration_curve(yv, pv, n_bins=6, strategy="quantile")
        axes[1, 0].plot(pp, pt, marker="o", color=color, linewidth=1.5, label=label.split("(")[0].strip())

    axes[0, 0].plot([0, 1], [0, 1], "k:", alpha=0.6)
    axes[0, 0].set_title("A. Speaker-Level ROC (Nested 5x3 CV)")
    axes[0, 0].set_xlabel("False Positive Rate")
    axes[0, 0].set_ylabel("True Positive Rate")
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="lower right")

    axes[0, 1].set_title("B. Speaker-Level Precision-Recall")
    axes[0, 1].set_xlabel("Recall (Sensitivity)")
    axes[0, 1].set_ylabel("Precision (PPV)")
    axes[0, 1].legend(frameon=False, fontsize=7.5, loc="lower left")

    axes[1, 0].plot([0, 1], [0, 1], "k:", alpha=0.6)
    axes[1, 0].set_title("C. Probability Calibration (Quantile Bins)")
    axes[1, 0].set_xlabel("Mean Predicted Probability")
    axes[1, 0].set_ylabel("Observed PD Fraction")
    axes[1, 0].legend(frameon=False, fontsize=7.5, loc="upper left")

    va_res = best_per_task["vowel_a"][1]
    cm = confusion_matrix(
        va_res["spk_pooled"]["y"],
        (va_res["spk_pooled"]["prob"] >= va_res["threshold_youden"]).astype(int),
        labels=[0, 1],
    )
    im = axes[1, 1].imshow(cm, cmap="Blues")
    axes[1, 1].set_xticks([0, 1])
    axes[1, 1].set_yticks([0, 1])
    axes[1, 1].set_xticklabels(["Pred HC", "Pred PD"])
    axes[1, 1].set_yticklabels(["True HC", "True PD"])
    axes[1, 1].set_title(f"D. Primary /a/ Confusion (t={va_res['threshold_youden']:.2f})")
    for i in range(2):
        for j in range(2):
            axes[1, 1].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig12_nested_cv_roc_pr_cal")

    # Figure 13: Explainability (LightGBM TreeSHAP & LogReg coefficients on /a/)
    lgbm_va = results_map[("vowel_a", "lgbm")]
    log_va = results_map[("vowel_a", "logreg_l2")]
    feat_cols = list(VOWEL_BRANCH_A_FEATURES)

    shap_mat = lgbm_va["explain_matrix"]
    coef_mat = log_va["explain_matrix"]
    shap_mean = np.mean(shap_mat, axis=0)
    shap_sd = np.std(shap_mat, axis=0)
    coef_mean = np.mean(coef_mat, axis=0)
    coef_sd = np.std(coef_mat, axis=0)

    exp_df = pd.DataFrame(
        {
            "feature": feat_cols,
            "lgbm_mean_abs_shap": shap_mean,
            "lgbm_sd_abs_shap": shap_sd,
            "logreg_mean_coef": coef_mean,
            "logreg_sd_coef": coef_sd,
        }
    ).sort_values("lgbm_mean_abs_shap", ascending=False)
    exp_df.to_csv(TABLES_DIR / "train_explainability_vowel_a.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    top_s = exp_df.head(15).iloc[::-1]
    yp = np.arange(len(top_s))
    axes[0].barh(yp, top_s["lgbm_mean_abs_shap"], xerr=top_s["lgbm_sd_abs_shap"], color=PALETTE["HC"], alpha=0.85, capsize=2)
    axes[0].set_yticks(yp)
    axes[0].set_yticklabels(top_s["feature"], fontsize=8)
    axes[0].set_xlabel("Mean |TreeSHAP| across 15 folds")
    axes[0].set_title("A. LightGBM /a/ Feature Importance")

    exp_coef = exp_df.assign(abs_c=exp_df["logreg_mean_coef"].abs()).sort_values("abs_c", ascending=False).head(15).iloc[::-1]
    colors_c = [PALETTE["PD"] if v > 0 else PALETTE["HC"] for v in exp_coef["logreg_mean_coef"]]
    axes[1].barh(yp, exp_coef["logreg_mean_coef"], xerr=exp_coef["logreg_sd_coef"], color=colors_c, alpha=0.85, capsize=2)
    axes[1].axvline(0.0, color="#2D3748", linewidth=1.0)
    axes[1].set_yticks(yp)
    axes[1].set_yticklabels(exp_coef["feature"], fontsize=8)
    axes[1].set_xlabel("Standardized Log-Odds Coefficient (±SD)")
    axes[1].set_title("B. L2 Logistic Regression /a/ Coefficients")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig13_explainability_shap")

    # Figure 14: Subgroups and Age scatter
    spk_meta = (
        manifest[manifest["verified_cohort"]][["speaker_id", "age"]]
        .drop_duplicates("speaker_id")
    )
    m_age = primary_spk.merge(spk_meta, on="speaker_id", how="left")
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    yp_s = np.arange(len(sub_df))
    axes[0].errorbar(
        sub_df["auroc"],
        yp_s,
        xerr=[sub_df["auroc"] - sub_df["auroc_lo"], sub_df["auroc_hi"] - sub_df["auroc"]],
        fmt="o",
        color=PALETTE["HC"],
        capsize=3,
    )
    axes[0].axvline(0.5, color="#718096", linestyle=":")
    axes[0].set_yticks(yp_s)
    axes[0].set_yticklabels([f"{r.subgroup_type}: {r.subgroup} (n={r.n_speakers})" for r in sub_df.itertuples()], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.3, 1.0)
    axes[0].set_xlabel("Speaker-level AUROC (95% CI)")
    axes[0].set_title("A. Subgroup Performance (/a/ Primary Model)")

    for grp, yval in [("HC", 0), ("PD", 1)]:
        sub_g = m_age[m_age["y"] == yval]
        axes[1].scatter(sub_g["age"], sub_g["prob"], color=PALETTE[grp], alpha=0.82, s=26, label=grp)
    axes[1].axhline(best_per_task["vowel_a"][1]["threshold_youden"], color="#2D3748", linestyle="--", label="Youden threshold")
    axes[1].set_xlabel("Age (years)")
    axes[1].set_ylabel("OOF Predicted PD Probability")
    axes[1].set_title("B. Predicted Probability vs Speaker Age")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig14_subgroups_and_confounds")


def run_training() -> dict[str, Any]:
    """Run all Phase 4 nested CV experiments on development speakers only."""
    configure_style()
    manifest = pd.read_parquet(CACHE_DIR / "manifest.parquet")
    dev_df = pd.read_parquet(CACHE_DIR / "development_features.parquet")
    split_manifest = load_split_manifest()
    if set(dev_df["partition"].unique()) != {"development"}:
        raise AssertionError("Phase 4 must use development partition only!")

    models = ("logreg_l2", "svm_linear", "svm_rbf", "rf", "lgbm")
    results_map: dict[tuple[str, str], dict[str, Any]] = {}
    table_rows: list[dict[str, Any]] = []
    best_per_task: dict[str, tuple[str, dict[str, Any]]] = {}

    for tf in TASK_ORDER:
        sub = dev_df[dev_df["extract_ok"] & (dev_df["task_family"] == tf)].copy()
        feat_cols = feature_cols_for_task(tf)
        best_auc = -np.inf
        best_pair: tuple[str, dict[str, Any]] | None = None
        for m in models:
            res = run_nested_cv_for_task(
                sub,
                feat_cols,
                m,
                split_manifest,
                collect_explain=(tf == "vowel_a" and m in ("logreg_l2", "lgbm")),
            )
            results_map[(tf, m)] = res
            table_rows.append(_flatten_metric_row(tf, "branch_a", m, res))
            auc = float(res["speaker_metrics"]["auroc"]["value"])
            if auc > best_auc:
                best_auc = auc
                best_pair = (m, res)
        assert best_pair is not None
        best_per_task[tf] = best_pair

    # Strict app-gate sensitivity on vowel_a (subset where accepts_ah passed)
    va_gate = dev_df[
        dev_df["extract_ok"] & (dev_df["task_family"] == "vowel_a") & dev_df["app_gate_passed"]
    ].copy()
    gate_res = run_nested_cv_for_task(
        va_gate, feature_cols_for_task("vowel_a"), best_per_task["vowel_a"][0], split_manifest
    )
    table_rows.append(_flatten_metric_row("vowel_a_app_gate_only", "branch_a", best_per_task["vowel_a"][0], gate_res))

    # Speaker-level late fusion across CORE_FUSION_TASKS (using per-repeat-fold OOF speaker probs)
    fusion_rep_frames = []
    for tf in CORE_FUSION_TASKS:
        _, res = best_per_task[tf]
        f = res["spk_per_rep"].rename(columns={"prob": f"prob_{tf}"})
        fusion_rep_frames.append(f)

    merged_rep = fusion_rep_frames[0]
    for f in fusion_rep_frames[1:]:
        merged_rep = merged_rep.merge(f, on=["repeat", "speaker_id", "y"], how="outer")
    prob_cols = [f"prob_{tf}" for tf in CORE_FUSION_TASKS]
    merged_rep["prob"] = merged_rep[prob_cols].mean(axis=1)
    fusion_spk = merged_rep.groupby(["speaker_id", "y"], as_index=False)["prob"].mean()
    t_fus = select_youden_threshold(fusion_spk["y"].to_numpy(), fusion_spk["prob"].to_numpy())
    t_fus90 = select_spec_threshold(
        fusion_spk["y"].to_numpy(), fusion_spk["prob"].to_numpy(), min_specificity=0.90
    )
    fusion_res: dict[str, Any] = {
        "spk_pooled": fusion_spk,
        "rec_pooled": fusion_spk.assign(rel_path=fusion_spk["speaker_id"]),
        "threshold_youden": float(t_fus),
        "threshold_spec90": float(t_fus90),
        "speaker_metrics": speaker_bootstrap_summary(
            fusion_spk, prob_col="prob", threshold=t_fus, draws=BOOTSTRAP_DRAWS, seed=SEED
        ),
        "speaker_metrics_spec90": speaker_bootstrap_summary(
            fusion_spk, prob_col="prob", threshold=t_fus90, draws=BOOTSTRAP_DRAWS, seed=SEED
        ),
        "recording_metrics": speaker_bootstrap_summary(
            fusion_spk, prob_col="prob", threshold=t_fus, draws=BOOTSTRAP_DRAWS, seed=SEED
        ),
        "repeat_auroc_mean": float(
            np.mean([roc_auc_score(g["y"], g["prob"]) for _, g in merged_rep.groupby("repeat")])
        ),
        "repeat_auroc_sd": float(
            np.std([roc_auc_score(g["y"], g["prob"]) for _, g in merged_rep.groupby("repeat")])
        ),
        "n_configs_evaluated": 0,
    }
    table_rows.append(_flatten_metric_row("late_fusion_6tasks", "branch_a_fusion", "mean_best_per_task", fusion_res))

    # Branch B (frozen WavLM-base + L2 LogReg on vowel_a, ddk, listen_repeat)
    wavlm_path = CACHE_DIR / "dev_wavlm.parquet"
    if wavlm_path.exists():
        wdf = pd.read_parquet(wavlm_path)
        wcols = [c for c in wdf.columns if c.startswith("wavlm_")]
        for tf in ("vowel_a", "ddk", "listen_repeat"):
            sub_w = wdf[wdf["task_family"] == tf].copy()
            if len(sub_w):
                wres = run_nested_cv_for_task(sub_w, wcols, "logreg_l2", split_manifest)
                table_rows.append(_flatten_metric_row(tf, "branch_b_wavlm", "logreg_l2", wres))

    all_df = pd.DataFrame(table_rows)
    all_df.to_csv(TABLES_DIR / "train_nested_cv_results.csv", index=False)

    # Best-per-task summary table & LaTeX table
    best_rows = [
        _flatten_metric_row(tf, "branch_a", m, res) for tf, (m, res) in best_per_task.items()
    ] + [_flatten_metric_row("late_fusion_6tasks", "branch_a_fusion", "mean_best_per_task", fusion_res)]
    best_df = pd.DataFrame(best_rows)
    best_df.to_csv(TABLES_DIR / "train_best_per_task.csv", index=False)

    primary_model_name, primary_res = best_per_task["vowel_a"]
    sub_df, confound_info = _subgroup_and_confound_checks(
        primary_res["spk_pooled"],
        primary_res["threshold_youden"],
        dev_df,
        manifest,
        split_manifest,
    )
    _make_training_figures(
        results_map,
        best_per_task,
        fusion_res,
        sub_df,
        primary_res["spk_pooled"],
        manifest,
    )

    # Save LaTeX table for IEEE two-column paper
    LATEX_DIR.mkdir(parents=True, exist_ok=True)
    latex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Speaker-level Nested 5$\\times$3 CV Performance (Development, $n=86$).}",
        "\\label{tab:neurovoz_cv}",
        "\\begin{tabular}{llcccc}",
        "\\hline",
        "Task & Model & AUROC [95\\% CI] & Bal. Acc. & Sens. & Spec. \\\\",
        "\\hline",
    ]
    for r in best_df.itertuples():
        t_clean = r.task.replace("_", "\\_")
        m_clean = r.model.replace("_", "\\_")
        latex_lines.append(
            f"{t_clean} & {m_clean} & {r.spk_auroc:.3f} [{r.spk_auroc_lo:.2f}, {r.spk_auroc_hi:.2f}] "
            f"& {r.spk_bacc:.3f} & {r.spk_sens:.3f} & {r.spk_spec:.3f} \\\\"
        )
    latex_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    (LATEX_DIR / "table_nested_cv.tex").write_text("\n".join(latex_lines) + "\n")

    # Save OOF predictions for Phase 5 & Phase 6 comparison
    primary_res["spk_pooled"].to_csv(CACHE_DIR / "dev_primary_vowel_a_oof.csv", index=False)

    summary = {
        "primary_task": "vowel_a",
        "primary_best_model": primary_model_name,
        "primary_threshold_youden": primary_res["threshold_youden"],
        "primary_threshold_spec90": primary_res["threshold_spec90"],
        "primary_speaker_metrics": primary_res["speaker_metrics"],
        "primary_recording_metrics": primary_res["recording_metrics"],
        "vowel_a_app_gate_coverage": {
            "passed_recordings": len(va_gate),
            "total_extract_ok_recordings": int(
                (dev_df["extract_ok"] & (dev_df["task_family"] == "vowel_a")).sum()
            ),
            "passed_speakers": int(va_gate["speaker_id"].nunique()),
        },
        "late_fusion_6tasks": {
            "threshold_youden": fusion_res["threshold_youden"],
            "speaker_metrics": fusion_res["speaker_metrics"],
        },
        "best_model_per_task": {
            tf: {
                "model": m,
                "threshold_youden": r["threshold_youden"],
                "speaker_metrics": r["speaker_metrics"],
            }
            for tf, (m, r) in best_per_task.items()
        },
        "confound_checks": confound_info,
        "total_inner_configs_evaluated": int(all_df["n_configs_evaluated"].sum()),
    }
    (RESULTS_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_training(), indent=2))
