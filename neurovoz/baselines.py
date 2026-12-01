"""Phase 3: Baseline models (majority, Age+Sex, single-feature, and 500-permutation null)."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neurovoz.constants import (
    BOOTSTRAP_DRAWS,
    CACHE_DIR,
    FIGURES_DIR,
    PERMUTATION_DRAWS,
    RESULTS_DIR,
    SEED,
    TABLES_DIR,
)
from neurovoz.features import VOWEL_BRANCH_A_FEATURES
from neurovoz.metrics import select_youden_threshold, speaker_bootstrap_summary
from neurovoz.plotting import PALETTE, configure_style, save_figure
from neurovoz.splits import load_split_manifest


def _eval_speaker_model_cv(
    spk_df: pd.DataFrame,
    cols: list[str],
    split_manifest: dict[str, Any],
    *,
    kind: str = "logreg",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    dev_repeats: dict[str, dict[str, int]] = split_manifest["dev_repeats"]
    oof_rows: list[pd.DataFrame] = []
    for rep_name, fold_map in sorted(dev_repeats.items()):
        folds = spk_df["speaker_id"].map(fold_map).to_numpy()
        for fold in range(split_manifest["outer_splits"]):
            tr = folds != fold
            va = folds == fold
            if spk_df.loc[tr, "y"].nunique() < 2 or spk_df.loc[va, "y"].nunique() < 2:
                continue
            if kind == "majority":
                est: Any = DummyClassifier(strategy="most_frequent")
                x_tr = np.zeros((int(tr.sum()), 1))
                x_va = np.zeros((int(va.sum()), 1))
                est.fit(x_tr, spk_df.loc[tr, "y"])
                probs = est.predict_proba(x_va)[:, 1]
            elif kind == "lgbm":
                est = make_pipeline(
                    SimpleImputer(strategy="median"),
                    LGBMClassifier(
                        class_weight="balanced",
                        n_estimators=100,
                        learning_rate=0.05,
                        num_leaves=7,
                        random_state=SEED,
                        verbose=-1,
                    ),
                )
                est.fit(spk_df.loc[tr, cols], spk_df.loc[tr, "y"])
                probs = est.predict_proba(spk_df.loc[va, cols])[:, 1]
            else:
                est = make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                    LogisticRegression(
                        C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED
                    ),
                )
                est.fit(spk_df.loc[tr, cols], spk_df.loc[tr, "y"])
                probs = est.predict_proba(spk_df.loc[va, cols])[:, 1]
            oof_rows.append(
                pd.DataFrame(
                    {
                        "repeat": rep_name,
                        "speaker_id": spk_df.loc[va, "speaker_id"].to_numpy(),
                        "y": spk_df.loc[va, "y"].to_numpy(),
                        "prob": probs,
                    }
                )
            )
    pooled = (
        pd.concat(oof_rows, ignore_index=True)
        .groupby(["speaker_id", "y"], as_index=False)["prob"]
        .mean()
    )
    thresh = 0.5 if kind == "majority" else select_youden_threshold(pooled["y"].to_numpy(), pooled["prob"].to_numpy())
    summary = speaker_bootstrap_summary(
        pooled, prob_col="prob", threshold=thresh, draws=BOOTSTRAP_DRAWS, seed=SEED
    )
    summary["threshold"] = thresh
    return pooled, summary


def run_permutation_null(
    spk_vowel_a: pd.DataFrame,
    split_manifest: dict[str, Any],
    *,
    n_perm: int = PERMUTATION_DRAWS,
) -> tuple[float, float, pd.DataFrame]:
    """Run speaker-level label permutation null on /a/ LogisticRegression 5x3 CV."""
    feat_cols = [c for c in VOWEL_BRANCH_A_FEATURES if c in spk_vowel_a.columns]
    _, real_sum = _eval_speaker_model_cv(spk_vowel_a, feat_cols, split_manifest, kind="logreg")
    real_auroc = float(real_sum["auroc"]["value"])
    real_bacc = float(real_sum["balanced_accuracy"]["value"])

    # Precompute fold masks for fast permutation execution
    dev_repeats = split_manifest["dev_repeats"]
    fold_specs: list[tuple[np.ndarray, np.ndarray]] = []
    for _, fold_map in sorted(dev_repeats.items()):
        folds = spk_vowel_a["speaker_id"].map(fold_map).to_numpy()
        for fold in range(split_manifest["outer_splits"]):
            fold_specs.append((folds != fold, folds == fold))

    x_raw = SimpleImputer(strategy="median").fit_transform(spk_vowel_a[feat_cols])
    x_scaled_folds = []
    for tr, va in fold_specs:
        sc = StandardScaler().fit(x_raw[tr])
        x_scaled_folds.append((tr, va, sc.transform(x_raw[tr]), sc.transform(x_raw[va])))

    y_orig = spk_vowel_a["y"].to_numpy(dtype=int)
    rng = np.random.default_rng(SEED)
    perm_rows = []
    for p_idx in range(n_perm):
        y_perm = rng.permutation(y_orig)
        oof_sum = np.zeros(len(y_perm), dtype=float)
        oof_cnt = np.zeros(len(y_perm), dtype=float)
        for tr, va, x_tr, x_va in x_scaled_folds:
            if len(np.unique(y_perm[tr])) < 2:
                continue
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
            clf.fit(x_tr, y_perm[tr])
            oof_sum[va] += clf.predict_proba(x_va)[:, 1]
            oof_cnt[va] += 1.0
        probs = oof_sum / np.maximum(oof_cnt, 1.0)
        auroc = float(roc_auc_score(y_perm, probs))
        bacc = float(balanced_accuracy_score(y_perm, (probs >= 0.5).astype(int)))
        perm_rows.append({"perm_id": p_idx, "auroc": auroc, "balanced_accuracy": bacc})

    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(TABLES_DIR / "permutation_null.csv", index=False)
    return real_auroc, real_bacc, perm_df


def run_baselines() -> dict[str, Any]:
    """Evaluate all Phase 3 baseline models and permutation null on development speakers."""
    configure_style()
    manifest = pd.read_parquet(CACHE_DIR / "manifest.parquet")
    dev_df = pd.read_parquet(CACHE_DIR / "development_features.parquet")
    split_manifest = load_split_manifest()
    if set(dev_df["partition"].unique()) != {"development"}:
        raise AssertionError("Baselines must use development partition only!")

    spk_meta = (
        manifest[manifest["verified_cohort"]]
        [["speaker_id", "class_label", "y", "age", "sex_label"]]
        .drop_duplicates("speaker_id")
    )
    dev_spk_meta = spk_meta[spk_meta["speaker_id"].isin(dev_df["speaker_id"].unique())].copy()
    dev_spk_meta["is_male"] = np.where(
        dev_spk_meta["sex_label"] == "M",
        1.0,
        np.where(dev_spk_meta["sex_label"] == "F", 0.0, np.nan),
    )
    dev_spk_meta = dev_spk_meta.sort_values("speaker_id").reset_index(drop=True)

    va_sub = dev_df[dev_df["extract_ok"] & (dev_df["task_family"] == "vowel_a")]
    feat_cols = list(VOWEL_BRANCH_A_FEATURES)
    spk_va = (
        va_sub.groupby(["speaker_id", "y"], as_index=False)[feat_cols]
        .mean()
        .sort_values("speaker_id")
        .reset_index(drop=True)
    )
    spk_va_demo = spk_va.merge(dev_spk_meta[["speaker_id", "age", "is_male"]], on="speaker_id", how="left")

    specs = [
        ("majority_class", dev_spk_meta, ["age"], "majority"),
        ("age_plus_sex_logreg", dev_spk_meta, ["age", "is_male"], "logreg"),
        ("age_plus_sex_lgbm", dev_spk_meta, ["age", "is_male"], "lgbm"),
        ("single_jitter_local", spk_va, ["jitter_local_pct"], "logreg"),
        ("single_shimmer_local", spk_va, ["shimmer_local_pct"], "logreg"),
        ("single_hnr_db", spk_va, ["hnr_db"], "logreg"),
        ("vowel_a_logreg_default", spk_va, feat_cols, "logreg"),
        ("vowel_a_plus_demographics_check", spk_va_demo, feat_cols + ["age", "is_male"], "logreg"),
    ]

    summary_rows = []
    for name, frame, cols, kind in specs:
        _, res = _eval_speaker_model_cv(frame, cols, split_manifest, kind=kind)
        summary_rows.append(
            {
                "baseline": name,
                "n_speakers": len(frame),
                "threshold": float(res["threshold"]),
                "auroc": res["auroc"]["value"],
                "auroc_lo": res["auroc"]["ci_low"],
                "auroc_hi": res["auroc"]["ci_high"],
                "balanced_accuracy": res["balanced_accuracy"]["value"],
                "bacc_lo": res["balanced_accuracy"]["ci_low"],
                "bacc_hi": res["balanced_accuracy"]["ci_high"],
                "sensitivity": res["sensitivity"]["value"],
                "specificity": res["specificity"]["value"],
                "auprc": res["auprc"]["value"],
                "mcc": res["mcc"]["value"],
                "brier": res["brier"]["value"],
                "ece": res["ece"]["value"],
            }
        )
    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv(TABLES_DIR / "baselines_summary.csv", index=False)

    real_auroc, real_bacc, perm_df = run_permutation_null(spk_va, split_manifest, n_perm=PERMUTATION_DRAWS)
    p_auroc = float((1 + (perm_df["auroc"] >= real_auroc).sum()) / (len(perm_df) + 1))
    p_bacc = float((1 + (perm_df["balanced_accuracy"] >= real_bacc).sum()) / (len(perm_df) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    plot_df = out_df.iloc[::-1]
    yp = np.arange(len(plot_df))
    axes[0].errorbar(
        plot_df["auroc"],
        yp,
        xerr=[plot_df["auroc"] - plot_df["auroc_lo"], plot_df["auroc_hi"] - plot_df["auroc"]],
        fmt="o",
        color=PALETTE["HC"],
        capsize=3,
    )
    axes[0].axvline(0.5, color="#718096", linestyle=":")
    axes[0].set_yticks(yp)
    axes[0].set_yticklabels(plot_df["baseline"], fontsize=8)
    axes[0].set_xlim(0.10, 1.0)
    axes[0].set_xlabel("Speaker-level AUROC (95% CI)")
    axes[0].set_title("A. Development Baselines Comparison")

    axes[1].hist(perm_df["auroc"], bins=25, color=PALETTE["neutral"], alpha=0.65, label="500-perm null")
    axes[1].axvline(real_auroc, color=PALETTE["PD"], linewidth=2.0, label=f"Observed /a/ LogReg ({real_auroc:.3f}, p={p_auroc:.4g})")
    age_auroc = float(out_df.loc[out_df["baseline"] == "age_plus_sex_logreg", "auroc"].iloc[0])
    axes[1].axvline(age_auroc, color=PALETTE["HC"], linestyle="--", linewidth=1.8, label=f"Age+Sex baseline ({age_auroc:.3f})")
    axes[1].set_xlabel("Speaker-level AUROC")
    axes[1].set_ylabel("Permutations")
    axes[1].set_title("B. Label-Permutation Null (500 draws)")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig11_baselines_and_null")

    res_json = {
        "permutation_draws": len(perm_df),
        "observed_vowel_a_auroc": real_auroc,
        "perm_auroc_mean": float(perm_df["auroc"].mean()),
        "perm_auroc_sd": float(perm_df["auroc"].std()),
        "perm_auroc_p95": float(perm_df["auroc"].quantile(0.95)),
        "perm_auroc_pvalue": p_auroc,
        "observed_vowel_a_bacc": real_bacc,
        "perm_bacc_pvalue": p_bacc,
        "age_plus_sex_logreg_auroc": age_auroc,
    }
    (RESULTS_DIR / "baselines_summary.json").write_text(json.dumps(res_json, indent=2) + "\n")
    return res_json


if __name__ == "__main__":
    print(json.dumps(run_baselines(), indent=2))
