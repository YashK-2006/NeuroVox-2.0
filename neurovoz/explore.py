"""Phase 2: Exploratory pattern discovery strictly on development speakers."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neurovoz.constants import (
    BOOTSTRAP_DRAWS,
    CACHE_DIR,
    DOCS_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    SEED,
    TABLES_DIR,
)
from neurovoz.features import (
    RHYTHM_FEATURES,
    SPEECH_BRANCH_A_FEATURES,
    VOWEL_BRANCH_A_FEATURES,
)
from neurovoz.metrics import speaker_bootstrap_summary
from neurovoz.plotting import PALETTE, configure_style, save_figure
from neurovoz.splits import load_split_manifest
from neurovoz.stats_utils import (
    benjamini_hochberg,
    cliffs_delta,
    compute_vif,
    mannwhitney_effect,
)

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

TASK_LABELS: dict[str, str] = {
    "vowel_a": "Vowel /a/",
    "vowel_e": "Vowel /e/",
    "vowel_i": "Vowel /i/",
    "vowel_o": "Vowel /o/",
    "vowel_u": "Vowel /u/",
    "ddk": "DDK /pa-ta-ka/",
    "listen_repeat": "Listen & Repeat",
    "monologue": "Monologue",
}


def _features_for_task(task_family: str) -> tuple[str, ...]:
    if task_family.startswith("vowel_"):
        return VOWEL_BRANCH_A_FEATURES
    return SPEECH_BRANCH_A_FEATURES


def _speaker_task_agg(dev_df: pd.DataFrame, task_family: str) -> pd.DataFrame:
    sub = dev_df[dev_df["extract_ok"] & (dev_df["task_family"] == task_family)].copy()
    feat_cols = [c for c in _features_for_task(task_family) if c in sub.columns]
    agg = (
        sub.groupby(["speaker_id", "class_label", "y"], as_index=False)[feat_cols]
        .mean()
        .sort_values("speaker_id")
        .reset_index(drop=True)
    )
    return agg


def _cv_logreg_speaker_eval(
    spk_df: pd.DataFrame,
    feature_cols: list[str],
    split_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Run repeated 5x3 speaker-grouped LogisticRegression on speaker-aggregated table."""
    dev_repeats: dict[str, dict[str, int]] = split_manifest["dev_repeats"]
    oof_rows: list[pd.DataFrame] = []
    for rep_name, fold_map in sorted(dev_repeats.items()):
        folds = spk_df["speaker_id"].map(fold_map).to_numpy()
        for fold in range(split_manifest["outer_splits"]):
            tr = folds != fold
            va = folds == fold
            if spk_df.loc[tr, "y"].nunique() < 2 or spk_df.loc[va, "y"].nunique() < 2:
                continue
            valid_cols = [c for c in feature_cols if spk_df.loc[tr, c].notna().any()]
            pipe = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED),
            )
            pipe.fit(spk_df.loc[tr, valid_cols], spk_df.loc[tr, "y"])
            probs = pipe.predict_proba(spk_df.loc[va, valid_cols])[:, 1]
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
    return speaker_bootstrap_summary(pooled, prob_col="prob", threshold=0.5, draws=BOOTSTRAP_DRAWS, seed=SEED)


def _feature_effects_per_task(dev_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for tf in TASK_ORDER:
        agg = _speaker_task_agg(dev_df, tf)
        pd_sub = agg[agg["y"] == 1]
        hc_sub = agg[agg["y"] == 0]
        task_rows = []
        for col in _features_for_task(tf):
            res = mannwhitney_effect(
                pd_sub[col].to_numpy(dtype=float),
                hc_sub[col].to_numpy(dtype=float),
                draws=BOOTSTRAP_DRAWS,
                seed=SEED,
            )
            task_rows.append({"task_family": tf, "feature": col, **res})
        tf_df = pd.DataFrame(task_rows)
        q_vals, sig = benjamini_hochberg(tf_df["p_value"].to_numpy(dtype=float))
        tf_df["q_value"] = q_vals
        tf_df["fdr_sig"] = sig
        tf_df["abs_delta"] = tf_df["cliffs_delta"].abs()
        rows.append(tf_df.sort_values("abs_delta", ascending=False))
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(TABLES_DIR / "explore_feature_effects.csv", index=False)
    return out


def _plot_top_vowel_a_distributions(dev_df: pd.DataFrame, effects: pd.DataFrame) -> None:
    agg = _speaker_task_agg(dev_df, "vowel_a")
    va_eff = effects[effects["task_family"] == "vowel_a"].sort_values("abs_delta", ascending=False)
    top = va_eff.head(6).reset_index(drop=True)

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.8))
    rng = np.random.default_rng(SEED)
    for ax, row in zip(axes.ravel(), top.itertuples(), strict=True):
        col = str(row.feature)
        for pos, (grp, yval) in enumerate([("HC", 0), ("PD", 1)]):
            vals = agg.loc[agg["y"] == yval, col].dropna().to_numpy(dtype=float)
            vp = ax.violinplot(vals, positions=[pos], widths=0.55, showmedians=True, showextrema=False)
            for body in vp["bodies"]:
                body.set_facecolor(PALETTE[grp])
                body.set_alpha(0.32)
            vp["cmedians"].set_color("#1A202C")
            jitter = rng.uniform(-0.1, 0.1, size=len(vals))
            ax.scatter(np.full(len(vals), pos) + jitter, vals, s=13, color=PALETTE[grp], alpha=0.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["HC", "PD"])
        ax.set_title(f"{col}\nδ={row.cliffs_delta:+.2f}, q={row.q_value:.3g}")
    fig.suptitle("Top /a/ Acoustic Separators (Development Speakers)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig04_top_feature_distributions")


def _task_signal_comparison(
    dev_df: pd.DataFrame,
    effects: pd.DataFrame,
    split_manifest: dict[str, Any],
) -> pd.DataFrame:
    rows = []
    for tf in TASK_ORDER:
        agg = _speaker_task_agg(dev_df, tf)
        feat_cols = [c for c in _features_for_task(tf) if c in agg.columns]
        tf_eff = effects[effects["task_family"] == tf].sort_values("auroc_dir", ascending=False)
        best_single = tf_eff.iloc[0]
        cv_res = _cv_logreg_speaker_eval(agg, feat_cols, split_manifest)
        rows.append(
            {
                "task_family": tf,
                "task_label": TASK_LABELS[tf],
                "n_speakers": len(agg),
                "n_hc": int((agg["y"] == 0).sum()),
                "n_pd": int((agg["y"] == 1).sum()),
                "fdr_sig_features": int(tf_eff["fdr_sig"].sum()),
                "best_single_feature": str(best_single["feature"]),
                "best_single_auroc": float(best_single["auroc_dir"]),
                "best_single_delta": float(best_single["cliffs_delta"]),
                "cv_auroc": cv_res["auroc"]["value"],
                "cv_auroc_lo": cv_res["auroc"]["ci_low"],
                "cv_auroc_hi": cv_res["auroc"]["ci_high"],
                "cv_bacc": cv_res["balanced_accuracy"]["value"],
                "cv_bacc_lo": cv_res["balanced_accuracy"]["ci_low"],
                "cv_bacc_hi": cv_res["balanced_accuracy"]["ci_high"],
            }
        )
    out = pd.DataFrame(rows).sort_values("cv_auroc", ascending=False).reset_index(drop=True)
    out.to_csv(TABLES_DIR / "explore_task_signal.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    y_pos = np.arange(len(out))
    ax.errorbar(
        out["cv_auroc"],
        y_pos - 0.14,
        xerr=[out["cv_auroc"] - out["cv_auroc_lo"], out["cv_auroc_hi"] - out["cv_auroc"]],
        fmt="o",
        color=PALETTE["HC"],
        capsize=3,
        label="LogReg 5x3 CV AUROC (95% CI)",
    )
    ax.errorbar(
        out["cv_bacc"],
        y_pos + 0.14,
        xerr=[out["cv_bacc"] - out["cv_bacc_lo"], out["cv_bacc_hi"] - out["cv_bacc"]],
        fmt="s",
        color=PALETTE["PD"],
        capsize=3,
        label="LogReg 5x3 CV Bal. Acc. (95% CI)",
    )
    ax.scatter(
        out["best_single_auroc"],
        y_pos,
        marker="^",
        color=PALETTE["accent"],
        zorder=5,
        label="Best single feature AUROC",
    )
    ax.axvline(0.5, color="#718096", linestyle=":", linewidth=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r.task_label} (n={r.n_speakers})" for r in out.itertuples()])
    ax.invert_yaxis()
    ax.set_xlim(0.35, 1.0)
    ax.set_xlabel("Speaker-level score")
    ax.set_title("Speech Task Comparison (Development 5x3 Speaker-Grouped CV)", pad=26)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.8)
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig05_task_signal_comparison")
    return out


def _within_speaker_consistency(dev_df: pd.DataFrame) -> pd.DataFrame:
    """Test whether PD speakers show higher repetition-to-repetition variability on vowels."""
    pos_feats = (
        ("jitter_local_pct", "cv"),
        ("shimmer_local_pct", "cv"),
        ("f0_mean_hz", "cv"),
        ("cpps_db", "cv"),
        ("f1_median_hz", "cv"),
        ("f2_median_hz", "cv"),
        ("spectral_centroid_mean_hz", "cv"),
        ("hnr_db", "sd"),
        ("mfcc_1_mean", "sd"),
    )
    rows = []
    for tf in ("vowel_a", "vowel_e", "vowel_i", "vowel_o", "vowel_u"):
        sub = dev_df[dev_df["extract_ok"] & (dev_df["task_family"] == tf)]
        for feat, mode in pos_feats:
            per_spk = []
            for (sid, yval), grp in sub.groupby(["speaker_id", "y"]):
                vals = grp[feat].dropna().to_numpy(dtype=float)
                if len(vals) < 2:
                    continue
                sd = float(np.std(vals, ddof=1))
                stat = sd / max(abs(float(np.mean(vals))), 1e-6) if mode == "cv" else sd
                per_spk.append({"speaker_id": sid, "y": yval, "var_stat": stat})
            sdf = pd.DataFrame(per_spk)
            if sdf.empty:
                continue
            res = mannwhitney_effect(
                sdf.loc[sdf["y"] == 1, "var_stat"].to_numpy(),
                sdf.loc[sdf["y"] == 0, "var_stat"].to_numpy(),
                draws=BOOTSTRAP_DRAWS,
                seed=SEED,
            )
            rows.append({"task_family": tf, "feature": feat, "metric": mode, **res})
    out = pd.DataFrame(rows)
    q_vals, sig = benjamini_hochberg(out["p_value"].to_numpy(dtype=float))
    out["q_value"] = q_vals
    out["fdr_sig"] = sig
    out = out.sort_values("p_value").reset_index(drop=True)
    out.to_csv(TABLES_DIR / "explore_within_speaker_cv.csv", index=False)
    return out


def _confounding_analysis(
    dev_df: pd.DataFrame,
    manifest: pd.DataFrame,
    split_manifest: dict[str, Any],
) -> pd.DataFrame:
    """Measure Age/Sex correlations, inside-fold OLS-adjusted effects, and sex stratification."""
    spk_meta = (
        manifest[manifest["verified_cohort"]]
        [["speaker_id", "age", "sex_label", "recording_date"]]
        .drop_duplicates("speaker_id")
    )
    agg = _speaker_task_agg(dev_df, "vowel_a").merge(spk_meta, on="speaker_id", how="left")
    agg["is_male"] = np.where(
        agg["sex_label"] == "M", 1.0, np.where(agg["sex_label"] == "F", 0.0, np.nan)
    )

    # Inside-fold OLS residualization for every vowel_a feature
    dev_repeats = split_manifest["dev_repeats"]
    feat_cols = list(VOWEL_BRANCH_A_FEATURES)
    oof_resids: dict[str, list[pd.DataFrame]] = {f: [] for f in feat_cols}
    for rep_name, fold_map in sorted(dev_repeats.items()):
        folds = agg["speaker_id"].map(fold_map).to_numpy()
        for fold in range(split_manifest["outer_splits"]):
            tr = folds != fold
            va = folds == fold
            age_med = float(agg.loc[tr, "age"].median())
            male_mode = float(agg.loc[tr, "is_male"].mode().iloc[0])
            x_tr = np.column_stack(
                [
                    np.ones(int(tr.sum())),
                    agg.loc[tr, "age"].fillna(age_med).to_numpy(dtype=float),
                    agg.loc[tr, "is_male"].fillna(male_mode).to_numpy(dtype=float),
                ]
            )
            x_va = np.column_stack(
                [
                    np.ones(int(va.sum())),
                    agg.loc[va, "age"].fillna(age_med).to_numpy(dtype=float),
                    agg.loc[va, "is_male"].fillna(male_mode).to_numpy(dtype=float),
                ]
            )
            for col in feat_cols:
                y_tr = agg.loc[tr, col].to_numpy(dtype=float)
                y_va = agg.loc[va, col].to_numpy(dtype=float)
                valid_tr = np.isfinite(y_tr)
                if valid_tr.sum() < 10:
                    continue
                coef, *_ = np.linalg.lstsq(x_tr[valid_tr], y_tr[valid_tr], rcond=None)
                resid_va = y_va - (x_va @ coef)
                oof_resids[col].append(
                    pd.DataFrame(
                        {
                            "repeat": rep_name,
                            "speaker_id": agg.loc[va, "speaker_id"].to_numpy(),
                            "y": agg.loc[va, "y"].to_numpy(),
                            "resid": resid_va,
                        }
                    )
                )

    rows = []
    for col in feat_cols:
        raw_res = mannwhitney_effect(
            agg.loc[agg["y"] == 1, col].to_numpy(dtype=float),
            agg.loc[agg["y"] == 0, col].to_numpy(dtype=float),
            draws=BOOTSTRAP_DRAWS,
            seed=SEED,
        )
        valid_age = agg[["age", col]].dropna()
        rho_age, p_age = stats.spearmanr(valid_age["age"], valid_age[col])
        sex_res = mannwhitney_effect(
            agg.loc[agg["sex_label"] == "M", col].to_numpy(dtype=float),
            agg.loc[agg["sex_label"] == "F", col].to_numpy(dtype=float),
            draws=500,
            seed=SEED,
        )
        # Adjusted OOF speaker-averaged residual test
        rdf = (
            pd.concat(oof_resids[col], ignore_index=True)
            .groupby(["speaker_id", "y"], as_index=False)["resid"]
            .mean()
        )
        adj_res = mannwhitney_effect(
            rdf.loc[rdf["y"] == 1, "resid"].to_numpy(dtype=float),
            rdf.loc[rdf["y"] == 0, "resid"].to_numpy(dtype=float),
            draws=BOOTSTRAP_DRAWS,
            seed=SEED,
        )
        m_sub = agg[agg["sex_label"] == "M"]
        f_sub = agg[agg["sex_label"] == "F"]
        m_delta = cliffs_delta(
            m_sub.loc[m_sub["y"] == 1, col].to_numpy(dtype=float),
            m_sub.loc[m_sub["y"] == 0, col].to_numpy(dtype=float),
        )
        f_delta = cliffs_delta(
            f_sub.loc[f_sub["y"] == 1, col].to_numpy(dtype=float),
            f_sub.loc[f_sub["y"] == 0, col].to_numpy(dtype=float),
        )
        rows.append(
            {
                "feature": col,
                "raw_delta": raw_res["cliffs_delta"],
                "raw_p": raw_res["p_value"],
                "adj_delta": adj_res["cliffs_delta"],
                "adj_ci_low": adj_res["ci_low"],
                "adj_ci_high": adj_res["ci_high"],
                "adj_p": adj_res["p_value"],
                "age_spearman_r": float(rho_age),
                "age_p": float(p_age),
                "sex_m_vs_f_delta": sex_res["cliffs_delta"],
                "sex_p": sex_res["p_value"],
                "male_only_pd_delta": m_delta,
                "female_only_pd_delta": f_delta,
            }
        )
    out = pd.DataFrame(rows)
    out["raw_q"], out["raw_fdr_sig"] = benjamini_hochberg(out["raw_p"].to_numpy(dtype=float))
    out["adj_q"], out["adj_fdr_sig"] = benjamini_hochberg(out["adj_p"].to_numpy(dtype=float))
    out["age_q"], out["age_fdr_sig"] = benjamini_hochberg(out["age_p"].to_numpy(dtype=float))
    out["sex_q"], out["sex_fdr_sig"] = benjamini_hochberg(out["sex_p"].to_numpy(dtype=float))
    out["abs_adj_delta"] = out["adj_delta"].abs()
    out = out.sort_values("abs_adj_delta", ascending=False).reset_index(drop=True)
    out.to_csv(TABLES_DIR / "explore_confounding.csv", index=False)

    top = out.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    yp = np.arange(len(top))
    ax.barh(yp - 0.18, top["raw_delta"], height=0.34, color=PALETTE["HC"], alpha=0.85, label="Unadjusted Cliff's δ")
    ax.barh(yp + 0.18, top["adj_delta"], height=0.34, color=PALETTE["PD"], alpha=0.85, label="Age+Sex-adjusted Cliff's δ (inside-fold)")
    ax.axvline(0.0, color="#2D3748", linewidth=1.0)
    ax.set_yticks(yp)
    ax.set_yticklabels(top["feature"])
    ax.set_xlim(0, 0.65)
    ax.set_xlabel("Cliff's δ (PD − HC)")
    ax.set_title("Effect of Age & Sex Adjustment on Top /a/ Features", pad=24)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8)
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig06_confounding_age_sex")
    return out


def _structure_pca_tsne(dev_df: pd.DataFrame, manifest: pd.DataFrame) -> None:
    """Plot PCA and t-SNE of /a/ speaker features colored by Class, Sex, Age, and Date."""
    spk_meta = (
        manifest[manifest["verified_cohort"]]
        [["speaker_id", "age", "sex_label", "recording_date"]]
        .drop_duplicates("speaker_id")
    )
    agg = _speaker_task_agg(dev_df, "vowel_a").merge(spk_meta, on="speaker_id", how="left")
    x = SimpleImputer(strategy="median").fit_transform(agg[list(VOWEL_BRANCH_A_FEATURES)])
    x_std = StandardScaler().fit_transform(x)

    pca = PCA(n_components=2, random_state=SEED)
    z_pca = pca.fit_transform(x_std)
    tsne = TSNE(n_components=2, perplexity=min(20, max(5, len(agg) // 4)), random_state=SEED, init="pca", learning_rate="auto")
    z_tsne = tsne.fit_transform(x_std)

    dt_ord = pd.to_datetime(agg["recording_date"], errors="coerce").map(
        lambda d: (d.year + (d.dayofyear - 1) / 365.25) if pd.notna(d) else np.nan
    )

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.2))
    embeddings = [
        (f"PCA (var={pca.explained_variance_ratio_.sum():.1%})", z_pca, "PC1", "PC2"),
        ("t-SNE (perp=20)", z_tsne, "Dim 1", "Dim 2"),
    ]
    for row_idx, (title_prefix, emb, xl, yl) in enumerate(embeddings):
        # 1. Class
        ax = axes[row_idx, 0]
        for grp in ("HC", "PD"):
            m = agg["class_label"] == grp
            ax.scatter(emb[m, 0], emb[m, 1], s=22, alpha=0.82, color=PALETTE[grp], label=grp)
        ax.set_title(f"{title_prefix} · Class")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        if row_idx == 0:
            ax.legend(frameon=False)

        # 2. Sex
        ax = axes[row_idx, 1]
        for s_lbl, col in [("F", "#D53F8C"), ("M", "#2B6CB0"), ("Unknown", "#A0AEC0")]:
            m = agg["sex_label"] == s_lbl
            if m.any():
                ax.scatter(emb[m, 0], emb[m, 1], s=22, alpha=0.82, color=col, label=s_lbl)
        ax.set_title(f"{title_prefix} · Sex")
        ax.set_xlabel(xl)
        if row_idx == 0:
            ax.legend(frameon=False)

        # 3. Age
        ax = axes[row_idx, 2]
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=agg["age"], cmap="viridis", s=22, alpha=0.85)
        ax.set_title(f"{title_prefix} · Age")
        ax.set_xlabel(xl)
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)

        # 4. Recording Year
        ax = axes[row_idx, 3]
        sc2 = ax.scatter(emb[:, 0], emb[:, 1], c=dt_ord, cmap="plasma", s=22, alpha=0.85)
        ax.set_title(f"{title_prefix} · Date")
        ax.set_xlabel(xl)
        fig.colorbar(sc2, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig07_embedding_structure")


def _ddk_and_prosody(dev_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    targets = list(RHYTHM_FEATURES) + ["f0_sd_hz", "f0_iqr_st", "f0_range_hz"]
    for tf in ("ddk", "listen_repeat", "monologue"):
        agg = _speaker_task_agg(dev_df, tf)
        sub_rows = []
        for col in targets:
            if col not in agg.columns:
                continue
            res = mannwhitney_effect(
                agg.loc[agg["y"] == 1, col].to_numpy(dtype=float),
                agg.loc[agg["y"] == 0, col].to_numpy(dtype=float),
                draws=BOOTSTRAP_DRAWS,
                seed=SEED,
            )
            sub_rows.append({"task_family": tf, "feature": col, **res})
        sub_df = pd.DataFrame(sub_rows)
        sub_df["q_value"], sub_df["fdr_sig"] = benjamini_hochberg(sub_df["p_value"].to_numpy(dtype=float))
        rows.append(sub_df)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(TABLES_DIR / "explore_ddk_prosody.csv", index=False)

    # Plot 4 key rhythm/prosody measures across DDK and Listen&Repeat
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.8))
    specs = [
        (axes[0, 0], "ddk", "syllable_rate_hz", "DDK Syllable Rate (Hz)"),
        (axes[0, 1], "ddk", "isi_cv", "DDK Inter-Syllable CV"),
        (axes[1, 0], "listen_repeat", "pause_ratio", "Listen & Repeat Pause Ratio"),
        (axes[1, 1], "listen_repeat", "f0_iqr_st", "Listen & Repeat F0 IQR (st)"),
    ]
    rng = np.random.default_rng(SEED)
    for ax, tf, col, title in specs:
        agg = _speaker_task_agg(dev_df, tf)
        row = out[(out["task_family"] == tf) & (out["feature"] == col)].iloc[0]
        for pos, (grp, yval) in enumerate([("HC", 0), ("PD", 1)]):
            vals = agg.loc[agg["y"] == yval, col].dropna().to_numpy(dtype=float)
            bp = ax.boxplot(vals, positions=[pos], widths=0.45, patch_artist=True, showfliers=False)
            bp["boxes"][0].set_facecolor(PALETTE[grp])
            bp["boxes"][0].set_alpha(0.35)
            bp["medians"][0].set_color("#1A202C")
            ax.scatter(
                np.full(len(vals), pos) + rng.uniform(-0.1, 0.1, size=len(vals)),
                vals,
                s=14,
                color=PALETTE[grp],
                alpha=0.8,
            )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["HC", "PD"])
        ax.set_title(f"{title}\nδ={row.cliffs_delta:+.2f}, q={row.q_value:.3g}")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig08_ddk_and_prosody")
    return out


def _grbas_validity(dev_df: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    grbas_cols = ["grbas_G", "grbas_R", "grbas_B", "grbas_A", "grbas_S", "grbas_TOTAL"]
    merged = dev_df[dev_df["extract_ok"] & (dev_df["task_family"] == "vowel_a")].merge(
        manifest[["rel_path"] + grbas_cols], on="rel_path", how="left"
    )
    ac_cols = [
        "jitter_local_pct",
        "shimmer_local_pct",
        "hnr_db",
        "nhr_ratio",
        "cpps_db",
        "f0_sd_hz",
        "mfcc_1_mean",
        "spectral_centroid_mean_hz",
    ]
    spk = merged.groupby(["speaker_id", "y"], as_index=False)[grbas_cols + ac_cols].mean()

    rows = []
    for gcol in grbas_cols:
        grp_res = mannwhitney_effect(
            spk.loc[spk["y"] == 1, gcol].to_numpy(dtype=float),
            spk.loc[spk["y"] == 0, gcol].to_numpy(dtype=float),
            draws=BOOTSTRAP_DRAWS,
            seed=SEED,
        )
        rows.append(
            {
                "analysis": "grbas_vs_class",
                "grbas_col": gcol,
                "acoustic_col": "PD_vs_HC",
                "stat": grp_res["cliffs_delta"],
                "ci_low": grp_res["ci_low"],
                "ci_high": grp_res["ci_high"],
                "p_value": grp_res["p_value"],
            }
        )
        for acol in ac_cols:
            sub = spk[[gcol, acol]].dropna()
            if sub[gcol].nunique() < 2 or sub[acol].nunique() < 2:
                r, p = np.nan, np.nan
            else:
                r, p = stats.spearmanr(sub[gcol], sub[acol])
            rows.append(
                {
                    "analysis": "grbas_vs_acoustic_spearman",
                    "grbas_col": gcol,
                    "acoustic_col": acol,
                    "stat": float(r),
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "p_value": float(p),
                }
            )
    out = pd.DataFrame(rows)
    out["q_value"], out["fdr_sig"] = benjamini_hochberg(out["p_value"].to_numpy(dtype=float))
    out.to_csv(TABLES_DIR / "explore_grbas_validity.csv", index=False)

    corr_df = out[out["analysis"] == "grbas_vs_acoustic_spearman"]
    mat = corr_df.pivot(index="acoustic_col", columns="grbas_col", values="stat").loc[ac_cols, grbas_cols]
    qmat = corr_df.pivot(index="acoustic_col", columns="grbas_col", values="q_value").loc[ac_cols, grbas_cols]

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    im = ax.imshow(mat.to_numpy(dtype=float), cmap="RdBu_r", vmin=-0.75, vmax=0.75, aspect="auto")
    ax.set_xticks(range(len(grbas_cols)))
    ax.set_xticklabels([c.replace("grbas_", "") for c in grbas_cols])
    ax.set_yticks(range(len(ac_cols)))
    ax.set_yticklabels(ac_cols)
    for r_i in range(len(ac_cols)):
        for c_i in range(len(grbas_cols)):
            val = float(mat.iloc[r_i, c_i])
            qv = float(qmat.iloc[r_i, c_i])
            if not np.isfinite(val):
                txt = "const"
            else:
                star = "*" if np.isfinite(qv) and qv < 0.05 else ""
                txt = f"{val:+.2f}{star}"
            ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=7.5)
    ax.set_title("GRBAS Perceptual Ratings vs /a/ Acoustic Features (Spearman r, * q<0.05)")
    fig.colorbar(im, ax=ax, label="Spearman r")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig09_grbas_correlations")
    return out


def _artifact_detector(
    dev_df: pd.DataFrame,
    manifest: pd.DataFrame,
    split_manifest: dict[str, Any],
) -> pd.DataFrame:
    """Test whether non-voice quality/metadata predicts class in development CV."""
    qual_cols = [
        "duration_s",
        "estimated_snr_db",
        "rms_dbfs",
        "peak_dbfs",
        "silence_ratio",
        "clipping_ratio",
        "dc_offset",
        "file_size_bytes",
    ]
    m_sub = manifest[manifest["verified_cohort"]][["rel_path", "recording_date"] + qual_cols].copy()
    m_sub["date_ordinal"] = pd.to_datetime(m_sub["recording_date"], errors="coerce").map(
        lambda d: float(d.toordinal()) if pd.notna(d) else np.nan
    )
    joined = dev_df[dev_df["extract_ok"]].merge(m_sub, on="rel_path", how="left")

    rows = []
    for scope, sub in [
        ("vowel_a_only", joined[joined["task_family"] == "vowel_a"]),
        ("listen_repeat_only", joined[joined["task_family"] == "listen_repeat"]),
        ("all_tasks_mean", joined),
    ]:
        for feat_name, cols in [
            ("signal_quality_only", qual_cols),
            ("signal_quality_plus_date", qual_cols + ["date_ordinal"]),
        ]:
            spk = (
                sub.groupby(["speaker_id", "y"], as_index=False)[cols]
                .mean()
                .sort_values("speaker_id")
                .reset_index(drop=True)
            )
            res = _cv_logreg_speaker_eval(spk, cols, split_manifest)
            rows.append(
                {
                    "scope": scope,
                    "feature_set": feat_name,
                    "n_speakers": len(spk),
                    "auroc": res["auroc"]["value"],
                    "auroc_lo": res["auroc"]["ci_low"],
                    "auroc_hi": res["auroc"]["ci_high"],
                    "balanced_accuracy": res["balanced_accuracy"]["value"],
                    "bacc_lo": res["balanced_accuracy"]["ci_low"],
                    "bacc_hi": res["balanced_accuracy"]["ci_high"],
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "explore_artifact_detector.csv", index=False)
    return out


def _redundancy_and_vif(dev_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    agg = _speaker_task_agg(dev_df, "vowel_a")
    cols = list(VOWEL_BRANCH_A_FEATURES)
    vif_all = compute_vif(agg, cols)
    vif_all.to_csv(TABLES_DIR / "explore_redundancy_vif.csv", index=False)

    # Greedy VIF pruning (< 10 threshold)
    remaining = list(cols)
    while len(remaining) > 5:
        vdf = compute_vif(agg, remaining)
        top_vif = float(vdf.iloc[0]["vif"])
        if top_vif < 10.0:
            break
        remaining.remove(str(vdf.iloc[0]["feature"]))
    compact_vif = compute_vif(agg, remaining)
    compact_vif.to_csv(TABLES_DIR / "explore_compact_subset.csv", index=False)

    # Plot clustered correlation matrix on core + prosody + spectral + mfcc means (39 features)
    core_view = [c for c in cols if not (c.startswith("mfcc_") and c.endswith("_std")) and not (c.startswith("dmfcc_") and c.endswith("_std"))]
    corr = agg[core_view].corr(method="spearman").fillna(0.0).to_numpy()
    dist = np.clip(1.0 - np.abs(corr), 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)
    order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
    ordered_cols = [core_view[i] for i in order]
    corr_ord = corr[np.ix_(order, order)]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), gridspec_kw={"width_ratios": [1.3, 1.0]})
    im = axes[0].imshow(corr_ord, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    axes[0].set_xticks(range(len(ordered_cols)))
    axes[0].set_xticklabels(ordered_cols, rotation=90, fontsize=5.8)
    axes[0].set_yticks(range(len(ordered_cols)))
    axes[0].set_yticklabels(ordered_cols, fontsize=5.8)
    axes[0].set_title("A. Clustered Spearman Correlation (/a/ Means)")
    fig.colorbar(im, ax=axes[0], fraction=0.04, pad=0.02)

    top_v = vif_all.head(18).iloc[::-1]
    axes[1].barh(np.arange(len(top_v)), top_v["vif"], color=PALETTE["neutral"])
    axes[1].set_xscale("log")
    axes[1].axvline(10.0, color=PALETTE["PD"], linestyle="--", label="VIF = 10 cutoff")
    axes[1].set_yticks(np.arange(len(top_v)))
    axes[1].set_yticklabels(top_v["feature"], fontsize=7)
    axes[1].set_xlabel("Variance Inflation Factor (log scale)")
    axes[1].set_title("B. Highest Collinearity Features (Top 18)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig10_redundancy_and_vif")
    return vif_all, compact_vif


def run_explore() -> dict[str, Any]:
    """Run all 9 Phase 2 exploratory analyses on development speakers only."""
    configure_style()
    manifest = pd.read_parquet(CACHE_DIR / "manifest.parquet")
    dev_df = pd.read_parquet(CACHE_DIR / "development_features.parquet")
    split_manifest = load_split_manifest()
    if set(dev_df["partition"].unique()) != {"development"}:
        raise AssertionError("Phase 2 exploratory analysis must use development partition ONLY!")

    effects = _feature_effects_per_task(dev_df)
    _plot_top_vowel_a_distributions(dev_df, effects)
    task_sig = _task_signal_comparison(dev_df, effects, split_manifest)
    within_cv = _within_speaker_consistency(dev_df)
    confound = _confounding_analysis(dev_df, manifest, split_manifest)
    _structure_pca_tsne(dev_df, manifest)
    ddk_pros = _ddk_and_prosody(dev_df)
    grbas = _grbas_validity(dev_df, manifest)
    artifact = _artifact_detector(dev_df, manifest, split_manifest)
    vif_all, compact_vif = _redundancy_and_vif(dev_df)

    # Extract concise summary facts for FINDINGS.md
    va_top = effects[effects["task_family"] == "vowel_a"].head(3)
    best_task = task_sig.iloc[0]
    va_row = task_sig[task_sig["task_family"] == "vowel_a"].iloc[0]
    top_var = within_cv.iloc[0]
    top_adj = confound.iloc[0]
    art_qual_va = artifact[(artifact["scope"] == "vowel_a_only") & (artifact["feature_set"] == "signal_quality_only")].iloc[0]
    art_date_va = artifact[(artifact["scope"] == "vowel_a_only") & (artifact["feature_set"] == "signal_quality_plus_date")].iloc[0]
    art_qual_all = artifact[(artifact["scope"] == "all_tasks_mean") & (artifact["feature_set"] == "signal_quality_only")].iloc[0]
    grbas_g_cls = grbas[(grbas["analysis"] == "grbas_vs_class") & (grbas["grbas_col"] == "grbas_G")].iloc[0]
    top_grbas_corr = grbas[grbas["analysis"] == "grbas_vs_acoustic_spearman"].sort_values("p_value").iloc[0]
    best_ddk = ddk_pros[ddk_pros["task_family"] == "ddk"].sort_values("p_value").iloc[0]
    best_lr = ddk_pros[ddk_pros["task_family"] == "listen_repeat"].sort_values("p_value").iloc[0]

    n_va_fdr = int(effects[effects["task_family"] == "vowel_a"]["fdr_sig"].sum())
    n_adj_fdr = int(confound["adj_fdr_sig"].sum())
    n_age_fdr = int(confound["age_fdr_sig"].sum())
    n_sex_fdr = int(confound["sex_fdr_sig"].sum())

    findings_md = f"""# Phase 2 Exploratory Findings (Development Speakers Only, n = 86)

> **Scope & Leakage Guard:** Every statistical test, embedding, and CV model below used **only the 86 development speakers** (44 HC, 42 PD); the 22 locked test speakers remained untouched. This describes cohort associations in a **research screening prototype, not a medical device**.

## Summary of Key Patterns

1. **Sustained `/a/` feature-level separation:** Across `{len(VOWEL_BRANCH_A_FEATURES)}` handcrafted features on sustained `/a/`, **{n_va_fdr} features survive Benjamini-Hochberg FDR ($q < 0.05$)**. The strongest `/a/` feature is `{va_top.iloc[0].feature}` (Cliff's $\\delta = {va_top.iloc[0].cliffs_delta:+.3f}$, 95% CI `[{va_top.iloc[0].ci_low:+.3f}, {va_top.iloc[0].ci_high:+.3f}]`, $q = {va_top.iloc[0].q_value:.3g}$), followed by `{va_top.iloc[1].feature}` ($\\delta = {va_top.iloc[1].cliffs_delta:+.3f}$, `[{va_top.iloc[1].ci_low:+.3f}, {va_top.iloc[1].ci_high:+.3f}]`, $q = {va_top.iloc[1].q_value:.3g}$) and `{va_top.iloc[2].feature}` ($\\delta = {va_top.iloc[2].cliffs_delta:+.3f}$, `[{va_top.iloc[2].ci_low:+.3f}, {va_top.iloc[2].ci_high:+.3f}]`, $q = {va_top.iloc[2].q_value:.3g}$). See [Top /a/ Distributions](../../results/neurovoz/figures/fig04_top_feature_distributions.png).
   - *Confidence / caveat:* Survives BH-FDR across all {len(VOWEL_BRANCH_A_FEATURES)} features, but raw unadjusted effects include age/sex imbalance and potential channel/session differences.

2. **Task-by-task signal comparison:** Using speaker-grouped 5×3 Logistic Regression CV, the strongest separating speech task is **{best_task.task_label}** with speaker-level AUROC = **{best_task.cv_auroc:.3f}** (95% CI `[{best_task.cv_auroc_lo:.3f}, {best_task.cv_auroc_hi:.3f}]`, Balanced Accuracy = `{best_task.cv_bacc:.3f}`, `{best_task.fdr_sig_features}` FDR-significant features), compared with **{va_row.task_label}** AUROC = **{va_row.cv_auroc:.3f}** (`[{va_row.cv_auroc_lo:.3f}, {va_row.cv_auroc_hi:.3f}]`, `{va_row.fdr_sig_features}` FDR-significant features). See [Task Signal Comparison](../../results/neurovoz/figures/fig05_task_signal_comparison.png).
   - *Confidence / caveat:* Multi-utterance connected speech aggregates up to 16 sentences per speaker (lower measurement variance than 2–3 vowel takes), and `/u/` or `FREE` suffer class-imbalanced missingness.

3. **Within-speaker repetition consistency:** Testing across-repetition CV/SD across all 5 vowels (`explore_within_speaker_cv.csv`), the smallest nominal $p$-value occurred on `{top_var.task_family}:{top_var.feature}` ($\\delta = {top_var.cliffs_delta:+.3f}$, 95% CI `[{top_var.ci_low:+.3f}, {top_var.ci_high:+.3f}]`, $p = {top_var.p_value:.3g}$, BH-FDR $q = {top_var.q_value:.3g}$). Overall, `{int(within_cv['fdr_sig'].sum())}` repetition-variability tests survived BH-FDR.
   - *Confidence / caveat:* Repetition 3 was acquired mostly in PD (`A3`: 3 HC vs 29 PD), restricting balanced CV estimation to 2 repetitions in most HC speakers.

4. **Demographic confounding (Age and Sex):** On `/a/`, **{n_age_fdr} features correlate significantly with Age** (BH-FDR) and **{n_sex_fdr} features differ significantly by Sex**. After inside-fold OLS residualization for Age and Sex, **{n_adj_fdr} features still survive BH-FDR ($q < 0.05$)**; the strongest age+sex-adjusted `/a/` feature is `{top_adj.feature}` ($\\delta_{{\\text{{adj}}}} = {top_adj.adj_delta:+.3f}$, 95% CI `[{top_adj.adj_ci_low:+.3f}, {top_adj.adj_ci_high:+.3f}]`, $q = {top_adj.adj_q:.3g}$ vs raw $\\delta = {top_adj.raw_delta:+.3f}$). See [Confounding Effects](../../results/neurovoz/figures/fig06_confounding_age_sex.png).
   - *Confidence / caveat:* Linear OLS adjustment cannot remove non-linear age or sex interactions, and models in Phase 3–4 must beat the Age+Sex-only classifier to prove true acoustic signal.

5. **Unsupervised manifold structure (PCA & t-SNE):** Inspecting 2D PCA and t-SNE projections of `/a/` features colored by Class, Sex, Age, and Recording Date reveals substantial clustering aligned with **Sex** (F0/formant shifts) and **Recording Date**, overlapping with PD vs HC separation. See [Embedding Structure](../../results/neurovoz/figures/fig07_embedding_structure.png).
   - *Confidence / caveat:* Confirms that dominant acoustic variance reflects sex and session timing as much as PD status; global unsupervised separation is not purely disease-driven.

6. **DDK & Connected-Speech Rhythm/Prosody:** On `/pa-ta-ka/` DDK, the top prosody/rhythm separator is `{best_ddk.feature}` ($\\delta = {best_ddk.cliffs_delta:+.3f}$, 95% CI `[{best_ddk.ci_low:+.3f}, {best_ddk.ci_high:+.3f}]`, $q = {best_ddk.q_value:.3g}$). On Listen & Repeat, the top rhythm/prosody separator is `{best_lr.feature}` ($\\delta = {best_lr.cliffs_delta:+.3f}$, 95% CI `[{best_lr.ci_low:+.3f}, {best_lr.ci_high:+.3f}]`, $q = {best_lr.q_value:.3g}$). See [DDK & Prosody](../../results/neurovoz/figures/fig08_ddk_and_prosody.png).
   - *Confidence / caveat:* Heuristic RMS peak syllable counting is unvalidated against manual Praat syllable nuclei annotations and reflects speech energy envelope differences.

7. **GRBAS clinical perceptual validity:** Perceptual dysphonia grade (`grbas_G`) separates PD from HC speakers ($\\delta = {grbas_g_cls.stat:+.3f}$, 95% CI `[{grbas_g_cls.ci_low:+.3f}, {grbas_g_cls.ci_high:+.3f}]`, $q = {grbas_g_cls.q_value:.3g}$). Acoustic measurements correlate meaningfully with clinical perceptual ratings, led by `{top_grbas_corr.acoustic_col}` vs `{top_grbas_corr.grbas_col}` (Spearman $r = {top_grbas_corr.stat:+.3f}$, $q = {top_grbas_corr.q_value:.3g}$). See [GRBAS Correlations](../../results/neurovoz/figures/fig09_grbas_correlations.png).
   - *Confidence / caveat:* Validates that Praat perturbation/CPPS/HNR metrics track clinician-perceived dysphonia rather than pure recording noise, though raters were not necessarily blinded to speaker group.

8. **Non-voice Artifact Detector (CRITICAL CAUTION):** Predicting PD vs HC solely from non-voice quality features (`duration_s`, `estimated_snr_db`, `rms_dbfs`, `peak_dbfs`, `silence_ratio`, `clipping_ratio`, `dc_offset`, `file_size_bytes`) yields speaker-level CV AUROC = **{art_qual_va.auroc:.3f}** (`[{art_qual_va.auroc_lo:.3f}, {art_qual_va.auroc_hi:.3f}]`) on `/a/` and **{art_qual_all.auroc:.3f}** (`[{art_qual_all.auroc_lo:.3f}, {art_qual_all.auroc_hi:.3f}]`) across all tasks; adding `recording_date` increases `/a/` artifact AUROC to **{art_date_va.auroc:.3f}** (`[{art_date_va.auroc_lo:.3f}, {art_date_va.auroc_hi:.3f}]`).
   - *Confidence / caveat:* **Moderate non-voice signal quality differences and strong recording-date separation exist in NeuroVoz.** Any speech model must be interpreted alongside this artifact baseline and verified under SNR/gain/codec perturbations (Phase 5) and external Italian cross-corpus transfer.

9. **Feature redundancy & compact subset:** Among `{len(VOWEL_BRANCH_A_FEATURES)}` `/a/` features, `{int((vif_all['vif'] >= 10).sum())}` exhibit `VIF >= 10` (highest VIF = `{vif_all.iloc[0].vif:.1f}` on `{vif_all.iloc[0].feature}` due to clustered jitter/shimmer/HNR and neighboring spectral/MFCC descriptors). Iterative VIF pruning (`VIF < 10`) yields a compact subset of **{len(compact_vif)} features** (`explore_compact_subset.csv`). See [Redundancy and VIF](../../results/neurovoz/figures/fig10_redundancy_and_vif.png).
   - *Confidence / caveat:* Compact subset stability is measured on development speakers only; L2 regularization and tree models in Phase 4 also mitigate collinearity directly.
"""
    (DOCS_DIR / "FINDINGS.md").write_text(findings_md)
    summary = {
        "n_dev_speakers": int(dev_df["speaker_id"].nunique()),
        "n_vowel_a_fdr_sig": n_va_fdr,
        "n_age_sex_adj_fdr_sig": n_adj_fdr,
        "best_task": str(best_task.task_family),
        "best_task_auroc": float(best_task.cv_auroc),
        "vowel_a_auroc": float(va_row.cv_auroc),
        "artifact_quality_va_auroc": float(art_qual_va.auroc),
        "artifact_quality_date_va_auroc": float(art_date_va.auroc),
        "compact_vif_count": len(compact_vif),
    }
    (RESULTS_DIR / "explore_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_explore(), indent=2))
