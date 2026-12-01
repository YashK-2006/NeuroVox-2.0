"""Phase 6: One-shot locked test evaluation with timestamp and git-hash audit log."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from neurovoz.constants import (
    BOOTSTRAP_DRAWS,
    CACHE_DIR,
    FIGURES_DIR,
    LATEX_DIR,
    RESULTS_DIR,
    ROOT,
    SEED,
    TABLES_DIR,
)
from neurovoz.features import extract_partition_features
from neurovoz.inference import fit_and_save_bundle, predict_screening
from neurovoz.metrics import speaker_bootstrap_summary
from neurovoz.plotting import PALETTE, configure_style, save_figure
from neurovoz.splits import load_split_manifest
from neurovoz.train import (
    CORE_FUSION_TASKS,
    feature_cols_for_task,
    fit_calibrated_model,
    predict_with_artifact,
)


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def run_final_test(*, allow_rerun: bool = False) -> dict[str, Any]:
    """Fit frozen dev models, log single test access, and evaluate locked test set once."""
    configure_style()
    access_log = RESULTS_DIR / "final_test_access.log"
    if access_log.exists() and not allow_rerun:
        raise FileExistsError(
            f"Locked test set already accessed ({access_log}). Refusing second touch without allow_rerun."
        )

    manifest = pd.read_parquet(CACHE_DIR / "manifest.parquet")
    dev_df = pd.read_parquet(CACHE_DIR / "development_features.parquet")
    split_manifest = load_split_manifest()
    train_summary = json.loads((RESULTS_DIR / "train_summary.json").read_text())

    if set(dev_df["partition"].unique()) != {"development"}:
        raise AssertionError("Dev features cache contaminated!")

    # 1. Fit & export frozen primary /a/ model strictly from development data
    primary_model = str(train_summary["primary_best_model"])
    t_youden = float(train_summary["primary_threshold_youden"])
    t_spec90 = float(train_summary["primary_threshold_spec90"])
    bundle, bundle_path, bundle_sha = fit_and_save_bundle(
        dev_df,
        model_name=primary_model,
        threshold_youden=t_youden,
        threshold_spec90=t_spec90,
    )

    # 2. Log locked test set access BEFORE touching test WAVs
    split_sha = (RESULTS_DIR / "split_manifest.sha256").read_text().strip().split()[0]
    access_entry = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_hash": _git_hash(),
        "split_manifest_sha256": split_sha,
        "bundle_path": str(bundle_path.relative_to(ROOT)),
        "bundle_sha256": bundle_sha,
        "primary_model": primary_model,
        "preset_threshold": t_youden,
    }
    access_log.write_text(json.dumps(access_entry, indent=2) + "\n")

    # 3. Extract locked test set features ONCE
    test_cache = CACHE_DIR / "test_features.parquet"
    test_df = (
        pd.read_parquet(test_cache)
        if test_cache.exists()
        else extract_partition_features(manifest, split_manifest, partition="test")
    )
    if set(test_df["partition"].unique()) != {"test"}:
        raise AssertionError("Test partition verification failed!")

    # Evaluate frozen primary /a/ bundle directly via predict_screening() for exact contract parity
    va_test = test_df[test_df["extract_ok"] & (test_df["task_family"] == "vowel_a")].copy()
    va_rec_rows = []
    for rec in va_test.itertuples():
        pred = predict_screening(ROOT / "datsets" / "NeuroVoz" / rec.rel_path, bundle_path=bundle_path)
        va_rec_rows.append(
            {
                "rel_path": rec.rel_path,
                "speaker_id": rec.speaker_id,
                "y": int(rec.y),
                "prob": float(pred["probability"]),
                "pred_label": pred["label"],
                "app_gate_passed": pred["app_gate_passed"],
            }
        )
    va_rec_df = pd.DataFrame(va_rec_rows)
    va_rec_df.to_csv(TABLES_DIR / "final_test_vowel_a_predictions.csv", index=False)
    va_spk_df = va_rec_df.groupby(["speaker_id", "y"], as_index=False)["prob"].mean()

    va_spk_metrics = speaker_bootstrap_summary(
        va_spk_df, prob_col="prob", threshold=t_youden, draws=BOOTSTRAP_DRAWS, seed=SEED
    )
    va_rec_metrics = speaker_bootstrap_summary(
        va_rec_df, prob_col="prob", threshold=t_youden, draws=BOOTSTRAP_DRAWS, seed=SEED
    )

    # Also fit & evaluate best model per secondary core task + 6-task late fusion
    best_map = train_summary["best_model_per_task"]
    eval_rows = [
        {
            "task": "vowel_a_primary",
            "model": primary_model,
            "threshold": t_youden,
            "cv_auroc": train_summary["primary_speaker_metrics"]["auroc"]["value"],
            "cv_bacc": train_summary["primary_speaker_metrics"]["balanced_accuracy"]["value"],
            "test_speakers": len(va_spk_df),
            "test_auroc": va_spk_metrics["auroc"]["value"],
            "test_auroc_lo": va_spk_metrics["auroc"]["ci_low"],
            "test_auroc_hi": va_spk_metrics["auroc"]["ci_high"],
            "test_bacc": va_spk_metrics["balanced_accuracy"]["value"],
            "test_bacc_lo": va_spk_metrics["balanced_accuracy"]["ci_low"],
            "test_bacc_hi": va_spk_metrics["balanced_accuracy"]["ci_high"],
            "test_sens": va_spk_metrics["sensitivity"]["value"],
            "test_spec": va_spk_metrics["specificity"]["value"],
            "test_auprc": va_spk_metrics["auprc"]["value"],
            "test_mcc": va_spk_metrics["mcc"]["value"],
            "test_brier": va_spk_metrics["brier"]["value"],
            "test_ece": va_spk_metrics["ece"]["value"],
        }
    ]

    task_test_spk: dict[str, pd.DataFrame] = {"vowel_a": va_spk_df}
    for tf in ("vowel_e", "vowel_i", "vowel_o", "vowel_u", "ddk", "listen_repeat", "monologue"):
        m_name = str(best_map[tf]["model"])
        th = float(best_map[tf]["threshold_youden"])
        fcols = feature_cols_for_task(tf)
        d_sub = dev_df[dev_df["extract_ok"] & (dev_df["task_family"] == tf)].copy()
        t_sub = test_df[test_df["extract_ok"] & (test_df["task_family"] == tf)].copy()
        art, _, _ = fit_calibrated_model(d_sub, fcols, m_name, inner_seed=SEED + 600)
        t_probs = predict_with_artifact(art, t_sub)
        t_spk = (
            t_sub.assign(prob=t_probs)
            .groupby(["speaker_id", "y"], as_index=False)["prob"]
            .mean()
        )
        task_test_spk[tf] = t_spk
        sm = speaker_bootstrap_summary(
            t_spk, prob_col="prob", threshold=th, draws=BOOTSTRAP_DRAWS, seed=SEED
        )
        cv_sm = best_map[tf]["speaker_metrics"]
        eval_rows.append(
            {
                "task": tf,
                "model": m_name,
                "threshold": th,
                "cv_auroc": cv_sm["auroc"]["value"],
                "cv_bacc": cv_sm["balanced_accuracy"]["value"],
                "test_speakers": len(t_spk),
                "test_auroc": sm["auroc"]["value"],
                "test_auroc_lo": sm["auroc"]["ci_low"],
                "test_auroc_hi": sm["auroc"]["ci_high"],
                "test_bacc": sm["balanced_accuracy"]["value"],
                "test_bacc_lo": sm["balanced_accuracy"]["ci_low"],
                "test_bacc_hi": sm["balanced_accuracy"]["ci_high"],
                "test_sens": sm["sensitivity"]["value"],
                "test_spec": sm["specificity"]["value"],
                "test_auprc": sm["auprc"]["value"],
                "test_mcc": sm["mcc"]["value"],
                "test_brier": sm["brier"]["value"],
                "test_ece": sm["ece"]["value"],
            }
        )

    # 6-task Late Fusion on locked test set
    fus_df = task_test_spk[CORE_FUSION_TASKS[0]].rename(columns={"prob": f"p_{CORE_FUSION_TASKS[0]}"})
    for tf in CORE_FUSION_TASKS[1:]:
        fus_df = fus_df.merge(
            task_test_spk[tf].rename(columns={"prob": f"p_{tf}"}),
            on=["speaker_id", "y"],
            how="outer",
        )
    fus_df["prob"] = fus_df[[f"p_{tf}" for tf in CORE_FUSION_TASKS]].mean(axis=1)
    t_fus = float(train_summary["late_fusion_6tasks"]["threshold_youden"])
    fus_sm = speaker_bootstrap_summary(
        fus_df, prob_col="prob", threshold=t_fus, draws=BOOTSTRAP_DRAWS, seed=SEED
    )
    eval_rows.append(
        {
            "task": "late_fusion_6tasks",
            "model": "mean_best_per_task",
            "threshold": t_fus,
            "cv_auroc": train_summary["late_fusion_6tasks"]["speaker_metrics"]["auroc"]["value"],
            "cv_bacc": train_summary["late_fusion_6tasks"]["speaker_metrics"]["balanced_accuracy"]["value"],
            "test_speakers": len(fus_df),
            "test_auroc": fus_sm["auroc"]["value"],
            "test_auroc_lo": fus_sm["auroc"]["ci_low"],
            "test_auroc_hi": fus_sm["auroc"]["ci_high"],
            "test_bacc": fus_sm["balanced_accuracy"]["value"],
            "test_bacc_lo": fus_sm["balanced_accuracy"]["ci_low"],
            "test_bacc_hi": fus_sm["balanced_accuracy"]["ci_high"],
            "test_sens": fus_sm["sensitivity"]["value"],
            "test_spec": fus_sm["specificity"]["value"],
            "test_auprc": fus_sm["auprc"]["value"],
            "test_mcc": fus_sm["mcc"]["value"],
            "test_brier": fus_sm["brier"]["value"],
            "test_ece": fus_sm["ece"]["value"],
        }
    )

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(TABLES_DIR / "final_test_metrics.csv", index=False)

    # LaTeX table for final test vs nested CV
    LATEX_DIR.mkdir(parents=True, exist_ok=True)
    l_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{One-Shot Locked Test Evaluation ($n=22$ speakers) vs Nested CV.}",
        "\\label{tab:neurovoz_test}",
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "Task & CV AUROC & Test AUROC [95\\% CI] & Test Bal. Acc. & Sens./Spec. \\\\",
        "\\hline",
    ]
    for r in eval_df.itertuples():
        t_clean = r.task.replace("_", "\\_")
        l_lines.append(
            f"{t_clean} & {r.cv_auroc:.3f} & {r.test_auroc:.3f} [{r.test_auroc_lo:.2f}, {r.test_auroc_hi:.2f}] "
            f"& {r.test_bacc:.3f} & {r.test_sens:.2f}/{r.test_spec:.2f} \\\\"
        )
    l_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    (LATEX_DIR / "table_final_test.tex").write_text("\n".join(l_lines) + "\n")

    # Figure 17: Locked Test ROC + Confusion Matrices + CV-vs-Test gap
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    for lbl, df, color in [
        ("Primary /a/", va_spk_df, PALETTE["HC"]),
        ("Listen & Repeat", task_test_spk["listen_repeat"], PALETTE["accent"]),
        ("Late Fusion (6 tasks)", fus_df, PALETTE["PD"]),
    ]:
        fpr, tpr, _ = roc_curve(df["y"], df["prob"])
        auc = roc_auc_score(df["y"], df["prob"])
        axes[0].plot(fpr, tpr, color=color, linewidth=1.8, label=f"{lbl}: {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.6)
    axes[0].set_title("A. Locked Test ROC (n=22 Speakers)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")

    cm = confusion_matrix(
        va_spk_df["y"], (va_spk_df["prob"] >= t_youden).astype(int), labels=[0, 1]
    )
    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Pred HC", "Pred PD"])
    axes[1].set_yticklabels(["True HC", "True PD"])
    axes[1].set_title(f"B. Primary /a/ Test Confusion (t={t_youden:.2f})")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    yp = np.arange(len(eval_df))
    axes[2].scatter(eval_df["cv_auroc"], yp, marker="o", color=PALETTE["HC"], label="Nested CV AUROC")
    axes[2].errorbar(
        eval_df["test_auroc"],
        yp + 0.15,
        xerr=[eval_df["test_auroc"] - eval_df["test_auroc_lo"], eval_df["test_auroc_hi"] - eval_df["test_auroc"]],
        fmt="s",
        color=PALETTE["PD"],
        capsize=3,
        label="Locked Test AUROC (95% CI)",
    )
    axes[2].axvline(0.5, color="#718096", linestyle=":")
    axes[2].set_yticks(yp)
    axes[2].set_yticklabels(eval_df["task"], fontsize=7.5)
    axes[2].invert_yaxis()
    axes[2].set_xlim(0.2, 1.05)
    axes[2].set_xlabel("Speaker-level AUROC")
    axes[2].set_title("C. Nested CV vs Locked Test")
    axes[2].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig17_final_test_evaluation")

    summary = {
        "access_log": access_entry,
        "bundle_sha256": bundle_sha,
        "bundle_model_version": bundle["model_version"],
        "primary_vowel_a_speaker": va_spk_metrics,
        "primary_vowel_a_recording": va_rec_metrics,
        "late_fusion_6tasks_speaker": fus_sm,
        "all_tasks_table": eval_rows,
    }
    (RESULTS_DIR / "final_test_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_final_test(), indent=2))
