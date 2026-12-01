"""Phase 7: Compile master results.json, RESULTS.md, MODEL_CARD.md, and IEEE LaTeX tables."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from neurovoz.constants import (
    DISCLAIMER,
    DOCS_DIR,
    LATEX_DIR,
    MODEL_NAME,
    MODEL_VERSION,
    MODELS_DIR,
    RESULTS_DIR,
    ROOT,
    TABLES_DIR,
)
from neurovoz.features import VOWEL_BRANCH_A_FEATURES


def _fmt_ci(block: dict[str, Any], digits: int = 3) -> str:
    val = float(block["value"])
    lo = float(block["ci_low"])
    hi = float(block["ci_high"])
    return f"{val:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _ppv(sens: float, spec: float, prev: float) -> float:
    tp = sens * prev
    fp = (1.0 - spec) * (1.0 - prev)
    return tp / max(tp + fp, 1e-12)


def generate_reports() -> dict[str, Any]:
    """Assemble results.json, RESULTS.md, MODEL_CARD.md, and remaining LaTeX tables."""
    audit = json.loads((RESULTS_DIR / "audit_summary.json").read_text())
    splits = json.loads((RESULTS_DIR / "split_manifest.json").read_text())
    explore = json.loads((RESULTS_DIR / "explore_summary.json").read_text())
    baselines = json.loads((RESULTS_DIR / "baselines_summary.json").read_text())
    train = json.loads((RESULTS_DIR / "train_summary.json").read_text())
    robust = json.loads((RESULTS_DIR / "robustness_summary.json").read_text())
    final = json.loads((RESULTS_DIR / "final_test_summary.json").read_text())

    base_df = pd.read_csv(TABLES_DIR / "baselines_summary.csv")
    train_df = pd.read_csv(TABLES_DIR / "train_nested_cv_results.csv")
    test_df = pd.read_csv(TABLES_DIR / "final_test_metrics.csv")
    deg_df = pd.read_csv(TABLES_DIR / "robustness_degradation.csv")
    cc_df = pd.read_csv(TABLES_DIR / "robustness_cross_corpus.csv")
    eff_df = pd.read_csv(TABLES_DIR / "explore_feature_effects.csv")

    # Save LaTeX tables for baselines and robustness
    LATEX_DIR.mkdir(parents=True, exist_ok=True)
    b_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Development Baselines and Artifact Check (5$\\times$3 Speaker-Grouped CV).}",
        "\\label{tab:neurovoz_baselines}",
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "Baseline & AUROC [95\\% CI] & Bal. Acc. & Sens. & Spec. \\\\",
        "\\hline",
    ]
    for r in base_df.itertuples():
        lbl = str(r.baseline).replace("_", "\\_")
        b_lines.append(
            f"{lbl} & {r.auroc:.3f} [{r.auroc_lo:.2f}, {r.auroc_hi:.2f}] & {r.balanced_accuracy:.3f} & {r.sensitivity:.2f} & {r.specificity:.2f} \\\\"
        )
    b_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    (LATEX_DIR / "table_baselines.tex").write_text("\n".join(b_lines) + "\n")

    r_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Robustness Under Signal Degradation and Cross-Corpus Transfer (16 kHz).}",
        "\\label{tab:neurovoz_robustness}",
        "\\begin{tabular}{lccc}",
        "\\hline",
        "Condition / Transfer & AUROC [95\\% CI] & Bal. Acc. & Cov. (\\%) \\\\",
        "\\hline",
    ]
    for r in deg_df.itertuples():
        c_lbl = str(r.condition).replace("_", "\\_")
        r_lines.append(
            f"{c_lbl} & {r.auroc:.3f} [{r.auroc_lo:.2f}, {r.auroc_hi:.2f}] & {r.balanced_accuracy:.3f} & {r.coverage_pct:.1f} \\\\"
        )
    r_lines.append("\\hline")
    for r in cc_df.itertuples():
        d_lbl = str(r.direction).replace("->", "$\\rightarrow$").replace("_", "\\_")
        if r.per_corpus_standardization:
            d_lbl += " (non-deploy Z)"
        r_lines.append(
            f"{d_lbl} & {r.auroc:.3f} [{r.auroc_lo:.2f}, {r.auroc_hi:.2f}] & {r.balanced_accuracy:.3f} & -- \\\\"
        )
    r_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    (LATEX_DIR / "table_robustness.tex").write_text("\n".join(r_lines) + "\n")

    master = {
        "disclaimer": DISCLAIMER,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "audit": audit,
        "splits_summary": {
            "seed": splits["seed"],
            "n_verified_speakers": splits["n_verified_speakers"],
            "n_development_speakers": splits["n_development_speakers"],
            "n_test_speakers": splits["n_test_speakers"],
            "development_class_counts": splits["development_class_counts"],
            "test_class_counts": splits["test_class_counts"],
        },
        "explore": explore,
        "baselines": baselines,
        "train": train,
        "robustness": robust,
        "final_test": final,
        "deviations": [
            "Four unverified WAV speaker IDs (0059, 0068, 0069, 0084) lacking metadata rows — including two (0068, 0069) with conflicting HC_ and PD_PATAKA_ prefixes — were quarantined from modeling rather than guessed.",
            "phase9.acoustics.prepare's strict accepts_ah gate rejected 90/196 development /a/ takes (45.9%); primary /a/ models evaluate longest voiced runs (>=0.70 s) via the same phase9.acoustics.measure engine, and strict accepts_ah pass-set performance is reported alongside.",
            "UMAP was omitted to avoid extra heavy dependencies; deterministic PCA and t-SNE were computed instead.",
            "No human browser-recorded HC WAVs exist in the checkout; Phase 5 channel-shift comparison uses the local public Hotdesk sustained /a/ recordings and Italian Elderly HC as non-NeuroVoz microphone references.",
        ],
    }
    (RESULTS_DIR / "results.json").write_text(json.dumps(master, indent=2) + "\n")

    # Compute PPV illustration at realistic screening prevalences from locked test sens/spec
    test_va = final["primary_vowel_a_speaker"]
    t_sens = float(test_va["sensitivity"]["value"])
    t_spec = float(test_va["specificity"]["value"])
    ppv_1pct = _ppv(t_sens, t_spec, 0.01)
    ppv_2pct = _ppv(t_sens, t_spec, 0.02)
    gate_cov = train["vowel_a_app_gate_coverage"]
    gate_rej_pct = 100.0 * (1.0 - gate_cov["passed_recordings"] / max(1, gate_cov["total_extract_ok_recordings"]))

    va_top = eff_df[eff_df["task_family"] == "vowel_a"].head(5)
    va_top_lines = "\n".join(
        f"- `{r.feature}`: Cliff's $\\delta = {r.cliffs_delta:+.3f}$ (95% CI `[{r.ci_low:+.3f}, {r.ci_high:+.3f}]`, BH-FDR $q = {r.q_value:.3g}$)"
        for r in va_top.itertuples()
    )

    age_base_row = base_df[base_df["baseline"] == "age_plus_sex_logreg"].iloc[0]
    maj_base_row = base_df[base_df["baseline"] == "majority_class"].iloc[0]

    train_table_md = "\n".join(
        f"| `{r.task}` | `{r.branch}` | `{r.model}` | {r.n_speakers} | {r.spk_auroc:.3f} [{r.spk_auroc_lo:.2f}, {r.spk_auroc_hi:.2f}] | {r.spk_bacc:.3f} | {r.spk_sens:.3f} | {r.spk_spec:.3f} | {r.spk_auprc:.3f} | {r.spk_mcc:.3f} | {r.spk_brier:.3f} | {r.spk_ece:.3f} |"
        for r in train_df.itertuples()
    )

    test_table_md = "\n".join(
        f"| `{r.task}` | `{r.model}` | {r.threshold:.3f} | {r.cv_auroc:.3f} | {r.test_auroc:.3f} [{r.test_auroc_lo:.2f}, {r.test_auroc_hi:.2f}] | {r.test_bacc:.3f} [{r.test_bacc_lo:.2f}, {r.test_bacc_hi:.2f}] | {r.test_sens:.3f} | {r.test_spec:.3f} | {r.test_brier:.3f} |"
        for r in test_df.itertuples()
    )

    deg_table_md = "\n".join(
        f"| `{r.condition}` | {r.coverage_pct:.1f}% | {r.app_gate_pct:.1f}% | {r.auroc:.3f} [{r.auroc_lo:.2f}, {r.auroc_hi:.2f}] | {r.balanced_accuracy:.3f} | {r.sensitivity:.3f} | {r.specificity:.3f} |"
        for r in deg_df.itertuples()
    )

    cc_table_md = "\n".join(
        f"| {r.direction} | {'Yes (NON-DEPLOYABLE)' if r.per_corpus_standardization else 'No'} | {r.train_speakers} → {r.test_speakers} | {r.auroc:.3f} [{r.auroc_lo:.2f}, {r.auroc_hi:.2f}] | {r.balanced_accuracy:.3f} | {r.sensitivity:.3f} | {r.specificity:.3f} |"
        for r in cc_df.itertuples()
    )

    results_md = f"""# NeuroVoz Parkinson's Speech Screening Study — Complete Results

> **{DISCLAIMER}** NeuroVoz is cross-sectional (PD vs healthy control). All metrics represent statistical discrimination within this cohort and must not be interpreted as clinical diagnosis or progression modeling.

## (i) Data Summary and Confounds

- **Corpus & Version:** NeuroVoz Castilian Spanish speech corpus (`datsets/NeuroVoz/`, Mendes-Laureano et al., *Scientific Data* 11, 1367, 2024; Zenodo `10.5281/zenodo.10777657` / `13647600`, CC BY-NC-ND 4.0).
- **Counts:** `{audit["total_wavs"]}` WAV files across `{audit["total_filename_speaker_ids"]}` filename IDs (`44,100 Hz`, 16-bit mono PCM, `{audit["corrupt_wavs"]}` corrupt, `{audit["duplicate_pcm_rows"]}` duplicate PCM payloads). Metadata files define **`{audit["verified_speakers"]}` verified speakers (`{audit["verified_hc_speakers"]}` HC, `{audit["verified_pd_speakers"]}` PD; `{audit["verified_recordings"]}` WAVs)**. Four unverified IDs (`0059`, `0068`, `0069`, `0084`; `71` WAVs) without metadata — including `0068` & `0069` with conflicting `HC_` and `PD_PATAKA_` filenames — were quarantined.
- **Splits (`seed = 42`):** Locked test set = **22 speakers (11 HC, 11 PD)** stratified by class, sex, and age band; development set = **86 speakers (44 HC, 42 PD)** with repeated **5×3 `StratifiedGroupKFold`**.
- **Major Confounds Identified:**
  - **Age:** PD speakers are +7.1 years older (`71.1 ± 10.7` vs `64.0 ± 10.4` yrs, $p = {audit["age_mw_p"]:.3g}$).
  - **Recording Date:** PD concentrated in early 2016 (`2016-01`–`2017-11`), HC shifted later (`2016-05`–`2018-06`, $p = {audit["date_mw_p"]:.3g}$).
  - **Signal Quality & Task Counts:** Non-voice quality differs slightly (`SNR` $p = {audit["snr_mw_p"]:.3g}$, `duration` $p = {audit["duration_mw_p"]:.3g}$, `silence` $p = {audit["silence_mw_p"]:.3g}$), and repetition-3 vowels (`A3, E3, I3, O3`) are heavily PD-skewed while `FREE` is HC-skewed.

See [DATA_AUDIT.md](DATA_AUDIT.md) and [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

## (ii) Exploratory Findings (Development Speakers Only, n = 86)

- **Top `/a/` feature separations (speaker-level):** `{explore["n_vowel_a_fdr_sig"]}` features survive BH-FDR ($q < 0.05$):
{va_top_lines}
- **Confound survival:** `{explore["n_age_sex_adj_fdr_sig"]}` `/a/` features survive BH-FDR after inside-fold OLS residualization for Age and Sex.
- **Artifact detector:** Non-voice quality features alone yield development `/a/` AUROC = `{explore["artifact_quality_va_auroc"]:.3f}`; adding `recording_date` increases artifact AUROC to `{explore["artifact_quality_date_va_auroc"]:.3f}` (documenting real session-timing separation).
- **Best separating task (Phase 2 LogReg):** `{explore["best_task"]}` (AUROC `{explore["best_task_auroc"]:.3f}` vs `/a/` `{explore["vowel_a_auroc"]:.3f}`).
- **Full findings with 95% CIs and caveats:** See [FINDINGS.md](FINDINGS.md).

## (iii) Baselines and Nested 5×3 CV Training Results

- **Baselines:** Majority class AUROC = `{maj_base_row.auroc:.3f}`; **Age + Sex only (LogReg)** AUROC = **`{age_base_row.auroc:.3f}`** (`[{age_base_row.auroc_lo:.3f}, {age_base_row.auroc_hi:.3f}]`); **500-permutation null** `/a/` LogReg AUROC = `{baselines["perm_auroc_mean"]:.3f} ± {baselines["perm_auroc_sd"]:.3f}` (95th percentile `{baselines["perm_auroc_p95"]:.3f}`, empirical $p = {baselines["perm_auroc_pvalue"]:.4g}$).
- **Primary Task (`/a/`) Best Model:** `{train["primary_best_model"]}` achieved speaker-level nested CV **AUROC = {_fmt_ci(train["primary_speaker_metrics"]["auroc"])}**, **Bal. Acc. = {_fmt_ci(train["primary_speaker_metrics"]["balanced_accuracy"])}**, **Sens. = {_fmt_ci(train["primary_speaker_metrics"]["sensitivity"])}**, **Spec. = {_fmt_ci(train["primary_speaker_metrics"]["specificity"])}** at pre-set Youden threshold $t = {train["primary_threshold_youden"]:.3f}$ (recording-level AUROC = `{train["primary_recording_metrics"]["auroc"]["value"]:.3f}`).
- **Age+Sex Residualized Check (`/a/`):** Inside-fold OLS Age+Sex residualization yielded `/a/` LogReg AUROC = **{_fmt_ci(train["confound_checks"]["age_sex_residualized_vowel_a_auroc"])}**.
- **App Gate Coverage Note:** Strict `phase9.acoustics.prepare` (`accepts_ah`) passed `{train["vowel_a_app_gate_coverage"]["passed_recordings"]}/{train["vowel_a_app_gate_coverage"]["total_extract_ok_recordings"]}` development `/a/` recordings.
- **Multi-task Late Fusion (6 core tasks):** Speaker-level nested CV **AUROC = {_fmt_ci(train["late_fusion_6tasks"]["speaker_metrics"]["auroc"])}**, **Bal. Acc. = {_fmt_ci(train["late_fusion_6tasks"]["speaker_metrics"]["balanced_accuracy"])}**.

### Full Nested-CV Results Table (Development, Speaker-Level Primary)

| Task | Branch | Model | Speakers | AUROC [95% CI] | Bal. Acc. | Sens. | Spec. | AUPRC | MCC | Brier | ECE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{train_table_md}

## (iv) One-Shot Locked Test Results (n = 22 Speakers: 11 HC, 11 PD)

- **Access audit:** Logged once in `results/neurovoz/final_test_access.log` at `{final["access_log"]["timestamp_utc"]}` (git `{final["access_log"]["git_hash"][:10]}`).
- **Primary `/a/` Frozen Artifact (`{MODEL_NAME}` / `{final["bundle_model_version"]}`):** Evaluated via `predict_screening()` at pre-set threshold $t = {train["primary_threshold_youden"]:.3f}$:
  - **Speaker-level (primary):** **AUROC = {_fmt_ci(test_va["auroc"])}**, **Bal. Acc. = {_fmt_ci(test_va["balanced_accuracy"])}**, **Sens. = {_fmt_ci(test_va["sensitivity"])}**, **Spec. = {_fmt_ci(test_va["specificity"])}**, **AUPRC = {_fmt_ci(test_va["auprc"])}**, **MCC = {_fmt_ci(test_va["mcc"])}**, **Brier = {test_va["brier"]["value"]:.3f}**, **ECE = {test_va["ece"]["value"]:.3f}**.
  - **Recording-level (secondary):** AUROC = `{final["primary_vowel_a_recording"]["auroc"]["value"]:.3f}`, Bal. Acc. = `{final["primary_vowel_a_recording"]["balanced_accuracy"]["value"]:.3f}`.
- **6-Task Late Fusion (locked test):** **AUROC = {_fmt_ci(final["late_fusion_6tasks_speaker"]["auroc"])}**, **Bal. Acc. = {_fmt_ci(final["late_fusion_6tasks_speaker"]["balanced_accuracy"])}**.

| Task | Model | Preset Threshold | Nested CV AUROC | Locked Test AUROC [95% CI] | Locked Test Bal. Acc. [95% CI] | Test Sens. | Test Spec. | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{test_table_md}

## (v) Robustness and Cross-Corpus Generalisation

### Signal Degradation (Development `/a/`, Held-out Folds)

| Condition | Coverage | Strict App `/a/` Gate | AUROC [95% CI] | Bal. Acc. | Sens. | Spec. |
|---|---:|---:|---:|---:|---:|---:|
{deg_table_md}

### Cross-Corpus Transfer (Harmonized 16 kHz Sustained `/a/`: NeuroVoz vs Italian)

| Transfer Direction | Per-Corpus Z | Speakers (Tr → Te) | AUROC [95% CI] | Bal. Acc. | Sens. | Spec. |
|---|---|---:|---:|---:|---:|---:|
{cc_table_md}

- **Browser channel-shift note:** {robust["browser_hc_note"]}

## (vi) Limitations and Real-World PPV Caveat

1. **ON-medication state:** 51/53 PD participants were recorded ON dopaminergic medication; performance on unmedicated early-stage speakers is unknown.
2. **Sample size & single site/language:** 108 Castilian Spanish speakers at one clinical site; the locked test set has only 22 speakers (wide bootstrap CIs).
3. **Balanced cohort vs screening prevalence:** NeuroVoz is ~50% PD. At the locked `/a/` test sensitivity (`{t_sens:.3f}`) and specificity (`{t_spec:.3f}`), Bayes' theorem implies a Positive Predictive Value (PPV) of only **`{ppv_1pct:.1%}`** at 1% general-population prevalence (or **`{ppv_2pct:.1%}`** at 2% older-adult prevalence), meaning most positives in mass screening would be false alarms.
4. **Confounding & channel shift:** Age (+7.1 yr PD shift), session recording dates, microphone/room differences, and strict app vowel-gate rejection on Spanish `/a/` (`{gate_rej_pct:.1f}%` rejected by `accepts_ah`) limit out-of-the-box deployment without prospective calibration.
5. **No progression or clinical diagnosis:** Cross-sectional only; cannot predict UPDRS or diagnose Parkinson's disease.
"""
    (DOCS_DIR / "RESULTS.md").write_text(results_md)
    (ROOT / "docs" / "NEUROVOZ_REPORT.md").write_text(results_md)

    model_card = f"""# Model Card: {MODEL_NAME} (`{MODEL_VERSION}`)

> **{DISCLAIMER}**

## Model Details
- **Model Name:** `{MODEL_NAME}`
- **Runtime Artifact (Pure NumPy / Streamlit Cloud):** `models/neurovoz/MaxAccuVocal.json` (`neurovoz-linear-json-v1`, serialized losslessly from frozen `neurovoz_screening_v1.joblib`)
- **Frozen Research Bundle:** `models/neurovoz/MaxAccuVocal.joblib` (`models/neurovoz/neurovoz_screening_v1.joblib`, SHA-256: `{final["bundle_sha256"]}`)
- **Algorithm:** `{train["primary_best_model"]}` over {len(VOWEL_BRANCH_A_FEATURES)} shared Branch A handcrafted acoustic features (`phase9.acoustics` jitter/shimmer/HNR/NHR + F0, CPPS, F1–F3, MFCC 1–13 + deltas, 0–8 kHz spectral centroid/rolloff/flux), standardized and Platt-calibrated inside development CV.
- **Inference API & App Wiring:** `neurovoz.inference.predict_screening(audio_path)` and `neurovoz.inference.classify_sample(sample)` (available in `streamlit_app.py` and `phase9/ui/workspace.html` under Research model -> `MaxAccuVocal · Castilian Spanish NeuroVoz`, with zero runtime dependency on `joblib`, `scikit-learn`, `pandas`, or `lightgbm`).
- **Pre-set Threshold:** `{train["primary_threshold_youden"]:.4f}` (development Youden's J optimum).

## Intended Use & Out-of-Scope
- **Intended Use:** Offline academic research benchmarking on Castilian Spanish sustained `/a/` recordings.
- **Out-of-Scope:** Clinical diagnosis, patient triage, treatment monitoring, disease severity (UPDRS/H-Y) estimation, progression tracking, or deployment as a medical device.

## Training & Evaluation Data
- **Corpus:** NeuroVoz (`datsets/NeuroVoz/`, Mendes-Laureano et al. 2024; Zenodo `10.5281/zenodo.10777657` / `13647600`, CC BY-NC-ND 4.0).
- **Split:** 86 verified development speakers (44 HC, 42 PD) for nested 5×3 CV and final refit; 22 locked test speakers (11 HC, 11 PD) accessed once. Four unverified IDs (`0059`, `0068`, `0069`, `0084`) excluded.

## Performance Summary (Speaker-Level)
- **Development Nested 5×3 CV (`/a/`):** AUROC {_fmt_ci(train["primary_speaker_metrics"]["auroc"])}, Bal. Acc. {_fmt_ci(train["primary_speaker_metrics"]["balanced_accuracy"])}, Brier {train["primary_speaker_metrics"]["brier"]["value"]:.3f}, ECE {train["primary_speaker_metrics"]["ece"]["value"]:.3f}.
- **One-Shot Locked Test (`/a/`, n=22):** AUROC {_fmt_ci(test_va["auroc"])}, Bal. Acc. {_fmt_ci(test_va["balanced_accuracy"])}, Sens. {_fmt_ci(test_va["sensitivity"])}, Spec. {_fmt_ci(test_va["specificity"])}, Brier {test_va["brier"]["value"]:.3f}, ECE {test_va["ece"]["value"]:.3f}.
- **Age+Sex Baseline (Dev):** AUROC {age_base_row.auroc:.3f}; **Age+Sex-residualized `/a/` CV:** AUROC {_fmt_ci(train["confound_checks"]["age_sex_residualized_vowel_a_auroc"])}.

## Robustness, Cross-Corpus, & Key Limitations
- Degrades under heavy additive noise (5–10 dB SNR) and lossy compression; see `results/neurovoz/tables/robustness_degradation.csv`.
- Cross-corpus transfer (`NeuroVoz <-> Italian`) drops relative to within-corpus CV due to recording channel, microphone, and language/cohort shift (`results/neurovoz/tables/robustness_cross_corpus.csv`).
- **Known Limitations:** PD cohort predominantly ON medication (51/53); age (+7.1 yr) and recording-date confounds; balanced 50/50 cohort inflates PPV compared to real-world screening prevalence (1–2% prevalence yields PPV {ppv_1pct:.1%}–{ppv_2pct:.1%}); strict app `/a/` gate (`accepts_ah`) rejects {gate_rej_pct:.1f}% of development NeuroVoz `/a/` takes.
"""
    (DOCS_DIR / "MODEL_CARD.md").write_text(model_card)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "MODEL_CARD.md").write_text(model_card)
    return master


if __name__ == "__main__":
    out = generate_reports()
    print("Generated results.json, RESULTS.md, MODEL_CARD.md, and LaTeX tables.")
    print("Primary test AUROC:", out["final_test"]["primary_vowel_a_speaker"]["auroc"])
