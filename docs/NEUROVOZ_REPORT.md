# NeuroVoz Parkinson's Speech Screening Study — Complete Results

> **Research screening prototype, not a medical device.** NeuroVoz is cross-sectional (PD vs healthy control). All metrics represent statistical discrimination within this cohort and must not be interpreted as clinical diagnosis or progression modeling.

## (i) Data Summary and Confounds

- **Corpus & Version:** NeuroVoz Castilian Spanish speech corpus (`datsets/NeuroVoz/`, Mendes-Laureano et al., *Scientific Data* 11, 1367, 2024; Zenodo `10.5281/zenodo.10777657` / `13647600`, CC BY-NC-ND 4.0).
- **Counts:** `2976` WAV files across `112` filename IDs (`44,100 Hz`, 16-bit mono PCM, `0` corrupt, `0` duplicate PCM payloads). Metadata files define **`108` verified speakers (`55` HC, `53` PD; `2905` WAVs)**. Four unverified IDs (`0059`, `0068`, `0069`, `0084`; `71` WAVs) without metadata — including `0068` & `0069` with conflicting `HC_` and `PD_PATAKA_` filenames — were quarantined.
- **Splits (`seed = 42`):** Locked test set = **22 speakers (11 HC, 11 PD)** stratified by class, sex, and age band; development set = **86 speakers (44 HC, 42 PD)** with repeated **5×3 `StratifiedGroupKFold`**.
- **Major Confounds Identified:**
  - **Age:** PD speakers are +7.1 years older (`71.1 ± 10.7` vs `64.0 ± 10.4` yrs, $p = 0.00046$).
  - **Recording Date:** PD concentrated in early 2016 (`2016-01`–`2017-11`), HC shifted later (`2016-05`–`2018-06`, $p = 1.91e-11$).
  - **Signal Quality & Task Counts:** Non-voice quality differs slightly (`SNR` $p = 0.000281$, `duration` $p = 4.07e-09$, `silence` $p = 4.82e-07$), and repetition-3 vowels (`A3, E3, I3, O3`) are heavily PD-skewed while `FREE` is HC-skewed.

See [DATA_AUDIT.md](DATA_AUDIT.md) and [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

## (ii) Exploratory Findings (Development Speakers Only, n = 86)

- **Top `/a/` feature separations (speaker-level):** `25` features survive BH-FDR ($q < 0.05$):
- `mfcc_8_std`: Cliff's $\delta = +0.569$ (95% CI `[+0.369, +0.750]`, BH-FDR $q = 0.000532$)
- `mfcc_9_std`: Cliff's $\delta = +0.529$ (95% CI `[+0.308, +0.716]`, BH-FDR $q = 0.00113$)
- `dmfcc_1_std`: Cliff's $\delta = +0.494$ (95% CI `[+0.266, +0.707]`, BH-FDR $q = 0.00202$)
- `dmfcc_7_std`: Cliff's $\delta = +0.491$ (95% CI `[+0.271, +0.692]`, BH-FDR $q = 0.00202$)
- `dmfcc_8_std`: Cliff's $\delta = +0.456$ (95% CI `[+0.232, +0.661]`, BH-FDR $q = 0.0041$)
- **Confound survival:** `13` `/a/` features survive BH-FDR after inside-fold OLS residualization for Age and Sex.
- **Artifact detector:** Non-voice quality features alone yield development `/a/` AUROC = `0.740`; adding `recording_date` increases artifact AUROC to `0.877` (documenting real session-timing separation).
- **Best separating task (Phase 2 LogReg):** `ddk` (AUROC `0.901` vs `/a/` `0.701`).
- **Full findings with 95% CIs and caveats:** See [FINDINGS.md](FINDINGS.md).

## (iii) Baselines and Nested 5×3 CV Training Results

- **Baselines:** Majority class AUROC = `0.500`; **Age + Sex only (LogReg)** AUROC = **`0.637`** (`[0.512, 0.750]`); **500-permutation null** `/a/` LogReg AUROC = `0.492 ± 0.088` (95th percentile `0.641`, empirical $p = 0.00998$).
- **Primary Task (`/a/`) Best Model:** `svm_linear` achieved speaker-level nested CV **AUROC = 0.737 [0.624, 0.841]**, **Bal. Acc. = 0.714 [0.618, 0.807]**, **Sens. = 0.610 [0.463, 0.756]**, **Spec. = 0.818 [0.705, 0.932]** at pre-set Youden threshold $t = 0.564$ (recording-level AUROC = `0.729`).
- **Age+Sex Residualized Check (`/a/`):** Inside-fold OLS Age+Sex residualization yielded `/a/` LogReg AUROC = **0.708 [0.591, 0.817]**.
- **App Gate Coverage Note:** Strict `phase9.acoustics.prepare` (`accepts_ah`) passed `106/195` development `/a/` recordings.
- **Multi-task Late Fusion (6 core tasks):** Speaker-level nested CV **AUROC = 0.885 [0.807, 0.950]**, **Bal. Acc. = 0.812 [0.720, 0.894]**.

### Full Nested-CV Results Table (Development, Speaker-Level Primary)

| Task | Branch | Model | Speakers | AUROC [95% CI] | Bal. Acc. | Sens. | Spec. | AUPRC | MCC | Brier | ECE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vowel_a` | `branch_a` | `logreg_l2` | 85 | 0.737 [0.62, 0.84] | 0.720 | 0.780 | 0.659 | 0.699 | 0.442 | 0.208 | 0.074 |
| `vowel_a` | `branch_a` | `svm_linear` | 85 | 0.737 [0.62, 0.84] | 0.714 | 0.610 | 0.818 | 0.698 | 0.439 | 0.207 | 0.092 |
| `vowel_a` | `branch_a` | `svm_rbf` | 85 | 0.696 [0.58, 0.81] | 0.743 | 0.780 | 0.705 | 0.595 | 0.486 | 0.217 | 0.134 |
| `vowel_a` | `branch_a` | `rf` | 85 | 0.725 [0.61, 0.84] | 0.702 | 0.927 | 0.477 | 0.635 | 0.449 | 0.213 | 0.083 |
| `vowel_a` | `branch_a` | `lgbm` | 85 | 0.709 [0.59, 0.82] | 0.713 | 0.902 | 0.523 | 0.610 | 0.456 | 0.223 | 0.125 |
| `vowel_e` | `branch_a` | `logreg_l2` | 85 | 0.723 [0.60, 0.83] | 0.701 | 0.561 | 0.841 | 0.709 | 0.420 | 0.220 | 0.094 |
| `vowel_e` | `branch_a` | `svm_linear` | 85 | 0.721 [0.60, 0.83] | 0.727 | 0.659 | 0.795 | 0.678 | 0.459 | 0.220 | 0.110 |
| `vowel_e` | `branch_a` | `svm_rbf` | 85 | 0.735 [0.61, 0.84] | 0.727 | 0.659 | 0.795 | 0.673 | 0.459 | 0.214 | 0.127 |
| `vowel_e` | `branch_a` | `rf` | 85 | 0.683 [0.56, 0.80] | 0.692 | 0.634 | 0.750 | 0.643 | 0.387 | 0.225 | 0.082 |
| `vowel_e` | `branch_a` | `lgbm` | 85 | 0.662 [0.54, 0.78] | 0.685 | 0.756 | 0.614 | 0.636 | 0.373 | 0.233 | 0.057 |
| `vowel_i` | `branch_a` | `logreg_l2` | 85 | 0.755 [0.64, 0.85] | 0.746 | 0.878 | 0.614 | 0.722 | 0.507 | 0.200 | 0.126 |
| `vowel_i` | `branch_a` | `svm_linear` | 85 | 0.764 [0.65, 0.86] | 0.747 | 0.902 | 0.591 | 0.734 | 0.516 | 0.199 | 0.153 |
| `vowel_i` | `branch_a` | `svm_rbf` | 85 | 0.759 [0.65, 0.85] | 0.742 | 0.756 | 0.727 | 0.737 | 0.483 | 0.198 | 0.063 |
| `vowel_i` | `branch_a` | `rf` | 85 | 0.789 [0.68, 0.89] | 0.791 | 0.878 | 0.705 | 0.739 | 0.589 | 0.188 | 0.104 |
| `vowel_i` | `branch_a` | `lgbm` | 85 | 0.775 [0.66, 0.87] | 0.751 | 0.707 | 0.795 | 0.693 | 0.505 | 0.191 | 0.113 |
| `vowel_o` | `branch_a` | `logreg_l2` | 85 | 0.768 [0.66, 0.86] | 0.750 | 0.659 | 0.841 | 0.755 | 0.509 | 0.196 | 0.074 |
| `vowel_o` | `branch_a` | `svm_linear` | 85 | 0.771 [0.66, 0.87] | 0.738 | 0.659 | 0.818 | 0.765 | 0.484 | 0.200 | 0.084 |
| `vowel_o` | `branch_a` | `svm_rbf` | 85 | 0.760 [0.65, 0.86] | 0.740 | 0.707 | 0.773 | 0.739 | 0.481 | 0.200 | 0.082 |
| `vowel_o` | `branch_a` | `rf` | 85 | 0.748 [0.63, 0.84] | 0.700 | 0.878 | 0.523 | 0.729 | 0.426 | 0.205 | 0.077 |
| `vowel_o` | `branch_a` | `lgbm` | 85 | 0.750 [0.64, 0.84] | 0.702 | 0.585 | 0.818 | 0.711 | 0.416 | 0.210 | 0.087 |
| `vowel_u` | `branch_a` | `logreg_l2` | 83 | 0.755 [0.64, 0.86] | 0.787 | 0.846 | 0.727 | 0.690 | 0.574 | 0.205 | 0.171 |
| `vowel_u` | `branch_a` | `svm_linear` | 83 | 0.765 [0.65, 0.87] | 0.774 | 0.821 | 0.727 | 0.704 | 0.548 | 0.204 | 0.159 |
| `vowel_u` | `branch_a` | `svm_rbf` | 83 | 0.754 [0.64, 0.86] | 0.744 | 0.897 | 0.591 | 0.720 | 0.507 | 0.200 | 0.119 |
| `vowel_u` | `branch_a` | `rf` | 83 | 0.755 [0.64, 0.86] | 0.754 | 0.872 | 0.636 | 0.702 | 0.518 | 0.201 | 0.137 |
| `vowel_u` | `branch_a` | `lgbm` | 83 | 0.712 [0.59, 0.81] | 0.696 | 0.846 | 0.545 | 0.655 | 0.407 | 0.219 | 0.085 |
| `ddk` | `branch_a` | `logreg_l2` | 79 | 0.903 [0.83, 0.96] | 0.834 | 0.744 | 0.925 | 0.915 | 0.681 | 0.129 | 0.074 |
| `ddk` | `branch_a` | `svm_linear` | 79 | 0.880 [0.80, 0.94] | 0.835 | 0.821 | 0.850 | 0.892 | 0.671 | 0.140 | 0.117 |
| `ddk` | `branch_a` | `svm_rbf` | 79 | 0.899 [0.83, 0.96] | 0.834 | 0.744 | 0.925 | 0.913 | 0.681 | 0.136 | 0.101 |
| `ddk` | `branch_a` | `rf` | 79 | 0.855 [0.76, 0.93] | 0.812 | 0.923 | 0.700 | 0.849 | 0.638 | 0.151 | 0.068 |
| `ddk` | `branch_a` | `lgbm` | 79 | 0.837 [0.74, 0.92] | 0.810 | 0.795 | 0.825 | 0.838 | 0.620 | 0.161 | 0.080 |
| `listen_repeat` | `branch_a` | `logreg_l2` | 85 | 0.868 [0.78, 0.94] | 0.810 | 0.756 | 0.864 | 0.887 | 0.625 | 0.162 | 0.142 |
| `listen_repeat` | `branch_a` | `svm_linear` | 85 | 0.874 [0.79, 0.94] | 0.821 | 0.756 | 0.886 | 0.892 | 0.650 | 0.157 | 0.132 |
| `listen_repeat` | `branch_a` | `svm_rbf` | 85 | 0.873 [0.79, 0.94] | 0.821 | 0.756 | 0.886 | 0.872 | 0.650 | 0.155 | 0.108 |
| `listen_repeat` | `branch_a` | `rf` | 85 | 0.886 [0.81, 0.95] | 0.837 | 0.878 | 0.795 | 0.889 | 0.674 | 0.154 | 0.151 |
| `listen_repeat` | `branch_a` | `lgbm` | 85 | 0.844 [0.75, 0.92] | 0.810 | 0.756 | 0.864 | 0.833 | 0.625 | 0.169 | 0.114 |
| `monologue` | `branch_a` | `logreg_l2` | 58 | 0.783 [0.62, 0.92] | 0.768 | 0.750 | 0.786 | 0.682 | 0.498 | 0.182 | 0.205 |
| `monologue` | `branch_a` | `svm_linear` | 58 | 0.778 [0.62, 0.91] | 0.768 | 0.750 | 0.786 | 0.685 | 0.498 | 0.178 | 0.198 |
| `monologue` | `branch_a` | `svm_rbf` | 58 | 0.821 [0.68, 0.93] | 0.777 | 0.625 | 0.929 | 0.678 | 0.593 | 0.177 | 0.186 |
| `monologue` | `branch_a` | `rf` | 58 | 0.818 [0.68, 0.93] | 0.780 | 0.750 | 0.810 | 0.700 | 0.526 | 0.182 | 0.198 |
| `monologue` | `branch_a` | `lgbm` | 58 | 0.711 [0.55, 0.84] | 0.716 | 0.812 | 0.619 | 0.556 | 0.386 | 0.215 | 0.217 |
| `vowel_a_app_gate_only` | `branch_a` | `svm_linear` | 56 | 0.695 [0.55, 0.83] | 0.708 | 0.667 | 0.750 | 0.593 | 0.417 | 0.236 | 0.199 |
| `late_fusion_6tasks` | `branch_a_fusion` | `mean_best_per_task` | 85 | 0.885 [0.81, 0.95] | 0.812 | 0.829 | 0.795 | 0.869 | 0.624 | 0.164 | 0.143 |
| `vowel_a` | `branch_b_wavlm` | `logreg_l2` | 85 | 0.702 [0.59, 0.80] | 0.695 | 0.732 | 0.659 | 0.673 | 0.391 | 0.226 | 0.091 |
| `ddk` | `branch_b_wavlm` | `logreg_l2` | 79 | 0.833 [0.73, 0.92] | 0.771 | 0.667 | 0.875 | 0.865 | 0.555 | 0.164 | 0.084 |
| `listen_repeat` | `branch_b_wavlm` | `logreg_l2` | 85 | 0.960 [0.92, 0.99] | 0.904 | 0.854 | 0.955 | 0.957 | 0.815 | 0.087 | 0.119 |

## (iv) One-Shot Locked Test Results (n = 22 Speakers: 11 HC, 11 PD)

- **Access audit:** Logged once in `results/neurovoz/final_test_access.log` at `2026-12-01T17:44:53.101968+00:00` (git `1df6c811de`).
- **Primary `/a/` Frozen Artifact (`MaxAccuVocal` / `neurovoz-screening-v1.0.0`):** Evaluated via `predict_screening()` at pre-set threshold $t = 0.564$:
  - **Speaker-level (primary):** **AUROC = 0.686 [0.471, 0.893]**, **Bal. Acc. = 0.636 [0.455, 0.818]**, **Sens. = 0.545 [0.273, 0.818]**, **Spec. = 0.727 [0.455, 1.000]**, **AUPRC = 0.722 [0.553, 0.916]**, **MCC = 0.277 [-0.098, 0.683]**, **Brier = 0.219**, **ECE = 0.145**.
  - **Recording-level (secondary):** AUROC = `0.663`, Bal. Acc. = `0.586`.
- **6-Task Late Fusion (locked test):** **AUROC = 0.926 [0.752, 1.000]**, **Bal. Acc. = 0.909 [0.773, 1.000]**.

| Task | Model | Preset Threshold | Nested CV AUROC | Locked Test AUROC [95% CI] | Locked Test Bal. Acc. [95% CI] | Test Sens. | Test Spec. | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `vowel_a_primary` | `svm_linear` | 0.564 | 0.737 | 0.686 [0.47, 0.89] | 0.636 [0.45, 0.82] | 0.545 | 0.727 | 0.219 |
| `vowel_e` | `svm_rbf` | 0.558 | 0.735 | 0.655 [0.40, 0.88] | 0.573 [0.38, 0.77] | 0.600 | 0.545 | 0.232 |
| `vowel_i` | `rf` | 0.459 | 0.789 | 0.802 [0.58, 0.97] | 0.636 [0.45, 0.82] | 0.818 | 0.455 | 0.191 |
| `vowel_o` | `svm_linear` | 0.549 | 0.771 | 0.736 [0.50, 0.93] | 0.682 [0.50, 0.86] | 0.545 | 0.818 | 0.203 |
| `vowel_u` | `svm_linear` | 0.497 | 0.765 | 0.750 [0.50, 0.94] | 0.642 [0.47, 0.81] | 0.375 | 0.909 | 0.208 |
| `ddk` | `logreg_l2` | 0.619 | 0.903 | 0.930 [0.80, 1.00] | 0.800 [0.60, 0.95] | 0.700 | 0.900 | 0.115 |
| `listen_repeat` | `rf` | 0.463 | 0.886 | 0.942 [0.83, 1.00] | 0.864 [0.68, 1.00] | 0.818 | 0.909 | 0.139 |
| `monologue` | `svm_rbf` | 0.693 | 0.821 | 0.905 [0.68, 1.00] | 0.817 [0.62, 1.00] | 0.857 | 0.778 | 0.141 |
| `late_fusion_6tasks` | `mean_best_per_task` | 0.478 | 0.885 | 0.926 [0.75, 1.00] | 0.909 [0.77, 1.00] | 0.909 | 0.909 | 0.162 |

## (v) Robustness and Cross-Corpus Generalisation

### Signal Degradation (Development `/a/`, Held-out Folds)

| Condition | Coverage | Strict App `/a/` Gate | AUROC [95% CI] | Bal. Acc. | Sens. | Spec. |
|---|---:|---:|---:|---:|---:|---:|
| `clean` | 100.0% | 54.4% | 0.800 [0.70, 0.89] | 0.745 | 0.854 | 0.636 |
| `resample_16k` | 100.0% | 54.4% | 0.799 [0.70, 0.89] | 0.745 | 0.854 | 0.636 |
| `noise_snr_20db` | 100.0% | 40.5% | 0.739 [0.63, 0.84] | 0.614 | 0.341 | 0.886 |
| `noise_snr_10db` | 100.0% | 26.7% | 0.665 [0.53, 0.78] | 0.576 | 0.220 | 0.932 |
| `noise_snr_5db` | 99.0% | 12.3% | 0.645 [0.52, 0.76] | 0.589 | 0.268 | 0.909 |
| `codec_opus_24k` | 99.0% | 51.3% | 0.771 [0.67, 0.87] | 0.613 | 0.976 | 0.250 |
| `codec_mp3_64k` | 100.0% | 51.8% | 0.761 [0.65, 0.86] | 0.690 | 0.902 | 0.477 |
| `gain_-12db` | 74.9% | 45.6% | 0.811 [0.71, 0.90] | 0.714 | 0.812 | 0.615 |
| `gain_+6db` | 100.0% | 54.4% | 0.801 [0.70, 0.90] | 0.745 | 0.854 | 0.636 |
| `short_silences` | 99.5% | 53.8% | 0.771 [0.67, 0.87] | 0.674 | 0.780 | 0.568 |

### Cross-Corpus Transfer (Harmonized 16 kHz Sustained `/a/`: NeuroVoz vs Italian)

| Transfer Direction | Per-Corpus Z | Speakers (Tr → Te) | AUROC [95% CI] | Bal. Acc. | Sens. | Spec. |
|---|---|---:|---:|---:|---:|---:|
| NeuroVoz -> Italian (Elderly HC vs PD) | No | 85 → 46 | 0.138 [0.03, 0.27] | 0.294 | 0.542 | 0.045 |
| Italian (Elderly HC vs PD) -> NeuroVoz | No | 46 → 85 | 0.482 [0.36, 0.61] | 0.411 | 0.732 | 0.091 |
| NeuroVoz -> Italian (Elderly HC vs PD) | Yes (NON-DEPLOYABLE) | 85 → 46 | 0.127 [0.02, 0.25] | 0.176 | 0.125 | 0.227 |
| Italian (Elderly HC vs PD) -> NeuroVoz | Yes (NON-DEPLOYABLE) | 46 → 85 | 0.413 [0.29, 0.54] | 0.427 | 0.512 | 0.341 |

- **Browser channel-shift note:** No human browser-recorded HC WAVs exist in checkout; used public Hotdesk sustained /a/ and Italian Elderly HC for 16 kHz channel-shift reference.

## (vi) Limitations and Real-World PPV Caveat

1. **ON-medication state:** 51/53 PD participants were recorded ON dopaminergic medication; performance on unmedicated early-stage speakers is unknown.
2. **Sample size & single site/language:** 108 Castilian Spanish speakers at one clinical site; the locked test set has only 22 speakers (wide bootstrap CIs).
3. **Balanced cohort vs screening prevalence:** NeuroVoz is ~50% PD. At the locked `/a/` test sensitivity (`0.545`) and specificity (`0.727`), Bayes' theorem implies a Positive Predictive Value (PPV) of only **`2.0%`** at 1% general-population prevalence (or **`3.9%`** at 2% older-adult prevalence), meaning most positives in mass screening would be false alarms.
4. **Confounding & channel shift:** Age (+7.1 yr PD shift), session recording dates, microphone/room differences, and strict app vowel-gate rejection on Spanish `/a/` (`45.6%` rejected by `accepts_ah`) limit out-of-the-box deployment without prospective calibration.
5. **No progression or clinical diagnosis:** Cross-sectional only; cannot predict UPDRS or diagnose Parkinson's disease.
