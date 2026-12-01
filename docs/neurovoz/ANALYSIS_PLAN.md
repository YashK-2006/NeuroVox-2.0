# NeuroVoz Screening Analysis Plan (Pre-Registered Before Model Comparison)

> **Device & Scope Disclaimer:** This study evaluates a **research screening prototype, not a medical device.** NeuroVoz is cross-sectional (PD vs healthy control). All results represent cohort-level associations and do not support clinical diagnosis or disease-progression claims.

## 1. Cohort & Eligibility
- **Source:** Local NeuroVoz corpus under `datsets/NeuroVoz/` (2,976 WAV files; 44.1 kHz, 16-bit mono PCM; zero corrupt files; zero duplicate payloads).
- **Verified Cohort:** 108 metadata-verified speakers (**55 HC, 53 PD; 2,905 WAVs**), matching Mendes-Laureano et al. (*Scientific Data* 11, 1367, 2024).
- **Excluded / Quarantined:** Four unverified speaker IDs (`0059`, `0068`, `0069`, `0084`; 71 WAVs) absent from metadata CSVs, including two (`0068`, `0069`) with conflicting `HC_` vs `PD_PATAKA_` filenames.
- **Forbidden Fields:** `UPDRS scale`, `H-Y Stadium`, `Time Disease (years)`, `Medication`, and `Date` are never passed as features or targets in any screening model.

## 2. Tasks & Hierarchy
- **Primary Task:** Sustained vowel `/a/` (`A1`, `A2`, `A3`), matching the NeuroVox web application's sustained `/a/` workflow.
  - Primary segment extraction uses `phase9.acoustics.decode` and `phase9.acoustics.prepare` / `measure` (`longest voiced run >= 0.70 s`, centered `<= 3.0 s`). If `accepts_ah` rejects Spanish `/a/` takes, we track strict app-gate pass rate and evaluate both (a) app-gate-accepted takes and (b) longest-voiced-run `/a/` takes (reporting coverage transparently).
- **Secondary Tasks (trained & reported separately):**
  - Individual sustained vowels `/e/` (`E1–E3`), `/i/` (`I1–I3`), `/o/` (`O1–O3`), `/u/` (`U1–U3`)
  - Diadochokinetic task `/pa-ta-ka/` (`PATAKA`)
  - 16 listen-and-repeat sentences (`listen_repeat`)
  - Spontaneous monologue (`FREE`, sensitivity note: 51 HC vs 23 PD)
  - Speaker-level late fusion (mean of available per-task out-of-fold speaker probabilities across `/a/`, other vowels, DDK, and listen-and-repeat)

## 3. Split Design & Zero-Leakage Protocol
- **Fixed Master Seed:** `42`.
- **Locked Final Test Set (~20%):** 22 speakers (11 HC, 11 PD), stratified by `(class, sex, age_band)` where `age_band` bins verified ages at `<68` vs `>=68` (plus `"unknown"` for the 2 HC speakers missing age). Saved once in `results/neurovoz/split_manifest.json` and **locked** until Phase 6 one-shot evaluation (single access logged with timestamp and git commit hash).
- **Development Set (~80%):** 86 speakers (44 HC, 42 PD).
- **Outer Cross-Validation:** Repeated speaker-grouped stratified CV: **5 folds × 3 repeats** (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42+r)` for `r in {0, 1, 2}` over speaker-level development IDs; all recordings of a speaker remain together).
- **Inner Cross-Validation:** `StratifiedGroupKFold(n_splits=5, shuffle=True)` inside each outer training fold for hyperparameter selection and Platt (sigmoid) probability calibration.

## 4. Feature Branches
- **Branch A (Deployable Handcrafted):**
  - Core shared app features via `phase9.acoustics.measure` (`Jitter`, `Jitter (absolute)`, `Jitter (RAP)`, `Jitter (PPQ5)`, `Shimmer`, `Shimmer (dB)`, `Shimmer (APQ3)`, `Shimmer (APQ5)`, `Shimmer (APQ11)`, `HNR`, `NHR`; `DDP` and `DDA` retained in raw audit/app-parity check and omitted from multivariate models due to exact collinearity `3*RAP` / `3*APQ3`).
  - Plus extracted on the **exact same selected segment**: `F0` (mean, SD, range, median, IQR in semitones), `CPPS`, formants `F1–F3` (median & SD across voiced frames), `MFCC 1–13` + `ΔMFCC 1–13` (mean & SD), and spectral `centroid`, `rolloff (85%)`, `flux` (mean & SD).
  - For DDK & connected-speech tasks, additionally extract task-domain rhythm/prosody measures: syllable rate, inter-syllable interval CV, voiced fraction, pause ratio, pause rate, mean/SD pause duration, intensity IQR.
- **Branch B (Comparison Only, Non-Deployable):**
  - Frozen `microsoft/wavlm-base` (`768`-dim valid-frame mean-pooled embeddings at 16 kHz) with `StandardScaler` + L2 `LogisticRegression`.

## 5. Models, Hyperparameter Grids, & Preprocessing
All preprocessing (`SimpleImputer(strategy="median")` if any rare Praat metric is undefined + `StandardScaler`) is fit strictly inside training folds. All classifiers use balanced class weights.
1. **L2 Logistic Regression (`logreg_l2`):** `C in {0.01, 0.1, 1.0, 10.0}` (5×4? 4 configs)
2. **Linear SVM (`svm_linear`):** `C in {0.01, 0.1, 1.0, 10.0}` (4 configs)
3. **RBF SVM (`svm_rbf`):** `C in {0.1, 1.0, 10.0}`, `gamma="scale"` (3 configs)
4. **Random Forest (`rf`):** `n_estimators=300`, `max_depth in {4, 8, None}`, `min_samples_leaf in {2, 5}` (6 configs)
5. **LightGBM (`lgbm`):** `n_estimators=200`, `learning_rate in {0.03, 0.08}`, `num_leaves in {7, 15}` (4 configs)
- **Probability Calibration:** Out-of-fold inner-CV sigmoid (`CalibratedClassifierCV` / Platt scaling) fit on inner-CV decision logits/probabilities of the inner-selected best model, preventing optimistic probability estimates.
- **Total inner configurations per fold:** 21 hyperparameter configurations across 5 model families (excluding baselines and Branch B), all logged in `results/neurovoz/results.json`.

## 6. Metrics, Aggregation, and Operating Threshold Rule
- **Primary Level:** **Speaker-level** (arithmetic mean of calibrated recording probabilities across a speaker's available recordings for that task). Recording-level metrics are reported as secondary.
- **Primary Discrimination Metrics:** Speaker-level **AUROC** and **Balanced Accuracy** (with 2,000 speaker-cluster bootstrap 95% CIs, `seed=42`).
- **Full Reported Metric Suite:** Balanced Accuracy, Sensitivity, Specificity, AUROC, AUPRC, MCC, Brier Score, and Expected Calibration Error (ECE, 10 uniform bins).
- **Pre-Specified Operating Threshold Rule:** Threshold $t^*$ chosen strictly on development out-of-fold pooled speaker probabilities (`mean` across the 3 repeats per development speaker) by maximizing **Youden's J** ($\text{Sensitivity} + \text{Specificity} - 1$), breaking ties toward $t = 0.50$. For comparison, we also report the high-specificity operating point achieving development $\text{Specificity} \ge 0.90$.
- **Multiple-Comparison Correction:** Benjamini-Hochberg FDR ($\alpha = 0.05$) across all tested features per task in Phase 2 exploratory analyses.

## 7. Baselines & Confound / Artifact Gates
A screening model is only considered informative if it meaningfully exceeds:
1. Majority class baseline,
2. **Age + Sex only baseline** (logistic regression + LightGBM on imputed Age & Sex inside identical folds),
3. Single-feature baselines (`Jitter`, `Shimmer`, `HNR`),
4. **Label-permutation null** (500 speaker-level label permutations on development folds), and
5. **Non-voice artifact detector** (duration, SNR, clipping, RMS, silence ratio).
