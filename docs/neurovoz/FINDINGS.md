# Phase 2 Exploratory Findings (Development Speakers Only, n = 86)

> **Scope & Leakage Guard:** Every statistical test, embedding, and CV model below used **only the 86 development speakers** (44 HC, 42 PD); the 22 locked test speakers remained untouched. This describes cohort associations in a **research screening prototype, not a medical device**.

## Summary of Key Patterns

1. **Sustained `/a/` feature-level separation:** Across `81` handcrafted features on sustained `/a/`, **25 features survive Benjamini-Hochberg FDR ($q < 0.05$)**. The strongest `/a/` feature is `mfcc_8_std` (Cliff's $\delta = +0.569$, 95% CI `[+0.369, +0.750]`, $q = 0.000532$), followed by `mfcc_9_std` ($\delta = +0.529$, `[+0.308, +0.716]`, $q = 0.00113$) and `dmfcc_1_std` ($\delta = +0.494$, `[+0.266, +0.707]`, $q = 0.00202$). See [Top /a/ Distributions](../../results/neurovoz/figures/fig04_top_feature_distributions.png).
   - *Confidence / caveat:* Survives BH-FDR across all 81 features, but raw unadjusted effects include age/sex imbalance and potential channel/session differences.

2. **Task-by-task signal comparison:** Using speaker-grouped 5×3 Logistic Regression CV, the strongest separating speech task is **DDK /pa-ta-ka/** with speaker-level AUROC = **0.901** (95% CI `[0.824, 0.957]`, Balanced Accuracy = `0.823`, `16` FDR-significant features), compared with **Vowel /a/** AUROC = **0.701** (`[0.581, 0.807]`, `25` FDR-significant features). See [Task Signal Comparison](../../results/neurovoz/figures/fig05_task_signal_comparison.png).
   - *Confidence / caveat:* Multi-utterance connected speech aggregates up to 16 sentences per speaker (lower measurement variance than 2–3 vowel takes), and `/u/` or `FREE` suffer class-imbalanced missingness.

3. **Within-speaker repetition consistency:** Testing across-repetition CV/SD across all 5 vowels (`explore_within_speaker_cv.csv`), the smallest nominal $p$-value occurred on `vowel_e:f0_mean_hz` ($\delta = -0.634$, 95% CI `[-0.863, -0.397]`, $p = 0.00024$, BH-FDR $q = 0.0108$). Overall, `1` repetition-variability tests survived BH-FDR.
   - *Confidence / caveat:* Repetition 3 was acquired mostly in PD (`A3`: 3 HC vs 29 PD), restricting balanced CV estimation to 2 repetitions in most HC speakers.

4. **Demographic confounding (Age and Sex):** On `/a/`, **42 features correlate significantly with Age** (BH-FDR) and **28 features differ significantly by Sex**. After inside-fold OLS residualization for Age and Sex, **13 features still survive BH-FDR ($q < 0.05$)**; the strongest age+sex-adjusted `/a/` feature is `mfcc_8_std` ($\delta_{\text{adj}} = +0.465$, 95% CI `[+0.245, +0.680]`, $q = 0.0188$ vs raw $\delta = +0.569$). See [Confounding Effects](../../results/neurovoz/figures/fig06_confounding_age_sex.png).
   - *Confidence / caveat:* Linear OLS adjustment cannot remove non-linear age or sex interactions, and models in Phase 3–4 must beat the Age+Sex-only classifier to prove true acoustic signal.

5. **Unsupervised manifold structure (PCA & t-SNE):** Inspecting 2D PCA and t-SNE projections of `/a/` features colored by Class, Sex, Age, and Recording Date reveals substantial clustering aligned with **Sex** (F0/formant shifts) and **Recording Date**, overlapping with PD vs HC separation. See [Embedding Structure](../../results/neurovoz/figures/fig07_embedding_structure.png).
   - *Confidence / caveat:* Confirms that dominant acoustic variance reflects sex and session timing as much as PD status; global unsupervised separation is not purely disease-driven.

6. **DDK & Connected-Speech Rhythm/Prosody:** On `/pa-ta-ka/` DDK, the top prosody/rhythm separator is `syllable_rate_hz` ($\delta = -0.471$, 95% CI `[-0.674, -0.231]`, $q = 0.00264$). On Listen & Repeat, the top rhythm/prosody separator is `voiced_fraction` ($\delta = +0.834$, 95% CI `[+0.694, +0.942]`, $q = 5.02e-10$). See [DDK & Prosody](../../results/neurovoz/figures/fig08_ddk_and_prosody.png).
   - *Confidence / caveat:* Heuristic RMS peak syllable counting is unvalidated against manual Praat syllable nuclei annotations and reflects speech energy envelope differences.

7. **GRBAS clinical perceptual validity:** Perceptual dysphonia grade (`grbas_G`) separates PD from HC speakers ($\delta = +0.341$, 95% CI `[+0.122, +0.554]`, $q = 0.00732$). Acoustic measurements correlate meaningfully with clinical perceptual ratings, led by `cpps_db` vs `grbas_G` (Spearman $r = -0.594$, $q = 1.44e-07$). See [GRBAS Correlations](../../results/neurovoz/figures/fig09_grbas_correlations.png).
   - *Confidence / caveat:* Validates that Praat perturbation/CPPS/HNR metrics track clinician-perceived dysphonia rather than pure recording noise, though raters were not necessarily blinded to speaker group.

8. **Non-voice Artifact Detector (CRITICAL CAUTION):** Predicting PD vs HC solely from non-voice quality features (`duration_s`, `estimated_snr_db`, `rms_dbfs`, `peak_dbfs`, `silence_ratio`, `clipping_ratio`, `dc_offset`, `file_size_bytes`) yields speaker-level CV AUROC = **0.740** (`[0.626, 0.844]`) on `/a/` and **0.877** (`[0.788, 0.953]`) across all tasks; adding `recording_date` increases `/a/` artifact AUROC to **0.877** (`[0.794, 0.944]`).
   - *Confidence / caveat:* **Moderate non-voice signal quality differences and strong recording-date separation exist in NeuroVoz.** Any speech model must be interpreted alongside this artifact baseline and verified under SNR/gain/codec perturbations (Phase 5) and external Italian cross-corpus transfer.

9. **Feature redundancy & compact subset:** Among `81` `/a/` features, `81` exhibit `VIF >= 10` (highest VIF = `4271.3` on `shimmer_db` due to clustered jitter/shimmer/HNR and neighboring spectral/MFCC descriptors). Iterative VIF pruning (`VIF < 10`) yields a compact subset of **47 features** (`explore_compact_subset.csv`). See [Redundancy and VIF](../../results/neurovoz/figures/fig10_redundancy_and_vif.png).
   - *Confidence / caveat:* Compact subset stability is measured on development speakers only; L2 regularization and tree models in Phase 4 also mitigate collinearity directly.
